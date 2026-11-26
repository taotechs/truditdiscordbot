"""OpenAI-compatible digest generation, with a second provider and a keyword fallback."""

from __future__ import annotations

import asyncio
import json
import logging
import re
from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import datetime
from zoneinfo import ZoneInfo

from openai import (
    APIConnectionError,
    APIStatusError,
    APITimeoutError,
    AsyncOpenAI,
    RateLimitError,
)

from config import AIProvider, Settings
from services.database import Decision, Task
from services.scanner import ScannedMessage

log = logging.getLogger(__name__)

_SYSTEM_PROMPT = """You are the operations analyst for a Discord team. You write a morning digest from a chat transcript.

Return one JSON object and nothing else. Use this schema:
{
  "executive_summary": "2-4 sentences of plain text",
  "channel_summaries": [{"channel": "channel or thread name", "summary": "one sentence"}],
  "decisions": [{"summary": "what was decided", "context": "where or why"}],
  "action_items": [{"title": "short imperative", "details": "what is needed", "assignee_id": "digits or null", "assignee_name": "name or null"}]
}

Rules:
- Use only facts from the transcript, the people directory, or the pending-task list.
- Do not invent decisions, tasks, quotes, or user ids.
- action_items are NEW requests from the transcript. Do not copy tasks that are already pending.
- assignee_id must be a numeric id that appears in the prompt, or null when nobody was clearly assigned.
- decisions are commitments the team made (decided, agreed, approved, chose), not ideas or questions.
- If a section has nothing to report, use an empty array.
- Keep every string concise. No markdown and no code fences.
"""

_ACTION_HINT = re.compile(
    r"\b(todo|action item|please|can you|could you|need to|needs to|follow up)\b",
    re.IGNORECASE,
)
_EXPLICIT_ACTION = re.compile(r"\b(todo|action item)\b", re.IGNORECASE)
_DECISION_HINT = re.compile(
    r"\b(we decided|decided to|decision is|agreed to|we'll go with|we’ll go with|we will go with|approved|the plan is)\b",
    re.IGNORECASE,
)
_EMPTY_NAMES = {"null", "none", "unassigned", "n/a", "unknown", "user"}


@dataclass(frozen=True)
class ActionDraft:
    title: str
    details: str
    assignee_id: int | None
    assignee_name: str | None


@dataclass(frozen=True)
class DecisionDraft:
    summary: str
    context: str


@dataclass(frozen=True)
class DigestDraft:
    executive_summary: str
    channel_summaries: list[tuple[str, str]]
    decisions: list[DecisionDraft]
    action_items: list[ActionDraft]
    model: str
    used_fallback: bool
    fallback_reason: str | None = None


class AIService:
    """Call each configured chat model in order. The keyword digest is last."""

    def __init__(self, settings: Settings) -> None:
        self._settings = settings
        self._clients: dict[tuple[str, str], AsyncOpenAI] = {}

    async def close(self) -> None:
        clients = list(self._clients.values())
        self._clients.clear()
        for client in clients:
            await client.close()

    async def generate(
        self,
        *,
        messages: list[ScannedMessage],
        users: dict[int, str],
        pending_tasks: list[Task],
        recent_decisions: list[Decision],
        window_label: str,
        timezone: ZoneInfo,
        timezone_name: str,
        hours: int,
        truncated: bool,
    ) -> DigestDraft:
        if not messages:
            return empty_draft("No team messages were posted in this window.")
        providers = self._settings.providers
        if not providers:
            log.info("AI key is not configured. Using the rule-based digest.")
            return build_rule_based_digest(messages, users, reason="unconfigured")

        conversation = _conversation(
            messages=messages,
            users=users,
            pending_tasks=pending_tasks,
            recent_decisions=recent_decisions,
            window_label=window_label,
            timezone=timezone,
            timezone_name=timezone_name,
            hours=hours,
            truncated=truncated,
            budget=self._settings.max_transcript_chars,
        )
        for index, provider in enumerate(providers):
            last = index == len(providers) - 1
            try:
                raw, model = await self._complete(provider, conversation, retry_transient=last)
                return digest_from_model_text(raw, model=model)
            except ValueError:
                log.warning("%s returned invalid JSON. Retrying once.", provider.name)
                repair = [
                    *conversation,
                    {"role": "assistant", "content": "The previous response was not valid JSON."},
                    {"role": "user", "content": "Return only the JSON object, with no markdown."},
                ]
                try:
                    raw, model = await self._complete(provider, repair, retry_transient=False)
                    return digest_from_model_text(raw, model=model)
                except Exception as exc:
                    self._note_failure(provider, exc, last)
            except Exception as exc:
                self._note_failure(provider, exc, last)
        return build_rule_based_digest(messages, users, reason="request")

    def _note_failure(self, provider: AIProvider, exc: Exception, last: bool) -> None:
        if last:
            log.warning(
                "%s request failed (%s). Using the rule-based fallback.",
                provider.name,
                type(exc).__name__,
            )
        else:
            log.warning(
                "%s request failed (%s). Trying the next AI provider.",
                provider.name,
                type(exc).__name__,
            )
        log.debug("AI request failure", exc_info=True)

    async def _complete(
        self,
        provider: AIProvider,
        conversation: list[dict[str, str]],
        *,
        retry_transient: bool,
    ) -> tuple[str, str]:
        client = self._get_client(provider)
        attempts = 2 if retry_transient else 1
        response = None
        for attempt in range(attempts):
            try:
                response = await client.chat.completions.create(
                    model=provider.model,
                    messages=conversation,  # type: ignore[arg-type]
                    temperature=0.2,
                    max_tokens=1400,
                )
                break
            except (RateLimitError, APITimeoutError, APIConnectionError):
                if attempt == attempts - 1:
                    raise
                await asyncio.sleep(2)
            except APIStatusError as exc:
                if attempt == attempts - 1 or exc.status_code < 500:
                    raise
                await asyncio.sleep(2)
        if response is None or not response.choices:
            raise ValueError("model returned no choices")
        text = _message_text(response.choices[0].message)
        if not text.strip():
            raise ValueError("model returned an empty response")
        model = response.model or provider.model
        return text, model

    def _get_client(self, provider: AIProvider) -> AsyncOpenAI:
        key = (provider.base_url, provider.api_key)
        client = self._clients.get(key)
        if client is None:
            headers: dict[str, str] | None = None
            if "openrouter.ai" in provider.base_url:
                headers = {
                    "HTTP-Referer": self._settings.ai_site_url,
                    "X-Title": self._settings.ai_app_name,
                }
            client = AsyncOpenAI(
                api_key=provider.api_key,
                base_url=provider.base_url,
                timeout=self._settings.ai_timeout,
                max_retries=0,
                default_headers=headers,
            )
            self._clients[key] = client
        return client


def empty_draft(summary: str, *, model: str = "not needed") -> DigestDraft:
    return DigestDraft(
        executive_summary=summary,
        channel_summaries=[],
        decisions=[],
        action_items=[],
        model=model,
        used_fallback=False,
        fallback_reason=None,
    )


def digest_from_model_text(raw: str, *, model: str) -> DigestDraft:
    payload = _extract_json_object(raw)
    summary = _collapse(str(payload.get("executive_summary") or payload.get("summary") or ""), 1200)
    if not summary:
        summary = "The model did not return a summary for this window."

    channels: list[tuple[str, str]] = []
    for item in _as_list(payload.get("channel_summaries"))[:15]:
        if not isinstance(item, dict):
            continue
        name = _collapse(str(item.get("channel") or item.get("name") or ""), 80)
        text = _collapse(str(item.get("summary") or ""), 300)
        if name and text:
            channels.append((name, text))

    decisions: list[DecisionDraft] = []
    for item in _as_list(payload.get("decisions")):
        draft = _decision_from_item(item)
        if draft is not None:
            decisions.append(draft)
        if len(decisions) >= 8:
            break

    actions: list[ActionDraft] = []
    for item in _as_list(payload.get("action_items")):
        draft = _action_from_item(item)
        if draft is not None:
            actions.append(draft)
        if len(actions) >= 12:
            break

    return DigestDraft(
        executive_summary=summary,
        channel_summaries=channels,
        decisions=decisions,
        action_items=actions,
        model=model,
        used_fallback=False,
    )


def build_rule_based_digest(
    messages: list[ScannedMessage],
    users: dict[int, str],
    *,
    reason: str,
) -> DigestDraft:
    """Summarize counts and only promote explicit requests into tasks."""

    ordered = sorted(messages, key=lambda message: message.created_at)
    authors = Counter(message.author_name for message in ordered)
    top = ", ".join(name for name, _count in authors.most_common(3)) or "no one"
    locations = len({message.location for message in ordered})
    summary = f"{len(ordered)} messages across {locations} channels. Most active: {top}."

    grouped: dict[str, list[ScannedMessage]] = defaultdict(list)
    for message in ordered:
        grouped[message.location].append(message)
    ranked = sorted(grouped.items(), key=lambda item: len(item[1]), reverse=True)[:12]
    channel_summaries: list[tuple[str, str]] = []
    for location, bucket in ranked:
        names: list[str] = []
        for message in bucket:
            if message.author_name not in names:
                names.append(message.author_name)
        latest = bucket[-1].content
        if len(latest) > 140:
            latest = latest[:137] + "..."
        channel_summaries.append(
            (location, f"{len(bucket)} messages from {', '.join(names[:3])}. Latest: {latest}")
        )

    decisions: list[DecisionDraft] = []
    seen_decisions: set[str] = set()
    for message in ordered:
        if _DECISION_HINT.search(message.content) is None:
            continue
        text = _collapse(message.content, 240)
        key = text.casefold()
        if not text or key in seen_decisions:
            continue
        seen_decisions.add(key)
        decisions.append(DecisionDraft(summary=text, context=f"#{message.location}"))
        if len(decisions) >= 5:
            break

    scored: list[tuple[int, datetime, ScannedMessage]] = []
    for message in ordered:
        explicit = _EXPLICIT_ACTION.search(message.content) is not None
        hinted = _ACTION_HINT.search(message.content) is not None
        if not explicit and not (hinted and message.mention_ids):
            continue
        score = (2 if message.mention_ids else 0) + (2 if explicit else 0)
        scored.append((score, message.created_at, message))
    scored.sort(key=lambda item: (item[0], item[1]), reverse=True)

    actions: list[ActionDraft] = []
    seen_titles: set[str] = set()
    for _score, _when, message in scored:
        title = _task_title(message.content)
        key = title.casefold()
        if len(title) < 3 or key in seen_titles:
            continue
        seen_titles.add(key)
        assignee_id = message.mention_ids[0] if message.mention_ids else None
        assignee_name = users.get(assignee_id) if assignee_id is not None else None
        snippet = message.content if len(message.content) <= 180 else message.content[:177] + "..."
        actions.append(
            ActionDraft(
                title=title,
                details=f"In #{message.location}: {snippet}",
                assignee_id=assignee_id,
                assignee_name=assignee_name,
            )
        )
        if len(actions) >= 5:
            break

    return DigestDraft(
        executive_summary=summary,
        channel_summaries=channel_summaries,
        decisions=decisions,
        action_items=actions,
        model="rule-based",
        used_fallback=True,
        fallback_reason=reason,
    )


def parse_snowflake(value: object) -> int | None:
    """Accept an int or digit string. Reject floats so a rounded id cannot ping the wrong person."""

    if isinstance(value, bool) or value is None:
        return None
    if isinstance(value, int):
        text = str(value)
    elif isinstance(value, str):
        text = value.strip()
        mention = re.fullmatch(r"<@!?(\d{15,22})>", text)
        if mention:
            text = mention.group(1)
    else:
        return None
    if not re.fullmatch(r"\d{15,22}", text):
        return None
    return int(text)


def _conversation(
    *,
    messages: list[ScannedMessage],
    users: dict[int, str],
    pending_tasks: list[Task],
    recent_decisions: list[Decision],
    window_label: str,
    timezone: ZoneInfo,
    timezone_name: str,
    hours: int,
    truncated: bool,
    budget: int,
) -> list[dict[str, str]]:
    transcript, omitted = _render_transcript(messages, users, timezone, budget)
    truncation = "yes" if truncated or omitted else "no"
    if omitted:
        truncation = f"yes ({omitted} older messages omitted)"
    prompt = f"""Timezone: {timezone_name}
Window: {window_label}
Lookback: {hours} hours
Messages in window: {len(messages)}
Transcript truncated: {truncation}

People:
{_format_people(users)}

Pending tasks (already tracked — do not repeat them):
{_format_pending(pending_tasks)}

Recent decisions (do not repeat them):
{_format_decisions(recent_decisions)}

Transcript:
{transcript or "(empty)"}
"""
    return [
        {"role": "system", "content": _SYSTEM_PROMPT},
        {"role": "user", "content": prompt},
    ]


def _render_transcript(
    messages: list[ScannedMessage],
    users: dict[int, str],
    timezone: ZoneInfo,
    budget: int,
) -> tuple[str, int]:
    chosen: list[str] = []
    used = 0
    for message in reversed(messages):
        line = _format_line(message, users, timezone)
        extra = len(line) + 1
        if used + extra > budget:
            break
        chosen.append(line)
        used += extra
    chosen.reverse()
    return "\n".join(chosen), len(messages) - len(chosen)


def _format_line(message: ScannedMessage, users: dict[int, str], timezone: ZoneInfo) -> str:
    stamp = message.created_at.astimezone(timezone).strftime("%Y-%m-%d %H:%M")
    body = re.sub(
        r"<@!?(\d+)>",
        lambda match: _name_id(int(match.group(1)), users),
        message.content,
    )
    body = " ".join(body.split())
    if len(body) > 400:
        body = body[:397] + "..."
    return f"[{message.location}] {stamp} {message.author_name} (id:{message.author_id}): {body}"


def _name_id(user_id: int, users: dict[int, str]) -> str:
    return f"{users.get(user_id, 'user')} (id:{user_id})"


def _format_people(users: dict[int, str]) -> str:
    items = sorted(users.items(), key=lambda item: item[1].casefold())[:80]
    if not items:
        return "None"
    return "\n".join(f"- {name} (id:{user_id})" for user_id, name in items)


def _format_pending(tasks: list[Task]) -> str:
    if not tasks:
        return "None"
    lines: list[str] = []
    for task in tasks[:40]:
        if task.assignee_id:
            who = f"{task.assignee_name or 'user'} (id:{task.assignee_id})"
        elif task.assignee_name:
            who = task.assignee_name
        else:
            who = "unassigned"
        lines.append(f"- #{task.id} [{who}] {task.title}")
    extra = len(tasks) - len(lines)
    if extra > 0:
        lines.append(f"- {extra} more pending tasks not shown")
    return "\n".join(lines)


def _format_decisions(decisions: list[Decision]) -> str:
    if not decisions:
        return "None"
    return "\n".join(f"- {decision.summary}" for decision in decisions[:20])


def _extract_json_object(raw: str) -> dict[str, object]:
    text = raw.strip()
    fenced = re.search(r"```(?:json)?\s*(\{.*\})\s*```", text, flags=re.DOTALL)
    if fenced:
        text = fenced.group(1)
    else:
        start = text.find("{")
        end = text.rfind("}")
        if start < 0 or end <= start:
            raise ValueError("model response did not contain a JSON object")
        text = text[start : end + 1]
    try:
        payload = _loads_lenient(text)
    except json.JSONDecodeError as exc:
        raise ValueError("model response was not valid JSON") from exc
    if not isinstance(payload, dict):
        raise ValueError("model response JSON was not an object")
    return payload


def _loads_lenient(text: str) -> object:
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        cleaned = re.sub(r",\s*([}\]])", r"\1", text)
        return json.loads(cleaned)


def _decision_from_item(item: object) -> DecisionDraft | None:
    if isinstance(item, str):
        summary = _collapse(item, 300)
        context = ""
    elif isinstance(item, dict):
        summary = _collapse(str(item.get("summary") or item.get("decision") or ""), 300)
        context = _collapse(str(item.get("context") or ""), 500)
    else:
        return None
    if len(summary) < 6:
        return None
    return DecisionDraft(summary=summary, context=context)


def _action_from_item(item: object) -> ActionDraft | None:
    if isinstance(item, str):
        title = _collapse(item, 200)
        details = ""
        assignee_id = None
        assignee_name = None
    elif isinstance(item, dict):
        title = _collapse(str(item.get("title") or item.get("task") or ""), 200)
        details = _collapse(str(item.get("details") or item.get("context") or ""), 500)
        assignee_id = parse_snowflake(item.get("assignee_id"))
        raw_name = item.get("assignee_name")
        if raw_name in (None, ""):
            raw_name = item.get("assignee")
        assignee_name = _collapse(str(raw_name), 80) if raw_name not in (None, "") else None
    else:
        return None
    if len(title) < 3:
        return None
    if assignee_name and (
        parse_snowflake(assignee_name) is not None or assignee_name.casefold() in _EMPTY_NAMES
    ):
        assignee_name = None
    return ActionDraft(
        title=title,
        details=details,
        assignee_id=assignee_id,
        assignee_name=assignee_name,
    )


def _task_title(content: str) -> str:
    text = re.sub(r"<@!?\d+>", "", content)
    text = re.sub(r"(?i)\b(todo|action item)\b\s*[:\-]?\s*", "", text)
    collapsed = _collapse(text, 120)
    return collapsed or "Follow up on a request"


def _collapse(value: str, limit: int) -> str:
    text = value.replace("```", " ")
    text = " ".join(text.split()).strip()
    return text[:limit].strip()


def _as_list(value: object) -> list[object]:
    if isinstance(value, list):
        return value
    return []


def _message_text(message: object) -> str:
    content = getattr(message, "content", None)
    if isinstance(content, str) and content.strip():
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for part in content:
            if isinstance(part, str):
                parts.append(part)
            else:
                text = getattr(part, "text", None)
                if isinstance(text, str):
                    parts.append(text)
        joined = "\n".join(part for part in parts if part.strip())
        if joined.strip():
            return joined
    extra = getattr(message, "model_extra", None)
    if isinstance(extra, dict):
        for key in ("reasoning", "reasoning_content"):
            value = extra.get(key)
            if isinstance(value, str) and value.strip():
                return value
    return ""
