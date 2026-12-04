"""OpenAI-compatible digest generation, with a second provider and a keyword fallback."""

from __future__ import annotations

import asyncio
import json
import logging
import re
from dataclasses import dataclass
from datetime import datetime, timezone
from zoneinfo import ZoneInfo

from openai import (
    APIConnectionError,
    APIStatusError,
    APITimeoutError,
    AsyncOpenAI,
    RateLimitError,
)

from config import AIProvider, Settings
from services.database import Decision, Question, Task, normalize_text, similar_text
from services.scanner import ScannedMessage

log = logging.getLogger(__name__)

# openrouter/free sometimes routes to a model that leaves `content` empty.
_OPENROUTER_FREE_MODEL = "nvidia/nemotron-3-ultra-550b-a55b:free"

_SYSTEM_PROMPT = """You are the operations analyst for a Discord team. You write a morning digest from a chat transcript.

Return one JSON object and nothing else. Use this schema:
{
  "executive_summary": "2-4 sentences describing what the whole server was dealing with",
  "decisions": [{"summary": "what was decided", "context": "why, or an empty string"}],
  "action_items": [{"title": "one short imperative", "assignee_id": "digits or null", "assignee_name": "name or null"}],
  "task_rewrites": [{"id": 1, "title": "the same task, rewritten as one instruction"}],
  "completed_task_ids": [1],
  "open_questions": [{"prompt": "the unanswered question, ending with a question mark"}],
  "answered_question_ids": [1]
}

Rules:
- The executive summary is one overview of the server. Do not mention message counts, who was most active, or what each channel said. Do not make the summary a single question.
- Use only facts from the transcript, the people directory, the pending-task list, or the open-question list.
- Do not invent decisions, tasks, questions, quotes, or user ids.
- action_items are requests from this window that are not already pending. Include every ask to do, check, share, send, update, review, or reply, even when it is casual. One request is one task. Do not drop one because the wording was soft, and do not invent a request that nobody made.
- Each title is one instruction a person can act on. Name the outcome, not the chat. Do not quote the message, do not start with Hi, Hey, Hello, or Please, and do not include the channel name.
- task_rewrites fixes pending titles marked "rewrite this quoted title". Keep the same work and the same id. Skip a title that is already a clean instruction.
- Leave details out of action items. The title is the whole task.
- assignee_id must be a numeric id that appears in the prompt, or null when nobody was clearly assigned.
- decisions are commitments the team made (decided, agreed, approved, chose), not ideas or questions.
- completed_task_ids are pending task ids whose work a later message shows is finished. The evidence can be in any channel. Do not require the word "done". Do not complete a task that was only requested, not finished.
- open_questions are real questions that nobody answered in this window. Do not repeat an open question, and do not include a question that was answered later in any channel.
- answered_question_ids are open question ids that a later message answers, in any channel.
- If a section has nothing to report, use an empty array.
- Keep every string concise. No markdown and no code fences.
"""

_ACTION_HINT = re.compile(
    r"\b(todo|action item|please|can you|could you|need to|needs to|follow up|don't forget|do not forget|make sure|check it out|share with|respond to|reply to)\b",
    re.IGNORECASE,
)
_DONE_HINT = re.compile(
    r"\b((all|now|already|just|is|it's|its|was|were|got|have|has)\s+)?(done|finished|completed|shipped|merged|resolved|closed)\b",
    re.IGNORECASE,
)
_INFO_QUESTION = re.compile(
    r"\b(what|when|where|why|how|which|who|do we|did we|is the|are we|has anyone|anyone know)\b",
    re.IGNORECASE,
)
_ANSWER_HINT = re.compile(
    r"\b(yes|no|yeah|nope|the answer is|answered|resolved|it is|it's|we will)\b",
    re.IGNORECASE,
)
_STOPWORDS = frozenset(
    "a an the to of and for in on with from by at or is be this that it we you our your".split()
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
class QuestionDraft:
    prompt: str


@dataclass(frozen=True)
class DigestDraft:
    executive_summary: str
    decisions: list[DecisionDraft]
    action_items: list[ActionDraft]
    task_rewrites: list[tuple[int, str]]
    open_questions: list[QuestionDraft]
    completed_task_ids: list[int]
    answered_question_ids: list[int]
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
        open_questions: list[Question],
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
            return build_rule_based_digest(
                messages,
                users,
                reason="unconfigured",
                pending_tasks=pending_tasks,
                open_questions=open_questions,
            )

        conversation = _conversation(
            messages=messages,
            users=users,
            pending_tasks=pending_tasks,
            open_questions=open_questions,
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
        return build_rule_based_digest(
            messages,
            users,
            reason="request",
            pending_tasks=pending_tasks,
            open_questions=open_questions,
        )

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
                    model=_requested_model(provider),
                    messages=conversation,  # type: ignore[arg-type]
                    temperature=0.2,
                    max_tokens=1400,
                    timeout=self._settings.ai_timeout if retry_transient else min(25.0, self._settings.ai_timeout),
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
        decisions=[],
        action_items=[],
        task_rewrites=[],
        open_questions=[],
        completed_task_ids=[],
        answered_question_ids=[],
        model=model,
        used_fallback=False,
        fallback_reason=None,
    )


def digest_from_model_text(raw: str, *, model: str) -> DigestDraft:
    payload = _extract_json_object(raw)
    summary = _collapse(str(payload.get("executive_summary") or payload.get("summary") or ""), 1200)
    if not summary:
        summary = "The model did not return a summary for this window."

    decisions: list[DecisionDraft] = []
    for item in _as_list(payload.get("decisions")):
        draft = _decision_from_item(item)
        if draft is not None and not _already_similar(draft.summary, [item.summary for item in decisions]):
            decisions.append(draft)
        if len(decisions) >= 8:
            break

    actions: list[ActionDraft] = []
    for item in _as_list(payload.get("action_items")):
        draft = _action_from_item(item)
        if draft is None or _already_similar(draft.title, [item.title for item in actions]):
            continue
        actions.append(draft)
        if len(actions) >= 20:
            break

    rewrites: list[tuple[int, str]] = []
    for item in _as_list(payload.get("task_rewrites"))[:20]:
        if not isinstance(item, dict):
            continue
        task_id = _positive_int(item.get("id"))
        title = _collapse(str(item.get("title") or ""), 140)
        if task_id is None or looks_like_quote(title) or any(existing_id == task_id for existing_id, _title in rewrites):
            continue
        rewrites.append((task_id, title))

    questions: list[QuestionDraft] = []
    for item in _as_list(payload.get("open_questions")):
        draft = _question_from_item(item)
        if draft is None or _already_similar(draft.prompt, [item.prompt for item in questions]):
            continue
        questions.append(draft)
        if len(questions) >= 8:
            break

    return DigestDraft(
        executive_summary=summary,
        decisions=decisions,
        action_items=actions,
        task_rewrites=rewrites,
        open_questions=questions,
        completed_task_ids=_id_list(payload.get("completed_task_ids")),
        answered_question_ids=_id_list(payload.get("answered_question_ids")),
        model=model,
        used_fallback=False,
    )


def build_rule_based_digest(
    messages: list[ScannedMessage],
    users: dict[int, str],
    *,
    reason: str,
    pending_tasks: list[Task] | None = None,
    open_questions: list[Question] | None = None,
) -> DigestDraft:
    """Overview from clear commitments. Requests become tasks; unanswered asks become questions."""

    ordered = sorted(messages, key=lambda message: message.created_at)
    tasks = pending_tasks or []
    questions = open_questions or []

    decisions: list[DecisionDraft] = []
    for message in ordered:
        if _DECISION_HINT.search(message.content) is None:
            continue
        text = _collapse(message.content, 240)
        if len(text) < 6 or _already_similar(text, [item.summary for item in decisions]):
            continue
        decisions.append(DecisionDraft(summary=text, context=""))
        if len(decisions) >= 5:
            break

    actions: list[ActionDraft] = []
    for message in ordered:
        if _INFO_QUESTION.search(message.content) and "?" in message.content:
            continue
        explicit = _EXPLICIT_ACTION.search(message.content) is not None
        hinted = _ACTION_HINT.search(message.content) is not None
        if not explicit and not (hinted and message.mention_ids):
            continue
        title = _task_title(message.content)
        if len(title) < 3 or _already_similar(title, [item.title for item in actions]):
            continue
        if _already_similar(title, [task.title for task in tasks]):
            continue
        assignee_id = message.mention_ids[0] if message.mention_ids else None
        assignee_name = users.get(assignee_id) if assignee_id is not None else None
        actions.append(
            ActionDraft(
                title=polish_task_title(title),
                details="",
                assignee_id=assignee_id,
                assignee_name=assignee_name,
            )
        )
        if len(actions) >= 5:
            break

    new_questions: list[QuestionDraft] = []
    for message in ordered:
        prompt = _question_sentence(message.content)
        if prompt is None or _already_similar(prompt, [item.prompt for item in new_questions]):
            continue
        if _already_similar(prompt, [item.prompt for item in questions]):
            continue
        if _answered_by_later_message(prompt, message.created_at, ordered):
            continue
        cleaned_prompt = polish_question(prompt)
        new_questions.append(QuestionDraft(prompt=cleaned_prompt))
        if len(new_questions) >= 5:
            break

    summary = _overview(decisions, actions, new_questions, questions, tasks)
    return DigestDraft(
        executive_summary=summary,
        decisions=decisions,
        action_items=actions,
        task_rewrites=[],
        open_questions=new_questions,
        completed_task_ids=infer_completed_task_ids(ordered, tasks),
        answered_question_ids=infer_answered_question_ids(ordered, questions),
        model="rule-based",
        used_fallback=True,
        fallback_reason=reason,
    )


def infer_completed_task_ids(messages: list[ScannedMessage], tasks: list[Task]) -> list[int]:
    """Close a pending task when any later message, in any channel, shows the work is finished."""

    found: list[int] = []
    for task in tasks:
        if task.status != "pending" or task.id in found:
            continue
        title_norm = normalize_text(task.title)
        title_tokens = _content_tokens(task.title)
        for message in messages:
            if _ACTION_HINT.search(message.content) or _DONE_HINT.search(message.content) is None:
                continue
            body = normalize_text(message.content)
            if len(title_norm) >= 12 and title_norm in body:
                found.append(task.id)
                break
            if re.search(rf"#\s*{task.id}\b", message.content) and title_tokens:
                found.append(task.id)
                break
            if len(title_tokens) >= 2 and _overlap(title_tokens, body.split()) >= 0.6:
                found.append(task.id)
                break
    return found


def infer_answered_question_ids(messages: list[ScannedMessage], questions: list[Question]) -> list[int]:
    """Close an open question when a later message in any channel answers it."""

    found: list[int] = []
    ordered = sorted(messages, key=lambda message: message.created_at)
    for question in questions:
        if question.status != "open" or question.id in found:
            continue
        if _answered_by_later_message(question.prompt, _parse_stamp(question.created_at), ordered):
            found.append(question.id)
    return found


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
    open_questions: list[Question],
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

Pending tasks (already tracked — do not repeat them; put a finished one in completed_task_ids):
{_format_pending(pending_tasks)}

Open questions (already tracked — do not repeat them; put an answered one in answered_question_ids):
{_format_questions(open_questions)}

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
        note = " ← rewrite this quoted title" if looks_like_quote(task.title) else ""
        lines.append(f"- #{task.id} [{who}] {task.title}{note}")
    extra = len(tasks) - len(lines)
    if extra > 0:
        lines.append(f"- {extra} more pending tasks not shown")
    return "\n".join(lines)


def _format_questions(questions: list[Question]) -> str:
    if not questions:
        return "None"
    lines = [f"- #{question.id} {question.prompt}" for question in questions[:20]]
    extra = len(questions) - len(lines)
    if extra > 0:
        lines.append(f"- {extra} more open questions not shown")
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
        title = _collapse(str(item.get("title") or item.get("task") or ""), 160)
        details = ""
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


def _question_from_item(item: object) -> QuestionDraft | None:
    if isinstance(item, str):
        prompt = item
    elif isinstance(item, dict):
        prompt = str(item.get("prompt") or item.get("question") or "")
    else:
        return None
    return _as_question(prompt)


def _as_question(text: str) -> QuestionDraft | None:
    prompt = _question_sentence(text) or ""
    if "?" not in prompt:
        collapsed = _collapse(text, 180)
        if collapsed and not collapsed.endswith("?"):
            collapsed = f"{collapsed}?"
        prompt = collapsed
    if len(prompt) < 8 or "?" not in prompt:
        return None
    return QuestionDraft(prompt=prompt)


def _question_sentence(content: str) -> str | None:
    if "?" not in content or _INFO_QUESTION.search(content) is None:
        return None
    match = re.search(r"([^?]{8,180}\?)", content)
    if match is None:
        return None
    prompt = _collapse(re.sub(r"<@!?\d+>", "", match.group(1)), 180)
    if len(prompt) < 8:
        return None
    return prompt


def _answered_by_later_message(prompt: str, asked_at: datetime, messages: list[ScannedMessage]) -> bool:
    tokens = _content_tokens(prompt)
    if len(tokens) < 2:
        return False
    for message in messages:
        if message.created_at <= asked_at or "?" in message.content:
            continue
        if _ANSWER_HINT.search(message.content) is None and _DONE_HINT.search(message.content) is None:
            continue
        if _overlap(tokens, normalize_text(message.content).split()) >= 0.5:
            return True
    return False


def _overview(
    decisions: list[DecisionDraft],
    actions: list[ActionDraft],
    new_questions: list[QuestionDraft],
    open_questions: list[Question],
    pending_tasks: list[Task],
) -> str:
    parts: list[str] = []
    if decisions:
        parts.append(decisions[0].summary.rstrip("."))
    titles = [action.title.rstrip(".") for action in actions[:3]]
    if not titles:
        titles = [polish_task_title(task.title).rstrip(".") for task in pending_tasks[:3]]
    if titles:
        parts.append("Open work includes " + "; ".join(titles))
    prompts = [polish_question(item.prompt) for item in new_questions]
    prompts.extend(polish_question(item.prompt) for item in open_questions[:1])
    if prompts:
        parts.append(f"Still open: {prompts[0].rstrip('.?')}")
    if not parts:
        return "Nothing in this window needs a decision, a task, or a follow-up."
    return ". ".join(parts) + "."


def _already_similar(text: str, existing: list[str]) -> bool:
    return any(similar_text(text, item) or normalize_text(text) == normalize_text(item) for item in existing if item)


def _id_list(value: object) -> list[int]:
    found: list[int] = []
    for item in _as_list(value):
        number = _positive_int(item)
        if number is not None and number not in found:
            found.append(number)
        if len(found) >= 20:
            break
    return found


def _positive_int(value: object) -> int | None:
    if isinstance(value, bool) or isinstance(value, float) or value is None:
        return None
    if isinstance(value, int) and value > 0:
        return value
    if isinstance(value, str) and value.strip().isdigit():
        number = int(value.strip())
        return number if number > 0 else None
    return None


def _content_tokens(text: str) -> list[str]:
    return [token for token in normalize_text(text).split() if token not in _STOPWORDS and len(token) > 2]


def _overlap(needles: list[str], haystack: list[str]) -> float:
    if not needles:
        return 0.0
    found = sum(1 for token in needles if token in haystack)
    return found / len(needles)


def _parse_stamp(value: str) -> datetime:
    text = value.replace("Z", "+00:00")
    try:
        parsed = datetime.fromisoformat(text)
    except ValueError:
        return datetime.min.replace(tzinfo=timezone.utc)
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    return parsed


_GREETING = re.compile(
    r"(?i)^(good\s+(morning|evening|afternoon|day)|hi|hey|hello|thanks|thank you)\b[,!.\s]*"
)
_VAGUE_ASK = re.compile(
    r"(?i)^(check it out|check this( out)?|confirm|do it( in this thread)?|see this|look at this|review this)\b"
)


def looks_like_quote(title: str) -> bool:
    """True when a stored title is still a pasted message rather than an instruction."""

    text = " ".join(title.split()).strip()
    if len(text) < 3:
        return True
    if re.match(
        r"(?i)^(hi|hey|hello|please|in #|good\s+(morning|evening|afternoon)|thanks|thank you|i have|i just|in order)\b",
        text,
    ):
        return True
    if len(text) > 110 or text.count(" ") > 18:
        return True
    return False


def polish_task_title(title: str) -> str:
    """Turn a pasted chat line into one instruction. Leave a clean title unchanged."""

    original = " ".join(title.split()).strip()
    text = re.sub(r"[*_`]", "", original)
    text = " ".join(text.split()).strip()
    text = _GREETING.sub("", text).strip()
    sentences = [part.strip() for part in re.split(r"(?<=[.!?])\s+", text) if part.strip()]
    if len(sentences) >= 2 and re.search(r"(?i)\bplease\b", sentences[-1]):
        ask = re.sub(r"(?i)^please\s+", "", sentences[-1]).strip(" .")
        prior = re.sub(
            r"(?i)^(i just|i have already|i already|i am)\s+",
            "",
            re.sub(r"(?i)^please\s+", "", sentences[-2]),
        ).strip(" .")
        if ask and (_VAGUE_ASK.match(ask) or len(ask.split()) <= 4) and prior:
            verb = ask.split()[0].capitalize()
            if re.match(r"(?i)^turned on\b", prior):
                prior = re.sub(r"(?i)^turned on\s+", "", prior) + " is on"
            else:
                prior = re.sub(r"(?i)^updated\s+", "", prior)
            text = f"{verb} {prior[:1].lower() + prior[1:]}"
        elif ask:
            text = ask
    else:
        text = re.sub(r"(?i)^please\s+", "", text).strip()
    shared = re.match(r"(?i)^share with\s+([^:]{2,40}):\s*(.+)$", text)
    if shared:
        who = re.sub(r"\s+-\s+.*$", "", shared.group(1)).strip()
        body = re.sub(r"(?i)^(i want to|i'd like to|i would like to)\s+", "", shared.group(2).strip())
        text = f"Share with {who}: {body}"
    text = _trim_words(text, 18)
    if text:
        text = text[0].upper() + text[1:]
    text = text.strip(" -:")
    if len(text) < 8:
        return original
    return text


def polish_question(prompt: str) -> str:
    """Drop a greeting so a stored question reads as a question."""

    text = re.sub(r"[*_`]", "", prompt)
    text = " ".join(text.split()).strip()
    text = _GREETING.sub("", text).strip()
    if not text:
        return prompt.strip()
    text = text[0].upper() + text[1:]
    if not text.endswith("?"):
        text = text.rstrip(".") + "?"
    return text


def _trim_words(text: str, limit: int) -> str:
    words = text.split()
    if len(words) <= limit:
        return text
    return " ".join(words[:limit]).rstrip(".,;:")


def _task_title(content: str) -> str:
    text = re.sub(r"<@!?\d+>", "", content)
    text = re.sub(r"(?i)\b(todo|action item)\b\s*[:\-]?\s*", "", text)
    text = re.sub(r"(?i)^(hi|hey|hello)\b[,!]?\s*", "", text.strip())
    text = re.sub(r"(?i)^please\s+", "", text)
    collapsed = _collapse(text, 110)
    return collapsed or "Follow up on a request"


def _collapse(value: str, limit: int) -> str:
    text = value.replace("```", " ")
    text = " ".join(text.split()).strip()
    return text[:limit].strip()


def _as_list(value: object) -> list[object]:
    if isinstance(value, list):
        return value
    return []


def _requested_model(provider: AIProvider) -> str:
    if provider.model.strip() == "openrouter/free":
        return _OPENROUTER_FREE_MODEL
    return provider.model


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
    for value in (
        getattr(message, "reasoning", None),
        getattr(message, "reasoning_content", None),
    ):
        if isinstance(value, str) and "{" in value:
            return value
    extra = getattr(message, "model_extra", None)
    if isinstance(extra, dict):
        for key in ("reasoning", "reasoning_content"):
            value = extra.get(key)
            if isinstance(value, str) and "{" in value:
                return value
    return ""
