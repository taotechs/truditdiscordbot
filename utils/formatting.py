"""Render digest Markdown and split it into Discord-sized messages."""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import date, datetime, timezone
from typing import Protocol, TypeVar
from zoneinfo import ZoneInfo

from version import __version__

MESSAGE_LIMIT = 1950

_USER_MENTION = re.compile(r"<@!?(\d+)>")
_ROLE_MENTION = re.compile(r"<@&\d+>")
_BROADCAST = re.compile(r"@(everyone|here)\b", re.IGNORECASE)


class TrackedTask(Protocol):
    id: int
    title: str
    details: str | None
    assignee_id: int | None
    assignee_name: str | None
    created_at: str
    completed_at: str | None


T = TypeVar("T", bound=TrackedTask)


@dataclass(frozen=True)
class DigestView:
    heading_date: str
    timezone_name: str
    lookback_label: str
    window_label: str
    executive_summary: str
    task_groups: list[tuple[str, list[str]]]
    hidden_task_count: int
    hidden_mentions: list[int]
    questions: list[str]
    resolved_questions: list[str]
    completed: list[str]
    notes: list[str]


def parse_utc(value: str) -> datetime:
    text = value.replace("Z", "+00:00")
    parsed = datetime.fromisoformat(text)
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    return parsed.astimezone(timezone.utc)


def format_heading_date(moment: datetime, tz: ZoneInfo) -> str:
    local = moment.astimezone(tz)
    return f"{local.strftime('%A')}, {local.day} {local.strftime('%B %Y')}"


def format_window(start: datetime, end: datetime, tz: ZoneInfo) -> str:
    return f"{_stamp(start, tz)} – {_stamp(end, tz)}"


def format_open_since(value: str, tz: ZoneInfo, today: date) -> str:
    local = parse_utc(value).astimezone(tz)
    if local.date() == today:
        return "today"
    return f"{local.day} {local.strftime('%b')}"


def sanitize_mentions(text: str, allowed_user_ids: set[int]) -> str:
    """Keep known user pings. Neutralize @everyone, roles, and invented user ids."""

    text = _ROLE_MENTION.sub("@role", text)
    text = _BROADCAST.sub(lambda match: "@\u200b" + match.group(1), text)

    def replace_user(match: re.Match[str]) -> str:
        user_id = int(match.group(1))
        if user_id in allowed_user_ids:
            return f"<@{user_id}>"
        return "@user"

    return _USER_MENTION.sub(replace_user, text)


def select_tasks_for_digest(
    tasks: Sequence[T],
    new_ids: set[int],
    *,
    limit: int = 30,
    new_cap: int = 15,
) -> tuple[list[T], list[T]]:
    """Pin new work, then fill the rest with the oldest open tasks."""

    room = max(1, limit)
    fresh_room = min(max(0, new_cap), room)
    fresh = sorted((task for task in tasks if task.id in new_ids), key=lambda task: task.id)
    older = sorted(
        (task for task in tasks if task.id not in new_ids),
        key=lambda task: (task.created_at, task.id),
    )
    chosen = list(fresh[:fresh_room])
    seen = {task.id for task in chosen}
    for task in older:
        if len(chosen) >= room:
            break
        chosen.append(task)
        seen.add(task.id)
    hidden = [task for task in tasks if task.id not in seen]
    return chosen, hidden


def task_groups(tasks: Sequence[TrackedTask], new_ids: set[int], tz: ZoneInfo) -> list[tuple[str, list[str]]]:
    today = datetime.now(tz).date()

    def sort_key(task: TrackedTask) -> tuple[object, ...]:
        if task.assignee_id is not None:
            bucket: tuple[object, ...] = (0, (task.assignee_name or "").casefold(), task.assignee_id)
        elif task.assignee_name:
            bucket = (1, task.assignee_name.casefold(), 0)
        else:
            bucket = (2, "", 0)
        return (*bucket, task.id not in new_ids, task.created_at, task.id)

    grouped: dict[tuple[object, ...], tuple[str, list[str]]] = {}
    order: list[tuple[object, ...]] = []
    for task in sorted(tasks, key=sort_key):
        if task.assignee_id is not None:
            key = ("id", task.assignee_id)
            heading = f"<@{task.assignee_id}>"
        elif task.assignee_name:
            key = ("name", task.assignee_name.casefold())
            heading = task.assignee_name
        else:
            key = ("none", "")
            heading = "Unassigned"
        if key not in grouped:
            grouped[key] = (heading, [])
            order.append(key)
        grouped[key][1].append(_task_line(task, new_ids, tz, today))
    return [grouped[key] for key in order]


def completed_lines(tasks: Sequence[TrackedTask], tz: ZoneInfo) -> list[str]:
    today = datetime.now(tz).date()
    lines: list[str] = []
    for task in tasks:
        when = format_open_since(task.completed_at or task.created_at, tz, today)
        lines.append(f"**#{task.id}** {task.title} (completed {when})")
    return lines


def render_digest(view: DigestView) -> str:
    sections = [
        "\n".join(
            (
                "# Morning Digest",
                f"**{view.heading_date} · {view.timezone_name}**",
                f"{view.lookback_label} · {view.window_label}",
            )
        ),
        "## Executive summary\n" + view.executive_summary.strip(),
        _render_actions(view),
        _render_questions(view),
    ]
    if view.completed:
        sections.append("## Completed in this window\n" + "\n".join(f"- {line}" for line in view.completed))
    if view.notes:
        sections.append("\n".join(f"- {note}" for note in view.notes))
    sections.append(
        "Pending tasks and open questions stay listed until a later message shows they are finished. "
        f"/done still closes a task immediately. · v{__version__}"
    )
    return "\n\n".join(sections).strip()


def render_job_roundup(
    *,
    heading_range: str,
    timezone_name: str,
    posts: list[tuple[str, str, str]],
    omitted: int,
) -> str:
    """posts are (author, excerpt, message url)."""

    if posts:
        lines = [
            f"{index}. **{author}** — {excerpt} ([open]({url}))"
            for index, (author, excerpt, url) in enumerate(posts, start=1)
        ]
        body = "\n".join(lines)
    else:
        body = "No verified job posts in this week."
    noun = "post" if len(posts) == 1 else "posts"
    sections = [
        "\n".join(
            (
                "# Jobs this week",
                f"**{heading_range} · {timezone_name}**",
                f"{len(posts)} verified {noun}",
            )
        ),
        body,
    ]
    if omitted:
        sections.append(f"{omitted} older posts in this week were left off so the list stays readable.")
    return "\n\n".join(sections)


def render_task_list(lines: list[str], *, heading: str, empty: str) -> str:
    if not lines:
        return f"**{heading}**\n{empty}"
    return f"**{heading}**\n" + "\n".join(f"- {line}" for line in lines)


def paginate(text: str, limit: int = MESSAGE_LIMIT) -> list[str]:
    """Split Markdown on paragraph boundaries and label overflow pages."""

    cleaned = text.strip()
    if not cleaned:
        return ["Morning Digest\n\nNo content was produced."]
    if len(cleaned) <= limit:
        return [cleaned]

    footer_reserve = 32
    pages = chunk_message(cleaned, limit - footer_reserve)
    total = len(pages)
    labeled: list[str] = []
    for index, page in enumerate(pages, start=1):
        footer = f"\n\n_(page {index}/{total})_"
        room = limit - len(footer)
        body = page.strip()
        if len(body) > room:
            body = body[:room].rstrip()
        labeled.append(f"{body}{footer}")
    return labeled


def chunk_message(text: str, limit: int = MESSAGE_LIMIT) -> list[str]:
    """Split on blank lines, then lines, then words. Every piece is within `limit`."""

    cleaned = text.strip()
    if not cleaned:
        return []
    if len(cleaned) <= limit:
        return [cleaned]

    chunks: list[str] = []
    current = ""

    def push(block: str) -> None:
        nonlocal current
        block = block.strip("\n")
        if not block:
            return
        if len(block) > limit:
            if current:
                chunks.append(current.strip())
                current = ""
            chunks.extend(_hard_wrap(block, limit))
            return
        candidate = f"{current}\n\n{block}" if current else block
        if len(candidate) <= limit:
            current = candidate
            return
        if current:
            chunks.append(current.strip())
        current = block

    for paragraph in cleaned.split("\n\n"):
        if len(paragraph) <= limit:
            push(paragraph)
            continue
        for line in paragraph.split("\n"):
            push(line)
    if current.strip():
        chunks.append(current.strip())
    return [chunk for chunk in chunks if chunk]


def _render_actions(view: DigestView) -> str:
    parts = ["## Action items"]
    if view.task_groups:
        for heading, lines in view.task_groups:
            parts.append(f"### {heading}\n" + "\n".join(f"- {line}" for line in lines))
    else:
        parts.append("No open tasks.")
    if view.hidden_task_count:
        noun = "task" if view.hidden_task_count == 1 else "tasks"
        verb = "is" if view.hidden_task_count == 1 else "are"
        extra = f"{view.hidden_task_count} older open {noun} {verb} not listed."
        if view.hidden_mentions:
            mentions = " ".join(f"<@{user_id}>" for user_id in view.hidden_mentions)
            extra += f" Still assigned: {mentions}."
        extra += " Use /tasks for the full list."
        parts.append(extra)
    return "\n\n".join(parts)


def _render_questions(view: DigestView) -> str:
    if view.questions:
        body = "\n".join(f"- {line}" for line in view.questions)
    else:
        body = "No open questions."
    parts = ["## Open questions", body]
    if view.resolved_questions:
        parts.append("Resolved\n" + "\n".join(f"- {line}" for line in view.resolved_questions))
    return "\n\n".join(parts)


def _task_line(task: TrackedTask, new_ids: set[int], tz: ZoneInfo, today: date) -> str:
    marker = "NEW" if task.id in new_ids else "PENDING"
    since = format_open_since(task.created_at, tz, today)
    return f"`{marker}` **#{task.id}** {task.title} (since {since})"


def _stamp(moment: datetime, tz: ZoneInfo) -> str:
    local = moment.astimezone(tz)
    return f"{local.strftime('%a')} {local.day} {local.strftime('%b %H:%M')}"


def _hard_wrap(text: str, limit: int) -> list[str]:
    parts: list[str] = []
    remaining = text.strip()
    while remaining:
        if len(remaining) <= limit:
            parts.append(remaining)
            break
        window = remaining[:limit]
        cut = max(window.rfind("\n"), window.rfind(" "))
        if cut < limit // 2:
            cut = limit
        piece = remaining[:cut].strip()
        remaining = remaining[cut:].strip()
        if piece:
            parts.append(piece)
        elif cut <= 0:
            break
    return parts
