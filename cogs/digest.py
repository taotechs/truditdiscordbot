"""Scheduled morning digest and the manual /digest command."""

from __future__ import annotations

import asyncio
import logging
import time
from datetime import datetime, timedelta, timezone
from typing import TYPE_CHECKING

import discord
from discord import app_commands
from discord.ext import commands, tasks

from services.ai_service import (
    ActionDraft,
    empty_draft,
    infer_answered_question_ids,
    infer_completed_task_ids,
    looks_like_quote,
    polish_question,
    polish_task_title,
)
from services.database import utc_iso
from services.database import Task, normalize_text, similar_text
from utils.formatting import (
    DigestView,
    completed_lines,
    format_heading_date,
    format_open_since,
    format_window,
    paginate,
    render_digest,
    sanitize_mentions,
    select_tasks_for_digest,
    task_groups,
)

if TYPE_CHECKING:
    from bot import DigestBot

log = logging.getLogger(__name__)

_COOLDOWN_SECONDS = 90


class DigestDeliveryError(Exception):
    """The digest was built but could not be posted."""


def due_slot(now: datetime, hour: int, minute: int, catchup_hours: int) -> datetime | None:
    """Return the morning slot that should be posted now.

    Yesterday's slot is included when the bot comes back inside the catch-up
    window after midnight. Returns None when the next slot is still in the
    future or today's slot is already outside the catch-up window.
    """

    if now.tzinfo is None:
        raise ValueError("now must be timezone-aware")
    today_slot = now.replace(hour=hour, minute=minute, second=0, microsecond=0)
    grace = timedelta(hours=catchup_hours) if catchup_hours > 0 else timedelta(minutes=2)
    if now >= today_slot:
        if now - today_slot <= grace:
            return today_slot
        return None
    yesterday_slot = today_slot - timedelta(days=1)
    if now - yesterday_slot <= grace:
        return yesterday_slot
    return None


class DigestCog(commands.Cog):
    """Build a digest from recent chat and carry open tasks forward."""

    def __init__(self, bot: DigestBot) -> None:
        self.bot = bot
        self._lock = asyncio.Lock()
        self._cooldown_until: dict[int, float] = {}
        self._done_date: str | None = None
        self._retry_after: datetime | None = None
        self._missing_logged: str | None = None

    @commands.Cog.listener()
    async def on_ready(self) -> None:
        if not self.daily_digest.is_running():
            self.daily_digest.start()

    async def cog_unload(self) -> None:
        if self.daily_digest.is_running():
            self.daily_digest.cancel()

    @app_commands.command(name="digest", description="Build a morning digest from recent channel history")
    @app_commands.guild_only()
    @app_commands.describe(hours="How many hours of history to include (1-168). Leave empty for the configured default.")
    async def digest(self, interaction: discord.Interaction, hours: int | None = None) -> None:
        guild = interaction.guild
        if guild is None or interaction.guild_id is None:
            await interaction.response.send_message("That command only works in a server.", ephemeral=True)
            return
        lookback = self.bot.settings.lookback_hours if hours is None else hours
        if lookback < 1 or lookback > 168:
            await interaction.response.send_message("Hours must be between 1 and 168.", ephemeral=True)
            return
        remaining = self._cooldown_remaining(guild.id)
        if remaining:
            await interaction.response.send_message(
                f"A digest was just generated here. Try again in {remaining} seconds, or use /tasks to see open work.",
                ephemeral=True,
            )
            return

        await interaction.response.defer()
        try:
            async with self._lock:
                remaining = self._cooldown_remaining(guild.id)
                if remaining:
                    await interaction.edit_original_response(
                        content=f"A digest was just generated here. Try again in {remaining} seconds."
                    )
                    return
                window_end = datetime.now(self.bot.settings.timezone)
                window_start = window_end - timedelta(hours=lookback)
                result = await self._build(
                    guild,
                    hours=lookback,
                    window_start=window_start,
                    window_end=window_end,
                )
                await self._send_to_interaction(interaction, result.pages)
                await self._record(guild.id, interaction.channel_id, result, trigger="manual")
                self._cooldown_until[guild.id] = time.monotonic() + _COOLDOWN_SECONDS
        except DigestDeliveryError as exc:
            await interaction.edit_original_response(content=str(exc))
        except Exception:
            log.exception("Manual digest failed")
            if interaction.response.is_done():
                await interaction.edit_original_response(
                    content="I couldn't build the digest. The error was logged. Please try again shortly."
                )

    @tasks.loop(minutes=1)
    async def daily_digest(self) -> None:
        try:
            await self._maybe_run_scheduled()
        except Exception:
            log.exception("Scheduled digest failed")
            self._retry_after = datetime.now(timezone.utc) + timedelta(minutes=15)

    @daily_digest.before_loop
    async def before_daily_digest(self) -> None:
        await self.bot.wait_until_ready()

    @daily_digest.error
    async def daily_digest_error(self, error: BaseException) -> None:
        log.exception("Digest scheduler crashed", exc_info=error)

    async def _maybe_run_scheduled(self) -> None:
        settings = self.bot.settings
        now_local = datetime.now(settings.timezone)
        if self._retry_after is not None and datetime.now(timezone.utc) < self._retry_after:
            return
        slot = due_slot(now_local, settings.digest_hour, settings.digest_minute, settings.catchup_hours)
        if slot is None:
            return
        slot_date = slot.date().isoformat()
        if self._done_date == slot_date:
            return

        async with self._lock:
            if self._done_date == slot_date:
                return
            channel = await self._resolve_digest_channel()
            if channel is None:
                self._retry_after = datetime.now(timezone.utc) + timedelta(minutes=15)
                if self._missing_logged != slot_date:
                    log.warning(
                        "Digest channel %s is not a text channel the bot can see. Retrying for 15 minutes at a time.",
                        settings.digest_channel_id,
                    )
                    self._missing_logged = slot_date
                return
            guild = channel.guild
            if await self.bot.db.has_scheduled_digest(guild.id, slot_date):
                self._done_date = slot_date
                return
            late = datetime.now(settings.timezone) - slot > timedelta(minutes=15)
            result = await self._build(
                guild,
                hours=settings.lookback_hours,
                window_start=slot - timedelta(hours=settings.lookback_hours),
                window_end=slot,
                late=late,
            )
            await self._send_to_channel(channel, result.pages)
            await self._record(guild.id, channel.id, result, trigger="scheduled", local_date=slot_date)
            self._done_date = slot_date
            self._retry_after = None
            log.info("Posted the scheduled digest to #%s in %s", channel.name, guild.name)

    async def _build(
        self,
        guild: discord.Guild,
        *,
        hours: int,
        window_start: datetime,
        window_end: datetime,
        late: bool = False,
    ) -> _DigestResult:
        settings = self.bot.settings
        scan = await self.bot.scanner.scan(
            guild,
            since=window_start.astimezone(timezone.utc),
            until=window_end.astimezone(timezone.utc),
        )
        pending = await self.bot.db.list_tasks(guild.id, status="pending", limit=500, oldest_first=True)
        open_questions = await self.bot.db.list_questions(guild.id, status="open", limit=100)
        recent_decisions = await self.bot.db.list_decisions_since(
            guild.id,
            utc_iso(datetime.now(timezone.utc) - timedelta(days=14)),
            limit=20,
            newest_first=True,
        )
        people = dict(scan.users)
        for task in pending:
            if task.assignee_id and task.assignee_name:
                people.setdefault(task.assignee_id, task.assignee_name)

        if scan.content_unavailable:
            draft = empty_draft(
                "Discord did not include message text, so there is nothing to summarize. "
                "Enable the Message Content Intent for this bot in the Developer Portal, then restart it."
            )
        elif scan.channels_scanned + scan.threads_scanned == 0:
            draft = empty_draft(
                "I couldn't read any text channels or active threads. "
                "Grant View Channel and Read Message History, and add the bot to private threads you want included."
            )
        elif not scan.messages:
            draft = empty_draft("No team messages were posted in this window.")
        else:
            draft = await self.bot.ai.generate(
                messages=scan.messages,
                users=people,
                pending_tasks=pending,
                open_questions=open_questions,
                recent_decisions=recent_decisions,
                window_label=format_window(window_start, window_end, settings.timezone),
                timezone=settings.timezone,
                timezone_name=settings.timezone_name,
                hours=hours,
                truncated=scan.truncated,
            )

        pending_by_id = {task.id: task for task in pending}
        done_ids: list[int] = []
        for task_id in [*draft.completed_task_ids, *infer_completed_task_ids(scan.messages, pending)]:
            if task_id in pending_by_id and task_id not in done_ids:
                done_ids.append(task_id)
        for task_id in done_ids:
            await self.bot.db.complete_task(guild.id, task_id)
        closed_titles = [pending_by_id[task_id].title for task_id in done_ids]

        question_by_id = {question.id: question for question in open_questions}
        answered_ids: list[int] = []
        for question_id in [
            *draft.answered_question_ids,
            *infer_answered_question_ids(scan.messages, open_questions),
        ]:
            if question_id in question_by_id and question_id not in answered_ids:
                answered_ids.append(question_id)
        for question_id in answered_ids:
            await self.bot.db.answer_question(guild.id, question_id)

        for task_id, title in draft.task_rewrites:
            if task_id not in pending_by_id or looks_like_quote(title):
                continue
            await self.bot.db.rename_task(guild.id, task_id, title)
            pending_by_id[task_id] = await self.bot.db.get_task(guild.id, task_id) or pending_by_id[task_id]
        for task in list(pending_by_id.values()):
            if task is None or not looks_like_quote(task.title):
                continue
            polished = polish_task_title(task.title)
            if normalize_text(polished) == normalize_text(task.title):
                continue
            renamed = await self.bot.db.rename_task(guild.id, task.id, polished)
            if renamed is not None:
                pending_by_id[task.id] = renamed
        for question in open_questions:
            polished = polish_question(question.prompt)
            if normalize_text(polished) == normalize_text(question.prompt):
                continue
            await self.bot.db.rename_question(guild.id, question.id, polished)

        new_ids: set[int] = set()
        created_now = []
        for item in draft.action_items:
            if any(_same_work(item.title, title) for title in closed_titles):
                continue
            if infer_completed_task_ids(scan.messages, [_probe_task(guild.id, item.title)]):
                continue
            assignee_id, assignee_name = _resolve_assignee(item, people)
            try:
                task, created = await self.bot.db.create_task(
                    guild_id=guild.id,
                    title=polish_task_title(item.title),
                    details=None,
                    assignee_id=assignee_id,
                    assignee_name=assignee_name,
                    source="digest",
                    created_by_id=None,
                )
            except ValueError:
                log.info("Skipped an action item with an unusable title in guild %s", guild.id)
                continue
            if created:
                new_ids.add(task.id)
                created_now.append(task)
                if task.assignee_id and task.assignee_name:
                    people.setdefault(task.assignee_id, task.assignee_name)

        for item in draft.decisions:
            try:
                await self.bot.db.create_decision(
                    guild_id=guild.id,
                    summary=item.summary,
                    context=item.context or None,
                    source="digest",
                    created_by_id=None,
                )
            except ValueError:
                continue

        for item in draft.open_questions:
            try:
                await self.bot.db.create_question(guild_id=guild.id, prompt=polish_question(item.prompt))
            except ValueError:
                continue

        total_pending = await self.bot.db.count_tasks(guild.id, status="pending")
        open_tasks = await self.bot.db.list_tasks(guild.id, status="pending", limit=500, oldest_first=True)
        by_id = {task.id: task for task in open_tasks}
        for task in created_now:
            by_id.setdefault(task.id, task)
        open_tasks = list(by_id.values())
        chosen, hidden = select_tasks_for_digest(open_tasks, new_ids)
        shown_assignees = {task.assignee_id for task in chosen if task.assignee_id}
        hidden_mentions: list[int] = []
        for task in hidden:
            if task.assignee_id and task.assignee_id not in shown_assignees and task.assignee_id not in hidden_mentions:
                hidden_mentions.append(task.assignee_id)

        completed = completed_lines(
            await self.bot.db.list_completed_since(guild.id, utc_iso(window_start), limit=5),
            settings.timezone,
        )

        notes: list[str] = []
        if late:
            notes.append("This scheduled digest was sent after its usual time because the bot was offline.")
        if scan.truncated:
            notes.append("Older messages in this window were left out so the digest stays within its scan limit.")
        if scan.channels_skipped:
            notes.append(f"Skipped {scan.channels_skipped} channels or threads the bot could not read.")
        if draft.fallback_reason == "unconfigured":
            notes.append(
                "No AI key is configured, so this digest used keyword rules. "
                "New tasks were only created from explicit requests."
            )
        elif draft.fallback_reason == "request":
            notes.append(
                "Gemini and the backup model did not return a usable digest, so this one used keyword rules."
            )

        still_open = await self.bot.db.list_questions(guild.id, status="open", limit=12)
        question_lines = [
            f"**#{question.id}** {question.prompt} (since {format_open_since(question.created_at, settings.timezone, datetime.now(settings.timezone).date())})"
            for question in still_open
        ]
        resolved = [
            f"**#{question.id}** {question.prompt}"
            for question in await self.bot.db.list_answered_since(guild.id, utc_iso(window_start), limit=5)
        ]

        model_label = "rule-based fallback" if draft.used_fallback else draft.model
        view = DigestView(
            heading_date=format_heading_date(window_end, settings.timezone),
            timezone_name=settings.timezone_name,
            lookback_label=f"Last {hours} hours",
            window_label=format_window(window_start, window_end, settings.timezone),
            executive_summary=draft.executive_summary,
            task_groups=task_groups(chosen, new_ids, settings.timezone),
            hidden_task_count=max(0, total_pending - len(chosen)),
            hidden_mentions=hidden_mentions,
            questions=question_lines,
            resolved_questions=resolved,
            completed=completed,
            notes=notes,
        )
        allowed = set(people)
        for task in open_tasks:
            if task.assignee_id:
                allowed.add(task.assignee_id)
        allowed.update(hidden_mentions)
        pages = paginate(sanitize_mentions(render_digest(view), allowed))
        log.info(
            "Built digest for guild %s with %s (%s messages, %s new tasks)",
            guild.id,
            model_label,
            len(scan.messages),
            len(new_ids),
        )
        return _DigestResult(
            pages=pages,
            message_count=len(scan.messages),
            model=model_label,
            used_fallback=draft.used_fallback,
            summary_preview=" ".join(draft.executive_summary.split()),
            window_start=utc_iso(window_start),
            window_end=utc_iso(window_end),
            lookback_hours=hours,
        )

    async def _record(
        self,
        guild_id: int,
        channel_id: int | None,
        result: _DigestResult,
        *,
        trigger: str,
        local_date: str | None = None,
    ) -> None:
        settings = self.bot.settings
        if local_date is None:
            local_date = datetime.now(settings.timezone).date().isoformat()
        try:
            await self.bot.db.log_digest(
                guild_id=guild_id,
                channel_id=channel_id,
                local_date=local_date,
                window_start=result.window_start,
                window_end=result.window_end,
                lookback_hours=result.lookback_hours,
                message_count=result.message_count,
                model=result.model,
                used_fallback=result.used_fallback,
                summary_preview=result.summary_preview,
                trigger=trigger,
            )
        except Exception:
            log.exception("Digest was sent but the log write failed")

    async def _resolve_digest_channel(self) -> discord.TextChannel | discord.Thread | None:
        channel_id = self.bot.settings.digest_channel_id
        channel = self.bot.get_channel(channel_id)
        if channel is None:
            try:
                channel = await self.bot.fetch_channel(channel_id)
            except discord.HTTPException:
                return None
        if isinstance(channel, (discord.TextChannel, discord.Thread)):
            return channel
        log.error("DIGEST_CHANNEL_ID %s is not a text channel or thread", channel_id)
        return None

    async def _send_to_channel(
        self,
        channel: discord.TextChannel | discord.Thread,
        pages: list[str],
    ) -> None:
        me = channel.guild.me
        if me is not None:
            permissions = channel.permissions_for(me)
            can_send = (
                permissions.send_messages_in_threads
                if isinstance(channel, discord.Thread)
                else permissions.send_messages
            )
            if not can_send:
                raise DigestDeliveryError(
                    f"I can't send messages in #{channel.name}. Grant Send Messages in that channel."
                )
        for page in pages:
            await channel.send(page[:2000])

    async def _send_to_interaction(self, interaction: discord.Interaction, pages: list[str]) -> None:
        await interaction.edit_original_response(content=pages[0][:2000])
        for page in pages[1:]:
            await interaction.followup.send(page[:2000])

    def _cooldown_remaining(self, guild_id: int) -> int:
        until = self._cooldown_until.get(guild_id)
        if until is None:
            return 0
        remaining = until - time.monotonic()
        if remaining <= 0:
            self._cooldown_until.pop(guild_id, None)
            return 0
        return max(1, int(remaining))


class _DigestResult:
    def __init__(
        self,
        *,
        pages: list[str],
        message_count: int,
        model: str,
        used_fallback: bool,
        summary_preview: str,
        window_start: str,
        window_end: str,
        lookback_hours: int,
    ) -> None:
        self.pages = pages
        self.message_count = message_count
        self.model = model
        self.used_fallback = used_fallback
        self.summary_preview = summary_preview
        self.window_start = window_start
        self.window_end = window_end
        self.lookback_hours = lookback_hours


def _probe_task(guild_id: int, title: str) -> Task:
    return Task(
        id=0,
        guild_id=guild_id,
        title=title,
        details=None,
        assignee_id=None,
        assignee_name=None,
        status="pending",
        source="digest",
        created_at="1970-01-01T00:00:00+00:00",
        completed_at=None,
        created_by_id=None,
    )


def _same_work(left: str, right: str) -> bool:
    return normalize_text(left) == normalize_text(right) or similar_text(left, right)


def _resolve_assignee(item: ActionDraft, people: dict[int, str]) -> tuple[int | None, str | None]:
    if item.assignee_id is not None and item.assignee_id in people:
        return item.assignee_id, people[item.assignee_id]
    if item.assignee_name:
        needle = " ".join(item.assignee_name.casefold().split())
        matches = [user_id for user_id, name in people.items() if " ".join(name.casefold().split()) == needle]
        if len(matches) == 1:
            user_id = matches[0]
            return user_id, people[user_id]
        return None, item.assignee_name[:80]
    return None, None


async def setup(bot: DigestBot) -> None:
    await bot.add_cog(DigestCog(bot))
