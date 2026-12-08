"""Delete aged queue messages and post a weekly list of verified jobs."""

from __future__ import annotations

import logging
from datetime import datetime, timedelta, timezone
from typing import TYPE_CHECKING

import discord
from discord import app_commands
from discord.ext import commands, tasks

from utils.formatting import paginate, render_job_roundup

if TYPE_CHECKING:
    from bot import DigestBot

log = logging.getLogger(__name__)

_ROUNDUP_LIMIT = 40
_PURGE_LIMIT = 200


def due_weekly(
    now: datetime,
    weekday: int,
    hour: int,
    minute: int,
    catchup_hours: int,
) -> datetime | None:
    """Return this week's slot when now is inside the catch-up window after it.

    weekday uses Monday = 0, the same as datetime.weekday().
    """

    if now.tzinfo is None:
        raise ValueError("now must be timezone-aware")
    today_slot = now.replace(hour=hour, minute=minute, second=0, microsecond=0)
    days_since = (now.weekday() - weekday) % 7
    slot = today_slot - timedelta(days=days_since)
    if slot > now:
        slot -= timedelta(days=7)
    grace = timedelta(hours=catchup_hours) if catchup_hours > 0 else timedelta(minutes=2)
    if now - slot <= grace:
        return slot
    return None


class JobsCog(commands.Cog):
    """Community job queue cleanup and the weekly verified list."""

    def __init__(self, bot: DigestBot) -> None:
        self.bot = bot
        self._purged_notice: str | None = None
        self._roundup_done: str | None = None

    @commands.Cog.listener()
    async def on_ready(self) -> None:
        if self.bot.settings.job_queue_channel_id is not None and not self.purge_queue.is_running():
            self.purge_queue.start()
        if self.bot.settings.job_verified_channel_id is not None and not self.weekly_roundup.is_running():
            self.weekly_roundup.start()

    async def cog_unload(self) -> None:
        if self.purge_queue.is_running():
            self.purge_queue.cancel()
        if self.weekly_roundup.is_running():
            self.weekly_roundup.cancel()

    @app_commands.command(name="jobs", description="Post this week's verified job list now")
    @app_commands.guild_only()
    async def jobs(self, interaction: discord.Interaction) -> None:
        settings = self.bot.settings
        if settings.job_verified_channel_id is None:
            await interaction.response.send_message(
                "JOB_VERIFIED_CHANNEL_ID is not set, so there is no verified list to build.",
                ephemeral=True,
            )
            return
        await interaction.response.defer(ephemeral=True)
        try:
            channel = await self._text_channel(settings.job_verified_channel_id)
            if channel is None:
                await interaction.edit_original_response(content="I can't see the verified jobs channel.")
                return
            destination = await self._roundup_channel()
            if destination is None:
                await interaction.edit_original_response(content="I can't see the channel that should receive the list.")
                return
            now = datetime.now(settings.timezone)
            window_end = now
            window_start = now - timedelta(days=7)
            pages, count = await self._roundup_pages(channel, window_start, window_end)
            for page in pages:
                await destination.send(page[:2000])
            await interaction.edit_original_response(
                content=f"Posted {count} verified job{'s' if count != 1 else ''} to #{destination.name}."
            )
        except discord.Forbidden:
            await interaction.edit_original_response(
                content="I need Read Message History in the verified channel and Send Messages in the roundup channel."
            )
        except Exception:
            log.exception("Manual job roundup failed")
            await interaction.edit_original_response(content="I couldn't build the job list. The error was logged.")

    @tasks.loop(minutes=10)
    async def purge_queue(self) -> None:
        settings = self.bot.settings
        channel_id = settings.job_queue_channel_id
        if channel_id is None:
            return
        channel = await self._text_channel(channel_id)
        if channel is None:
            self._warn_once(f"missing:{channel_id}", "Job queue channel %s is not a text channel the bot can see.", channel_id)
            return
        me = channel.guild.me
        if me is not None:
            permissions = channel.permissions_for(me)
            if not permissions.manage_messages or not permissions.read_message_history:
                self._warn_once(
                    f"perm:{channel.id}",
                    "I can't delete aged messages in #%s. Grant Manage Messages and Read Message History.",
                    channel.name,
                )
                return
        cutoff = datetime.now(timezone.utc) - timedelta(hours=settings.job_queue_max_age_hours)
        try:
            deleted = await channel.purge(
                limit=_PURGE_LIMIT,
                before=cutoff,
                check=lambda message: not message.pinned,
                oldest_first=True,
                bulk=True,
                reason=f"Queue message older than {settings.job_queue_max_age_hours} hours",
            )
        except discord.Forbidden:
            self._warn_once(f"forbidden:{channel.id}", "Discord refused queue cleanup in #%s.", channel.name)
            return
        except discord.HTTPException:
            log.exception("Queue cleanup failed in #%s", channel.name)
            return
        if deleted:
            log.info("Deleted %s message(s) older than %sh in #%s", len(deleted), settings.job_queue_max_age_hours, channel.name)

    @purge_queue.before_loop
    async def before_purge_queue(self) -> None:
        await self.bot.wait_until_ready()

    @tasks.loop(minutes=1)
    async def weekly_roundup(self) -> None:
        settings = self.bot.settings
        if settings.job_verified_channel_id is None:
            return
        now_local = datetime.now(settings.timezone)
        slot = due_weekly(
            now_local,
            settings.job_roundup_weekday,
            settings.job_roundup_hour,
            settings.job_roundup_minute,
            settings.job_roundup_catchup_hours,
        )
        if slot is None:
            return
        week_key = slot.date().isoformat()
        if self._roundup_done == week_key:
            return
        verified = await self._text_channel(settings.job_verified_channel_id)
        destination = await self._roundup_channel()
        if verified is None or destination is None:
            return
        if await self.bot.db.has_job_roundup(verified.guild.id, week_key):
            self._roundup_done = week_key
            return
        try:
            pages, count = await self._roundup_pages(verified, slot - timedelta(days=7), slot)
            for page in pages:
                await destination.send(page[:2000])
            await self.bot.db.log_job_roundup(
                guild_id=verified.guild.id,
                channel_id=destination.id,
                week_start=week_key,
                job_count=count,
            )
        except discord.Forbidden:
            log.warning("I can't post the weekly job list. Check Read Message History and Send Messages.")
            return
        except Exception:
            log.exception("Weekly job roundup failed")
            return
        self._roundup_done = week_key
        log.info("Posted the weekly job list (%s posts) to #%s", count, destination.name)

    @weekly_roundup.before_loop
    async def before_weekly_roundup(self) -> None:
        await self.bot.wait_until_ready()

    async def _roundup_channel(self) -> discord.TextChannel | None:
        settings = self.bot.settings
        channel_id = settings.job_roundup_channel_id or settings.job_verified_channel_id
        if channel_id is None:
            return None
        return await self._text_channel(channel_id)

    async def _roundup_pages(
        self,
        verified: discord.TextChannel,
        window_start: datetime,
        window_end: datetime,
    ) -> tuple[list[str], int]:
        posts, omitted = await _collect_jobs(verified, window_start, window_end)
        settings = self.bot.settings
        local_start = window_start.astimezone(settings.timezone)
        local_end = window_end.astimezone(settings.timezone)
        heading = f"{local_start.day} {local_start.strftime('%b')} – {local_end.day} {local_end.strftime('%b %Y')}"
        text = render_job_roundup(
            heading_range=heading,
            timezone_name=settings.timezone_name,
            posts=posts,
            omitted=omitted,
        )
        return paginate(text), len(posts)

    async def _text_channel(self, channel_id: int) -> discord.TextChannel | None:
        channel = self.bot.get_channel(channel_id)
        if channel is None:
            try:
                channel = await self.bot.fetch_channel(channel_id)
            except discord.HTTPException:
                return None
        if isinstance(channel, discord.TextChannel):
            return channel
        return None

    def _warn_once(self, key: str, template: str, *args: object) -> None:
        if self._purged_notice == key:
            return
        self._purged_notice = key
        log.warning(template, *args)


async def _collect_jobs(
    channel: discord.TextChannel,
    window_start: datetime,
    window_end: datetime,
) -> tuple[list[tuple[str, str, str]], int]:
    start = window_start.astimezone(timezone.utc)
    end = window_end.astimezone(timezone.utc)
    found: list[tuple[datetime, tuple[str, str, str]]] = []
    async for message in channel.history(after=start, before=end, limit=500, oldest_first=True):
        if message.author.bot:
            continue
        excerpt = _excerpt(message)
        if not excerpt:
            continue
        author = message.author.display_name
        url = message.jump_url
        found.append((message.created_at, (author, excerpt, url)))
    found.sort(key=lambda item: item[0])
    posts = [item[1] for item in found[:_ROUNDUP_LIMIT]]
    omitted = max(0, len(found) - len(posts))
    return posts, omitted


def _excerpt(message: discord.Message) -> str:
    text = message.content or ""
    if not text and message.embeds:
        text = message.embeds[0].title or message.embeds[0].description or ""
    text = " ".join(text.split())
    if not text:
        return ""
    if len(text) > 140:
        cut = text[:140].rsplit(" ", 1)[0]
        text = (cut or text[:140]).rstrip(".,;:") + "…"
    return text


async def setup(bot: DigestBot) -> None:
    await bot.add_cog(JobsCog(bot))
