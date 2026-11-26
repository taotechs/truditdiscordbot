"""Read recent human messages from text channels and active threads."""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from datetime import datetime, timezone

import discord

from config import Settings

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class ScannedMessage:
    location: str
    author_id: int
    author_name: str
    content: str
    created_at: datetime
    mention_ids: tuple[int, ...]


@dataclass
class ScanResult:
    messages: list[ScannedMessage] = field(default_factory=list)
    users: dict[int, str] = field(default_factory=dict)
    channels_scanned: int = 0
    threads_scanned: int = 0
    channels_skipped: int = 0
    messages_seen: int = 0
    truncated: bool = False
    content_unavailable: bool = False


class ChannelScanner:
    """Scan every readable text channel and active thread in a guild.

    `until` is exclusive. Scheduled digests pass the morning slot so a late
    catch-up does not pull in messages posted later that day.
    """

    def __init__(self, settings: Settings) -> None:
        self._settings = settings

    async def scan(
        self,
        guild: discord.Guild,
        *,
        since: datetime,
        until: datetime | None = None,
    ) -> ScanResult:
        result = ScanResult()
        me = guild.me
        if me is None:
            log.warning("Could not resolve the bot member in guild %s", guild.id)
            result.channels_skipped += 1
            return result

        since_utc = _as_utc(since)
        until_utc = _as_utc(until) if until is not None else None
        if until_utc is not None and until_utc <= since_utc:
            return result

        for channel in sorted(guild.text_channels, key=lambda item: (item.position, item.id)):
            await self._scan_target(channel, me, result, since_utc, until_utc, kind="channel")
        for thread in await self._active_threads(guild):
            await self._scan_target(thread, me, result, since_utc, until_utc, kind="thread")

        result.messages.sort(key=lambda message: (message.created_at, message.location))
        if len(result.messages) > self._settings.max_messages:
            result.messages = result.messages[-self._settings.max_messages :]
            result.truncated = True
        if result.messages_seen > 0 and not result.messages:
            result.content_unavailable = True

        log.info(
            "Scanned guild %s: %s readable messages (%s seen), %s channels, %s threads, %s skipped, truncated=%s",
            guild.id,
            len(result.messages),
            result.messages_seen,
            result.channels_scanned,
            result.threads_scanned,
            result.channels_skipped,
            result.truncated,
        )
        return result

    async def _scan_target(
        self,
        channel: discord.TextChannel | discord.Thread,
        me: discord.Member,
        result: ScanResult,
        since: datetime,
        until: datetime | None,
        *,
        kind: str,
    ) -> None:
        name = getattr(channel, "name", channel.id)
        if _is_nsfw(channel):
            log.debug("Skipping NSFW #%s", name)
            return
        if not _can_read(channel, me):
            result.channels_skipped += 1
            return
        try:
            await self._read(channel, result, since, until)
        except discord.Forbidden:
            result.channels_skipped += 1
            log.debug("No permission to read #%s", name)
            return
        except discord.HTTPException as exc:
            result.channels_skipped += 1
            log.warning("Failed to read #%s: %s", name, exc)
            return
        if kind == "thread":
            result.threads_scanned += 1
        else:
            result.channels_scanned += 1

    async def _read(
        self,
        channel: discord.TextChannel | discord.Thread,
        result: ScanResult,
        since: datetime,
        until: datetime | None,
    ) -> None:
        per_channel = self._settings.max_messages_per_channel
        api_limit = per_channel + 1
        readable = 0
        seen_api = 0
        if until is None:
            history = channel.history(limit=api_limit, after=since, oldest_first=False)
        else:
            history = channel.history(limit=api_limit, after=since, before=until, oldest_first=False)
        async for message in history:
            seen_api += 1
            if not _allowed(message):
                continue
            result.messages_seen += 1
            content = _content(message)
            if not content:
                continue
            if readable >= per_channel:
                result.truncated = True
                break
            readable += 1
            author_name = _display_name(message.author)
            _remember(result, message.author.id, author_name)
            mention_ids: list[int] = []
            for user in message.mentions:
                if user.bot:
                    continue
                mention_ids.append(user.id)
                _remember(result, user.id, _display_name(user))
            result.messages.append(
                ScannedMessage(
                    location=_location(channel),
                    author_id=message.author.id,
                    author_name=author_name,
                    content=content,
                    created_at=message.created_at,
                    mention_ids=tuple(mention_ids),
                )
            )
        if seen_api >= api_limit:
            result.truncated = True

    async def _active_threads(self, guild: discord.Guild) -> list[discord.Thread]:
        try:
            threads = await guild.active_threads()
        except discord.HTTPException as exc:
            log.warning("Could not list active threads in guild %s: %s", guild.id, exc)
            return []
        return [thread for thread in threads if not thread.archived]


def _as_utc(moment: datetime) -> datetime:
    if moment.tzinfo is None:
        return moment.replace(tzinfo=timezone.utc)
    return moment.astimezone(timezone.utc)


def _allowed(message: discord.Message) -> bool:
    if message.author.bot:
        return False
    allowed = {discord.MessageType.default, discord.MessageType.reply}
    starter = getattr(discord.MessageType, "thread_starter_message", None)
    if starter is not None:
        allowed.add(starter)
    return message.type in allowed


def _content(message: discord.Message) -> str:
    parts = [" ".join(message.content.split())]
    if message.attachments:
        names = ", ".join(attachment.filename for attachment in message.attachments[:3])
        parts.append(f"[attachment: {names}]")
    if message.stickers:
        names = ", ".join(sticker.name for sticker in message.stickers[:3])
        parts.append(f"[sticker: {names}]")
    text = " ".join(part for part in parts if part).strip()
    if len(text) > 500:
        return text[:497] + "..."
    return text


def _location(channel: discord.TextChannel | discord.Thread) -> str:
    if isinstance(channel, discord.Thread):
        parent = channel.parent.name if channel.parent is not None else "thread"
        return f"{parent} / {channel.name}"
    return channel.name


def _display_name(user: discord.abc.User) -> str:
    name = getattr(user, "display_name", None) or getattr(user, "name", "user")
    return " ".join(str(name).split())[:80] or "user"


def _remember(result: ScanResult, user_id: int, name: str) -> None:
    if user_id not in result.users and name:
        result.users[user_id] = name


def _is_nsfw(channel: object) -> bool:
    checker = getattr(channel, "is_nsfw", None)
    if callable(checker) and checker():
        return True
    parent = getattr(channel, "parent", None)
    parent_checker = getattr(parent, "is_nsfw", None)
    return bool(callable(parent_checker) and parent_checker())


def _can_read(channel: discord.TextChannel | discord.Thread, me: discord.Member) -> bool:
    permissions = channel.permissions_for(me)
    return bool(permissions.view_channel and permissions.read_message_history)
