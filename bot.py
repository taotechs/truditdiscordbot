#!/usr/bin/env python3
"""Morning digest bot: scan Discord, summarize the day, and track open work."""

from __future__ import annotations

import asyncio
import logging
import sys

if sys.version_info < (3, 11):
    sys.stderr.write("Python 3.11 or newer is required.\n")
    raise SystemExit(1)

import discord
from discord import app_commands
from discord.ext import commands

from config import ConfigError, Settings, configure_logging, load_settings
from version import __version__
from services.ai_service import AIService
from services.database import Database
from services.scanner import ChannelScanner

log = logging.getLogger(__name__)


class DigestBot(commands.Bot):
    """Discord client with the database, scanner, and model client attached."""

    def __init__(self, settings: Settings) -> None:
        intents = discord.Intents.default()
        intents.message_content = True
        super().__init__(
            command_prefix=commands.when_mentioned,
            intents=intents,
            help_command=None,
            allowed_mentions=discord.AllowedMentions(everyone=False, roles=False, users=True),
            activity=discord.Activity(type=discord.ActivityType.watching, name="team discussions"),
            chunk_guilds_at_startup=False,
        )
        self.settings = settings
        self.db = Database(settings.database_path)
        self.scanner = ChannelScanner(settings)
        self.ai = AIService(settings)
        self._announced = False
        self._shutdown_started = False
        self.tree.error(self._on_tree_error)

    async def setup_hook(self) -> None:
        await self.db.connect()
        await self.load_extension("cogs.digest")
        await self.load_extension("cogs.tasks")
        await self.load_extension("cogs.jobs")
        try:
            synced = await self._sync_commands()
        except discord.HTTPException:
            log.exception("Slash command sync failed. The scheduled digest will still run.")
            return
        names = ", ".join(sorted(command.name for command in synced)) or "(none)"
        scope = f"guild {self.settings.guild_id}" if self.settings.guild_id else "globally"
        log.info("Synced %s command(s) %s: %s", len(synced), scope, names)

    async def _sync_commands(self) -> list[app_commands.AppCommand]:
        if self.settings.guild_id is not None:
            guild = discord.Object(id=self.settings.guild_id)
            self.tree.copy_global_to(guild=guild)
            return await self.tree.sync(guild=guild)
        return await self.tree.sync()

    async def on_ready(self) -> None:
        if self._announced or self.user is None:
            return
        self._announced = True
        settings = self.settings
        log.info("Logged in as %s (id=%s)", self.user, self.user.id)
        log.info(
            "Morning digest at %02d:%02d %s (catch-up %sh, lookback %sh)",
            settings.digest_hour,
            settings.digest_minute,
            settings.timezone_name,
            settings.catchup_hours,
            settings.lookback_hours,
        )
        for guild in self.guilds:
            log.info("Connected to guild %s (id=%s)", guild.name, guild.id)

    async def on_command_error(self, context: commands.Context, exception: commands.CommandError) -> None:
        if isinstance(exception, commands.CommandNotFound):
            return
        log.debug("Ignored prefix command error: %s", exception)

    async def close(self) -> None:
        if not self._shutdown_started:
            self._shutdown_started = True
            try:
                await self.ai.close()
            except Exception:
                log.exception("Failed to close the AI client")
            try:
                await self.db.close()
            except Exception:
                log.exception("Failed to close the database")
        await super().close()

    async def _on_tree_error(self, interaction: discord.Interaction, error: app_commands.AppCommandError) -> None:
        original: BaseException = getattr(error, "original", error)
        if isinstance(error, app_commands.CheckFailure):
            message = "That command only works in a server."
        else:
            log.error("Slash command failed", exc_info=original)
            message = "Something went wrong while running that command. The details were logged."
        try:
            if interaction.response.is_done():
                await interaction.followup.send(message, ephemeral=True)
            else:
                await interaction.response.send_message(message, ephemeral=True)
        except discord.HTTPException:
            log.warning("Could not deliver the command error to Discord")


async def run(settings: Settings) -> None:
    for warning in settings.startup_warnings:
        log.warning("%s", warning)
    if settings.providers:
        for provider in settings.providers:
            log.info("AI provider %s model %s via %s", provider.name, provider.model, provider.base_url)
    else:
        log.info("AI is off. Digests use the rule-based fallback.")
    log.info("Morning Digest Bot %s", __version__)
    log.info("Database path %s", settings.database_path)
    bot = DigestBot(settings)
    async with bot:
        await bot.start(settings.discord_token)


def main() -> None:
    try:
        settings = load_settings()
    except ConfigError as exc:
        logging.basicConfig(level=logging.ERROR, format="%(levelname)s %(message)s")
        logging.error("%s", exc)
        raise SystemExit(1) from exc
    configure_logging(settings.log_level)
    try:
        asyncio.run(run(settings))
    except discord.LoginFailure:
        log.error("Discord rejected DISCORD_TOKEN. Generate a new token in the Developer Portal and update .env.")
        raise SystemExit(1) from None
    except discord.PrivilegedIntentsRequired:
        log.error(
            "The Message Content Intent is not enabled. Turn it on for this bot in the Discord Developer Portal, then start again."
        )
        raise SystemExit(1) from None
    except KeyboardInterrupt:
        raise SystemExit(0) from None


if __name__ == "__main__":
    main()
