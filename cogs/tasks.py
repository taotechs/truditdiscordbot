"""Slash commands for the persistent task and decision tracker."""

from __future__ import annotations

import enum
import logging
from datetime import datetime
from typing import TYPE_CHECKING
from zoneinfo import ZoneInfo

import discord
from discord import app_commands
from discord.ext import commands

from utils.formatting import format_open_since, paginate, render_task_list, sanitize_mentions

if TYPE_CHECKING:
    from bot import DigestBot
    from services.database import Task

log = logging.getLogger(__name__)


class TaskListFilter(enum.Enum):
    Pending = "pending"
    Completed = "completed"
    All = "all"


class TasksCog(commands.Cog):
    """Create, list, and complete tasks, and record decisions."""

    def __init__(self, bot: DigestBot) -> None:
        self.bot = bot

    @app_commands.command(name="task", description="Add a pending task to the tracker")
    @app_commands.guild_only()
    @app_commands.describe(
        title="Short description of the work",
        assignee="Person responsible",
        details="Extra context",
    )
    async def add_task(
        self,
        interaction: discord.Interaction,
        title: str,
        assignee: discord.Member | None = None,
        details: str | None = None,
    ) -> None:
        guild = interaction.guild
        if guild is None:
            await interaction.response.send_message("That command only works in a server.", ephemeral=True)
            return
        title = " ".join(title.split())
        if len(title) < 3:
            await interaction.response.send_message("The title needs at least 3 characters.", ephemeral=True)
            return
        if len(title) > 200:
            await interaction.response.send_message("The title must be 200 characters or fewer.", ephemeral=True)
            return
        if details is not None:
            details = " ".join(details.split())
            if len(details) > 1000:
                await interaction.response.send_message(
                    "Details must be 1000 characters or fewer.",
                    ephemeral=True,
                )
                return
            if not details:
                details = None
        if assignee is not None and assignee.bot:
            await interaction.response.send_message("Assign the task to a person, not a bot.", ephemeral=True)
            return

        task, created = await self.bot.db.create_task(
            guild_id=guild.id,
            title=title,
            details=details,
            assignee_id=assignee.id if assignee is not None else None,
            assignee_name=assignee.display_name if assignee is not None else None,
            source="manual",
            created_by_id=interaction.user.id,
        )
        if not created:
            await interaction.response.send_message(
                f"Task **#{task.id}** is already open with that title.",
                ephemeral=True,
            )
            return
        who = f" for {assignee.mention}" if assignee is not None else ""
        await interaction.response.send_message(f"Added task **#{task.id}**{who}: {task.title}")

    @app_commands.command(name="tasks", description="Show pending or completed tasks")
    @app_commands.guild_only()
    @app_commands.describe(status="Which tasks to show", assignee="Only tasks assigned to this person")
    async def list_tasks(
        self,
        interaction: discord.Interaction,
        status: TaskListFilter = TaskListFilter.Pending,
        assignee: discord.Member | None = None,
    ) -> None:
        guild = interaction.guild
        if guild is None:
            await interaction.response.send_message("That command only works in a server.", ephemeral=True)
            return
        status_value = None if status is TaskListFilter.All else status.value
        assignee_id = assignee.id if assignee is not None else None
        total = await self.bot.db.count_tasks(guild.id, status=status_value, assignee_id=assignee_id)
        tasks = await self.bot.db.list_tasks(
            guild.id,
            status=status_value,
            assignee_id=assignee_id,
            limit=20,
            oldest_first=status is not TaskListFilter.Completed,
        )
        heading = _heading(status, assignee)
        lines = [_task_line(task, self.bot.settings.timezone) for task in tasks]
        empty = "Nothing here yet. Add work with /task."
        text = render_task_list(lines, heading=heading, empty=empty)
        if total > len(tasks):
            text += f"\n\nShowing {len(tasks)} of {total}."
        pages = paginate(sanitize_mentions(text, set()))
        await interaction.response.send_message(pages[0], allowed_mentions=discord.AllowedMentions.none())
        for page in pages[1:]:
            await interaction.followup.send(page, allowed_mentions=discord.AllowedMentions.none())

    @app_commands.command(name="done", description="Mark a pending task as completed")
    @app_commands.guild_only()
    @app_commands.describe(task_id="ID of the task to complete")
    async def done(self, interaction: discord.Interaction, task_id: int) -> None:
        guild = interaction.guild
        if guild is None:
            await interaction.response.send_message("That command only works in a server.", ephemeral=True)
            return
        task = await self.bot.db.get_task(guild.id, task_id)
        if task is None:
            await interaction.response.send_message(
                "I couldn't find that task in this server.",
                ephemeral=True,
            )
            return
        if task.status == "completed":
            await interaction.response.send_message(f"Task **#{task.id}** is already completed.", ephemeral=True)
            return
        member = await _member(interaction)
        if not _can_complete(task, member):
            await interaction.response.send_message(
                "Only the assignee, the person who added the task, or someone who can manage messages can complete it.",
                ephemeral=True,
            )
            return
        updated = await self.bot.db.complete_task(guild.id, task.id)
        if updated is None:
            await interaction.response.send_message(
                "I couldn't find that task in this server.",
                ephemeral=True,
            )
            return
        await interaction.response.send_message(f"Completed **#{updated.id}** — {updated.title}")

    @done.autocomplete("task_id")
    async def done_autocomplete(
        self,
        interaction: discord.Interaction,
        current: str,
    ) -> list[app_commands.Choice[int]]:
        if interaction.guild_id is None:
            return []
        try:
            tasks = await self.bot.db.search_pending_tasks(interaction.guild_id, current, limit=25)
        except Exception:
            log.exception("Task autocomplete failed")
            return []
        choices: list[app_commands.Choice[int]] = []
        for task in tasks:
            label = f"#{task.id} {task.title}"
            if len(label) > 100:
                label = label[:97] + "..."
            choices.append(app_commands.Choice(name=label, value=task.id))
        return choices

    @app_commands.command(name="decision", description="Record a key decision")
    @app_commands.guild_only()
    @app_commands.describe(summary="What was decided", context="Why it was decided or where it applies")
    async def decision(
        self,
        interaction: discord.Interaction,
        summary: str,
        context: str | None = None,
    ) -> None:
        guild = interaction.guild
        if guild is None:
            await interaction.response.send_message("That command only works in a server.", ephemeral=True)
            return
        summary = " ".join(summary.split())
        if len(summary) < 6:
            await interaction.response.send_message(
                "The decision needs at least 6 characters.",
                ephemeral=True,
            )
            return
        if len(summary) > 300:
            await interaction.response.send_message(
                "The decision must be 300 characters or fewer.",
                ephemeral=True,
            )
            return
        if context is not None:
            context = " ".join(context.split())
            if len(context) > 1000:
                await interaction.response.send_message(
                    "Context must be 1000 characters or fewer.",
                    ephemeral=True,
                )
                return
            if not context:
                context = None
        record, created = await self.bot.db.create_decision(
            guild_id=guild.id,
            summary=summary,
            context=context,
            source="manual",
            created_by_id=interaction.user.id,
        )
        if not created:
            await interaction.response.send_message(
                f"That decision is already recorded as **#{record.id}**.",
                ephemeral=True,
            )
            return
        await interaction.response.send_message(f"Recorded decision **#{record.id}**: {record.summary}")


def _heading(status: TaskListFilter, assignee: discord.Member | None) -> str:
    label = {
        TaskListFilter.Pending: "Pending tasks",
        TaskListFilter.Completed: "Completed tasks",
        TaskListFilter.All: "All tasks",
    }[status]
    if assignee is None:
        return label
    return f"{label} for {assignee.display_name}"


def _task_line(task: Task, tz: ZoneInfo) -> str:
    who = task.assignee_name or ("Unassigned" if task.assignee_id is None else f"user {task.assignee_id}")
    details = f" — {task.details}" if task.details else ""
    today = datetime.now(tz).date()
    if task.status == "completed" and task.completed_at:
        when = format_open_since(task.completed_at, tz, today)
        return f"**#{task.id}** {task.title}{details} · {who} · completed {when}"
    since = format_open_since(task.created_at, tz, today)
    return f"**#{task.id}** {task.title}{details} · {who} · open since {since}"


def _can_complete(task: Task, member: discord.Member) -> bool:
    if member.guild_permissions.manage_messages:
        return True
    if task.created_by_id is not None and task.created_by_id == member.id:
        return True
    if task.assignee_id is not None and task.assignee_id == member.id:
        return True
    return task.assignee_id is None


async def _member(interaction: discord.Interaction) -> discord.Member:
    if isinstance(interaction.user, discord.Member):
        return interaction.user
    if interaction.guild is None:
        raise RuntimeError("missing guild")
    return await interaction.guild.fetch_member(interaction.user.id)


async def setup(bot: DigestBot) -> None:
    await bot.add_cog(TasksCog(bot))
