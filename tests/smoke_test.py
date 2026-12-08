"""Offline checks for scheduling, storage, parsing, and slash-command registration."""

from __future__ import annotations

import asyncio
import os
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace
from zoneinfo import ZoneInfo

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from cogs.digest import due_slot  # noqa: E402
from cogs.jobs import due_weekly  # noqa: E402
from config import ConfigError, load_settings  # noqa: E402
from services.ai_service import (  # noqa: E402
    build_rule_based_digest,
    digest_from_model_text,
    looks_like_quote,
    parse_snowflake,
    polish_question,
    polish_task_title,
)
from services.database import Database, Task, normalize_text, similar_text, utc_iso  # noqa: E402
from services.scanner import ScannedMessage  # noqa: E402
from utils.formatting import (  # noqa: E402
    MESSAGE_LIMIT,
    DigestView,
    paginate,
    render_digest,
    render_job_roundup,
    sanitize_mentions,
    select_tasks_for_digest,
)

FAILURES: list[str] = []


def check(name: str, fn) -> None:
    try:
        fn()
        print(f"PASS {name}")
    except Exception as exc:
        FAILURES.append(name)
        print(f"FAIL {name}: {exc}")


def check_async(name: str, fn) -> None:
    try:
        asyncio.run(fn())
        print(f"PASS {name}")
    except Exception as exc:
        FAILURES.append(name)
        print(f"FAIL {name}: {exc}")


def test_schedule() -> None:
    tz = ZoneInfo("Africa/Lagos")
    morning = datetime(2026, 11, 25, 8, 0, tzinfo=tz)
    assert due_slot(datetime(2026, 11, 25, 7, 59, tzinfo=tz), 8, 0, 3) is None
    assert due_slot(datetime(2026, 11, 25, 8, 30, tzinfo=tz), 8, 0, 3) == morning
    assert due_slot(datetime(2026, 11, 25, 12, 0, tzinfo=tz), 8, 0, 3) is None
    late_evening = datetime(2026, 11, 24, 23, 0, tzinfo=tz)
    after_midnight = datetime(2026, 11, 25, 1, 0, tzinfo=tz)
    assert due_slot(after_midnight, 23, 0, 3) == late_evening
    assert due_slot(datetime(2026, 11, 25, 8, 3, tzinfo=tz), 8, 0, 0) is None
    monday = datetime(2026, 11, 23, 8, 0, tzinfo=tz)
    assert due_weekly(datetime(2026, 11, 23, 8, 30, tzinfo=tz), 0, 8, 0, 18) == monday
    assert due_weekly(datetime(2026, 11, 23, 7, 0, tzinfo=tz), 0, 8, 0, 18) is None
    assert due_weekly(datetime(2026, 11, 24, 1, 0, tzinfo=tz), 0, 8, 0, 18) == monday
    assert due_weekly(datetime(2026, 11, 24, 9, 0, tzinfo=tz), 0, 8, 0, 18) is None
    listed = render_job_roundup(
        heading_range="16 Nov – 23 Nov 2026",
        timezone_name="Africa/Lagos",
        posts=[("Ada", "Backend role at Example", "https://discord.com/channels/1/2/3")],
        omitted=0,
    )
    assert "Backend role at Example" in listed
    assert "Jobs this week" in listed
    assert "1 verified post" in listed


def test_pages_and_mentions() -> None:
    words = " ".join(["alpha"] * 2000)
    pages = paginate(words)
    assert pages
    assert all(len(page) <= MESSAGE_LIMIT for page in pages)
    assert pages[0].startswith("alpha")
    ada = 100000000000000002
    other = 100000000000000003
    cleaned = sanitize_mentions(f"Hello <@{ada}> and <@{other}> @everyone <@&99>", {ada})
    assert f"<@{ada}>" in cleaned
    assert f"<@{other}>" not in cleaned
    assert "@user" in cleaned
    assert "@everyone" not in cleaned
    assert "<@&99>" not in cleaned
    assert "\u200b" in cleaned


def test_task_selection() -> None:
    def task(number: int, assignee: int | None = None) -> SimpleNamespace:
        return SimpleNamespace(
            id=number,
            title=f"Task {number}",
            details=None,
            assignee_id=assignee,
            assignee_name="Ada" if assignee else None,
            created_at=f"2026-11-{(number % 28) + 1:02d}T08:00:00+00:00",
            completed_at=None,
        )

    older = [task(number, 100000000000000002) for number in range(1, 41)]
    fresh = [task(number, 100000000000000003) for number in (41, 42, 43)]
    chosen, hidden = select_tasks_for_digest([*older, *fresh], {41, 42, 43})
    chosen_ids = {item.id for item in chosen}
    assert {41, 42, 43} <= chosen_ids
    assert len(chosen) == 30
    assert len(hidden) == 13
    many_new = [task(number) for number in range(1, 21)]
    chosen, hidden = select_tasks_for_digest(many_new, set(range(1, 21)), limit=30, new_cap=15)
    assert len(chosen) == 15
    assert {item.id for item in chosen} == set(range(1, 16))
    assert len(hidden) == 5


def test_parser_and_fallback() -> None:
    raw = """```json
    {"executive_summary":"The team will ship Friday.",
     "channel_summaries":[{"channel":"general","summary":"Release timing was discussed.",}],
     "decisions":[{"summary":"Ship on Friday","context":"general"}],
     "action_items":[{"title":"Write the notes","details":"Include migrations","assignee_id":"100000000000000002","assignee_name":"Ada"},],
     "task_rewrites":[{"id":11,"title":"Share the CV question with Olajumoke"},{"id":12,"title":"Hi I just updated the webinar notion page and split the hosting duties between us both. Please check it out"}],
     "completed_task_ids":[4],
     "open_questions":[{"prompt":"When is the launch?"}],
     "answered_question_ids":[2]}
    ```"""
    draft = digest_from_model_text(raw, model="openrouter/free")
    assert draft.action_items[0].assignee_id == 100000000000000002
    assert draft.action_items[0].details == ""
    assert draft.task_rewrites == [(11, "Share the CV question with Olajumoke")]
    assert draft.decisions[0].summary == "Ship on Friday"
    assert draft.completed_task_ids == [4]
    assert draft.open_questions[0].prompt == "When is the launch?"
    assert draft.answered_question_ids == [2]
    assert not draft.used_fallback
    assert not hasattr(draft, "channel_summaries")

    floated = '{"executive_summary":"Ok.","action_items":[{"title":"Write notes","assignee_id":100000000000000002.0}]}'
    parsed = digest_from_model_text(floated, model="test")
    assert parsed.action_items[0].assignee_id is None
    assert parse_snowflake(True) is None
    assert parse_snowflake("12") is None

    ada = 100000000000000002
    messages = [
        ScannedMessage(
            location="general",
            author_id=100000000000000001,
            author_name="Ben",
            content=f"Ada (id:{ada}) please review the launch checklist",
            created_at=datetime(2026, 11, 25, 7, 0, tzinfo=timezone.utc),
            mention_ids=(ada,),
        ),
        ScannedMessage(
            location="general",
            author_id=ada,
            author_name="Ada",
            content="We decided to ship on Friday.",
            created_at=datetime(2026, 11, 25, 7, 5, tzinfo=timezone.utc),
            mention_ids=(),
        ),
    ]
    pending = Task(
        id=7,
        guild_id=1,
        title="Review the launch checklist",
        details=None,
        assignee_id=ada,
        assignee_name="Ada",
        status="pending",
        source="digest",
        created_at="2026-11-24T08:00:00+00:00",
        completed_at=None,
        created_by_id=None,
    )
    messages.append(
        ScannedMessage(
            location="release",
            author_id=ada,
            author_name="Ada",
            content="The launch checklist review is done.",
            created_at=datetime(2026, 11, 25, 9, 0, tzinfo=timezone.utc),
            mention_ids=(),
        )
    )
    messages.append(
        ScannedMessage(
            location="general",
            author_id=100000000000000001,
            author_name="Ben",
            content="When is the launch?",
            created_at=datetime(2026, 11, 25, 9, 5, tzinfo=timezone.utc),
            mention_ids=(),
        )
    )
    fallback = build_rule_based_digest(messages, {ada: "Ada"}, reason="request", pending_tasks=[pending])
    assert fallback.used_fallback
    assert fallback.action_items
    assert fallback.action_items[0].assignee_id == ada
    assert fallback.action_items[0].details == ""
    assert fallback.decisions
    assert "messages across" not in fallback.executive_summary
    assert "Most active" not in fallback.executive_summary
    assert 7 in fallback.completed_task_ids
    assert fallback.open_questions
    rendered = render_digest(
        DigestView(
            heading_date="Wednesday, 25 November 2026",
            timezone_name="Africa/Lagos",
            lookback_label="Last 24 hours",
            window_label="Tue 25 Nov 08:00 – Wed 26 Nov 08:00",
            executive_summary=fallback.executive_summary,
            task_groups=[],
            hidden_task_count=0,
            hidden_mentions=[],
            questions=["**#1** When is the launch?"],
            resolved_questions=[],
            completed=[],
            notes=[],
        )
    )
    assert "Channel notes" not in rendered
    assert "Key decisions" not in rendered
    assert "Open questions" in rendered
    assert looks_like_quote("Hi I just updated the webinar page and split the hosting duties")
    assert not looks_like_quote("Update the Luma profile for the webinar")
    assert polish_question("Good morning is the job verification fully automated?") == (
        "Is the job verification fully automated?"
    )
    assert polish_task_title(
        "Please share with Olajumoke - *Kemi* : I want to learn how to differentiate between a winning CV and a normal one"
    ).startswith("Share with Olajumoke:")
    assert polish_task_title(
        "Hi I just updated the webinar notion page and split the hosting duties between us both. Please check it out"
    ).startswith("Check ")
    assert "Good morning" not in polish_question("Good morning is the job verification fully automated?")
    assert "messages" not in rendered.split("## Executive summary")[0]


def test_text_matching() -> None:
    assert normalize_text("Ship Friday!") == "ship friday"
    assert similar_text(
        "We decided to ship the digest bot on Friday",
        "we decided to ship the digest bot on friday!",
    )
    assert not similar_text("Ship Friday", "Delay Friday")


async def test_database() -> None:
    with tempfile.TemporaryDirectory() as folder:
        database = Database(str(Path(folder) / "digest.db"))
        await database.connect()
        guild_id = 100000000000000010
        first, created = await database.create_task(
            guild_id=guild_id,
            title="Prepare the release notes",
            details="Include the migration",
            assignee_id=100000000000000002,
            assignee_name="Ada",
            source="manual",
            created_by_id=100000000000000001,
        )
        assert created
        duplicate, created = await database.create_task(
            guild_id=guild_id,
            title="prepare the release notes!",
            details=None,
            assignee_id=None,
            assignee_name=None,
            source="digest",
            created_by_id=None,
        )
        assert not created and duplicate.id == first.id
        assert await database.count_tasks(guild_id, status="pending") == 1
        finished = await database.complete_task(guild_id, first.id)
        assert finished is not None and finished.status == "completed"
        again = await database.complete_task(guild_id, first.id)
        assert again is not None and again.status == "completed"
        completed = await database.list_completed_since(guild_id, "2020-01-01T00:00:00+00:00")
        assert [task.id for task in completed] == [first.id]

        decision, created = await database.create_decision(
            guild_id=guild_id,
            summary="We decided to ship the digest bot on Friday",
            context="engineering",
            source="manual",
            created_by_id=100000000000000001,
        )
        assert created
        repeat, created = await database.create_decision(
            guild_id=guild_id,
            summary="we decided to ship the digest bot on friday!",
            context=None,
            source="digest",
            created_by_id=None,
        )
        assert not created and repeat.id == decision.id
        visible = await database.list_decisions_since(guild_id, utc_iso(datetime(2026, 1, 1, tzinfo=timezone.utc)))
        assert [item.id for item in visible] == [decision.id]

        assert not await database.has_scheduled_digest(guild_id, "2026-11-25")
        await database.log_digest(
            guild_id=guild_id,
            channel_id=100000000000000099,
            local_date="2026-11-25",
            window_start="2026-11-24T07:00:00+00:00",
            window_end="2026-11-25T07:00:00+00:00",
            lookback_hours=24,
            message_count=3,
            model="openrouter/free",
            used_fallback=False,
            summary_preview="Shipped.",
            trigger="scheduled",
        )
        assert await database.has_scheduled_digest(guild_id, "2026-11-25")
        await database.log_digest(
            guild_id=guild_id,
            channel_id=100000000000000099,
            local_date="2026-11-25",
            window_start="2026-11-24T07:00:00+00:00",
            window_end="2026-11-25T09:00:00+00:00",
            lookback_hours=12,
            message_count=1,
            model="manual",
            used_fallback=True,
            summary_preview="Manual.",
            trigger="manual",
        )
        question, created = await database.create_question(
            guild_id=guild_id,
            prompt="When is the launch?",
        )
        assert created
        duplicate_question, created = await database.create_question(
            guild_id=guild_id,
            prompt="when is the launch?",
        )
        assert not created
        assert duplicate_question.id == question.id
        answered = await database.answer_question(guild_id, question.id)
        assert answered is not None and answered.status == "answered"
        assert await database.list_questions(guild_id, status="open") == []
        renamed_source, created = await database.create_task(
            guild_id=guild_id,
            title="Hi I just updated the webinar notion page and split the hosting duties",
            details="In #webinars: Hi please check it out",
            assignee_id=None,
            assignee_name=None,
            source="digest",
            created_by_id=None,
        )
        assert created
        renamed = await database.rename_task(
            guild_id,
            renamed_source.id,
            "Review the split webinar hosting duties",
        )
        assert renamed is not None
        assert renamed.title == "Review the split webinar hosting duties"
        assert renamed.details is None
        await database.close()


def test_config() -> None:
    saved = os.environ.copy()
    try:
        os.environ["DISCORD_TOKEN"] = "replace-me"
        os.environ["DIGEST_CHANNEL_ID"] = "replace-me"
        os.environ["AI_API_KEY"] = "replace-me"
        try:
            load_settings()
        except ConfigError as exc:
            assert any("DISCORD_TOKEN" in problem for problem in exc.problems)
        else:
            raise AssertionError("placeholder token was accepted")

        os.environ["TIMEZONE"] = "Not/AZone"
        os.environ["DISCORD_TOKEN"] = "x" * 60
        os.environ["DIGEST_CHANNEL_ID"] = "123456789012345678"
        try:
            load_settings()
        except ConfigError as exc:
            assert any("TIMEZONE" in problem for problem in exc.problems)
        else:
            raise AssertionError("bad timezone was accepted")

        os.environ["TIMEZONE"] = "Africa/Lagos"
        os.environ["DIGEST_HOUR"] = "9"
        os.environ["AI_API_KEY"] = "replace-me"
        os.environ["AI_BASE_URL"] = "https://openrouter.ai/api/v1"
        os.environ["AI_MODEL"] = "openrouter/free"
        os.environ["AI_FALLBACK_API_KEY"] = ""
        os.environ["DATABASE_PATH"] = str(ROOT / "data" / "ignored.db")
        settings = load_settings()
        assert settings.timezone_name == "Africa/Lagos"
        assert settings.digest_hour == 9
        assert settings.ai_model == "openrouter/free"
        assert settings.ai_base_url == "https://openrouter.ai/api/v1"
        assert settings.ai_enabled is False
        assert settings.providers == ()
        assert settings.startup_warnings
        assert Path(settings.database_path).is_absolute()

        os.environ["AI_API_KEY"] = "gemini-key"
        os.environ["AI_BASE_URL"] = "https://generativelanguage.googleapis.com/v1beta/openai"
        os.environ["AI_MODEL"] = "gemini-3.8-flash"
        os.environ["AI_FALLBACK_API_KEY"] = "openrouter-key"
        os.environ["AI_FALLBACK_BASE_URL"] = "https://openrouter.ai/api/v1"
        os.environ["AI_FALLBACK_MODEL"] = "openrouter/free"
        settings = load_settings()
        assert [(provider.name, provider.model) for provider in settings.providers] == [
            ("Gemini", "gemini-3.8-flash"),
            ("OpenRouter", "openrouter/free"),
        ]
    finally:
        os.environ.clear()
        os.environ.update(saved)


async def test_command_registration() -> None:
    saved = os.environ.copy()
    try:
        with tempfile.TemporaryDirectory() as folder:
            os.environ["DISCORD_TOKEN"] = "x" * 60
            os.environ["DISCORD_GUILD_ID"] = ""
            os.environ["DIGEST_CHANNEL_ID"] = "123456789012345678"
            os.environ["TIMEZONE"] = "Africa/Lagos"
            os.environ["AI_API_KEY"] = "replace-me"
            os.environ["AI_FALLBACK_API_KEY"] = ""
            os.environ["DATABASE_PATH"] = str(Path(folder) / "digest.db")
            os.environ["LOG_LEVEL"] = "WARNING"
            settings = load_settings()
            from bot import DigestBot

            bot = DigestBot(settings)
            await bot.load_extension("cogs.digest")
            await bot.load_extension("cogs.tasks")
            await bot.load_extension("cogs.jobs")
            names = sorted(command.name for command in bot.tree.get_commands())
            assert names == ["decision", "digest", "done", "jobs", "task", "tasks"], names
            await bot.close()
    finally:
        os.environ.clear()
        os.environ.update(saved)


def main() -> None:
    check("schedule", test_schedule)
    check("pages and mentions", test_pages_and_mentions)
    check("task selection", test_task_selection)
    check("parser and fallback", test_parser_and_fallback)
    check("text matching", test_text_matching)
    check("config", test_config)
    check_async("database", test_database)
    check_async("command registration", test_command_registration)
    if FAILURES:
        print(f"{len(FAILURES)} failed: {', '.join(FAILURES)}")
        raise SystemExit(1)
    print("All smoke checks passed.")


if __name__ == "__main__":
    main()
