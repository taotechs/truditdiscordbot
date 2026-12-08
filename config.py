"""Load, cast, and validate environment configuration."""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass
from pathlib import Path
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent

_PLACEHOLDERS = {
    "replace-me",
    "your-discord-token",
    "your-openrouter-key",
    "changeme",
    "todo",
}
_LOG_LEVELS = {"DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"}
_OPENROUTER_CONTENT_MODEL = "nvidia/nemotron-3-ultra-550b-a55b:free"


class ConfigError(Exception):
    """Raised when required settings are missing or invalid."""

    def __init__(self, problems: list[str]) -> None:
        self.problems = problems
        bullets = "\n".join(f"- {problem}" for problem in problems)
        super().__init__(f"Invalid configuration:\n{bullets}")


@dataclass(frozen=True)
class AIProvider:
    """One OpenAI-compatible chat endpoint. Tried in list order."""

    name: str
    api_key: str
    base_url: str
    model: str


@dataclass(frozen=True)
class Settings:
    """Runtime settings. Paths are absolute and the timezone is resolved."""

    discord_token: str
    guild_id: int | None
    digest_channel_id: int
    digest_hour: int
    digest_minute: int
    catchup_hours: int
    timezone_name: str
    timezone: ZoneInfo
    lookback_hours: int
    ai_api_key: str
    ai_base_url: str
    ai_model: str
    ai_site_url: str
    ai_app_name: str
    ai_timeout: float
    ai_enabled: bool
    providers: tuple[AIProvider, ...]
    database_path: str
    max_messages: int
    max_messages_per_channel: int
    max_transcript_chars: int
    log_level: str
    startup_warnings: tuple[str, ...]
    job_queue_channel_id: int | None
    job_queue_max_age_hours: int
    job_verified_channel_id: int | None
    job_roundup_channel_id: int | None
    job_roundup_weekday: int
    job_roundup_hour: int
    job_roundup_minute: int
    job_roundup_catchup_hours: int


def configure_logging(level_name: str) -> None:
    """Send operational logs to stdout. Quiet the HTTP libraries unless debugging."""

    level = getattr(logging, level_name.upper(), logging.INFO)
    logging.basicConfig(
        level=level,
        format="%(asctime)s %(levelname)-8s %(name)s: %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )
    if level > logging.DEBUG:
        logging.getLogger("discord.http").setLevel(logging.WARNING)
        logging.getLogger("httpx").setLevel(logging.WARNING)
        logging.getLogger("httpcore").setLevel(logging.WARNING)


def load_settings() -> Settings:
    """Read `.env` without overriding real environment variables, then validate."""

    load_dotenv(ROOT / ".env", override=False)
    problems: list[str] = []

    def integer(name: str, default: int, minimum: int, maximum: int) -> int:
        raw = os.getenv(name, "").strip()
        if not raw:
            return default
        try:
            value = int(raw)
        except ValueError:
            problems.append(f"{name} must be an integer")
            return default
        if value < minimum or value > maximum:
            problems.append(f"{name} must be between {minimum} and {maximum}")
            return default
        return value

    token = os.getenv("DISCORD_TOKEN", "").strip()
    if not token or _is_placeholder(token):
        problems.append(
            "DISCORD_TOKEN is required. Paste the bot token from the Discord Developer Portal."
        )

    guild_id = _snowflake(problems, "DISCORD_GUILD_ID", os.getenv("DISCORD_GUILD_ID", ""), required=False)
    channel_id = _snowflake(
        problems,
        "DIGEST_CHANNEL_ID",
        os.getenv("DIGEST_CHANNEL_ID", ""),
        required=True,
    )

    timezone_name = os.getenv("TIMEZONE", "Africa/Lagos").strip() or "Africa/Lagos"
    try:
        timezone = ZoneInfo(timezone_name)
    except ZoneInfoNotFoundError:
        problems.append(f"TIMEZONE {timezone_name!r} is not a valid IANA timezone")
        timezone = ZoneInfo("UTC")

    log_level = os.getenv("LOG_LEVEL", "INFO").strip().upper() or "INFO"
    if log_level not in _LOG_LEVELS:
        problems.append("LOG_LEVEL must be DEBUG, INFO, WARNING, ERROR, or CRITICAL")
        log_level = "INFO"

    base_url = os.getenv("AI_BASE_URL", "https://openrouter.ai/api/v1").strip().rstrip("/")
    if not base_url:
        base_url = "https://openrouter.ai/api/v1"
    if not base_url.startswith(("http://", "https://")):
        problems.append("AI_BASE_URL must start with http:// or https://")

    model = os.getenv("AI_MODEL", "openrouter/free").strip() or "openrouter/free"
    site_url = os.getenv("AI_SITE_URL", "http://localhost").strip() or "http://localhost"
    app_name = os.getenv("AI_APP_NAME", "Morning Digest Bot").strip() or "Morning Digest Bot"
    api_key = os.getenv("AI_API_KEY", "").strip()
    fallback_key = os.getenv("AI_FALLBACK_API_KEY", "").strip()
    fallback_url = os.getenv("AI_FALLBACK_BASE_URL", "https://openrouter.ai/api/v1").strip().rstrip("/")
    if not fallback_url:
        fallback_url = "https://openrouter.ai/api/v1"
    fallback_model = os.getenv("AI_FALLBACK_MODEL", _OPENROUTER_CONTENT_MODEL).strip() or _OPENROUTER_CONTENT_MODEL
    providers_list: list[AIProvider] = []
    primary = _provider("primary", api_key, base_url, model, problems)
    if primary is not None:
        providers_list.append(primary)
    if fallback_key and not _is_placeholder(fallback_key):
        fallback = _provider("fallback", fallback_key, fallback_url, fallback_model, problems)
        if fallback is not None:
            providers_list.append(fallback)
    providers = tuple(providers_list)
    ai_enabled = bool(providers)
    warnings: list[str] = []
    if not ai_enabled:
        warnings.append(
            "No AI key is configured. Digests will use the rule-based fallback "
            "until AI_API_KEY or AI_FALLBACK_API_KEY is set."
        )

    raw_path = os.getenv("DATABASE_PATH", "data/digest.db").strip() or "data/digest.db"
    database_path = Path(raw_path).expanduser()
    if not database_path.is_absolute():
        database_path = ROOT / database_path

    job_queue_channel_id = _snowflake(
        problems,
        "JOB_QUEUE_CHANNEL_ID",
        os.getenv("JOB_QUEUE_CHANNEL_ID", ""),
        required=False,
    )
    job_verified_channel_id = _snowflake(
        problems,
        "JOB_VERIFIED_CHANNEL_ID",
        os.getenv("JOB_VERIFIED_CHANNEL_ID", ""),
        required=False,
    )
    job_roundup_channel_id = _snowflake(
        problems,
        "JOB_ROUNDUP_CHANNEL_ID",
        os.getenv("JOB_ROUNDUP_CHANNEL_ID", ""),
        required=False,
    )
    if (
        job_queue_channel_id is not None
        and channel_id is not None
        and job_queue_channel_id == channel_id
    ):
        warnings.append(
            "JOB_QUEUE_CHANNEL_ID is the same as DIGEST_CHANNEL_ID. "
            "Messages in the morning digest channel older than the queue age will be deleted."
        )

    digest_hour = integer("DIGEST_HOUR", 8, 0, 23)
    digest_minute = integer("DIGEST_MINUTE", 0, 0, 59)
    catchup_hours = integer("DIGEST_CATCHUP_HOURS", 3, 0, 23)
    lookback_hours = integer("LOOKBACK_HOURS", 24, 1, 168)
    ai_timeout = integer("AI_TIMEOUT_SECONDS", 60, 10, 180)
    max_messages = integer("MAX_MESSAGES", 500, 50, 5000)
    max_per_channel = integer("MAX_MESSAGES_PER_CHANNEL", 100, 10, 500)
    max_transcript = integer("MAX_TRANSCRIPT_CHARS", 14000, 2000, 60000)
    job_queue_max_age_hours = integer("JOB_QUEUE_MAX_AGE_HOURS", 24, 1, 168)
    job_roundup_weekday = integer("JOB_ROUNDUP_WEEKDAY", 0, 0, 6)
    job_roundup_hour = integer("JOB_ROUNDUP_HOUR", 8, 0, 23)
    job_roundup_minute = integer("JOB_ROUNDUP_MINUTE", 0, 0, 59)
    job_roundup_catchup_hours = integer("JOB_ROUNDUP_CATCHUP_HOURS", 18, 0, 48)

    if problems:
        raise ConfigError(problems)
    if channel_id is None:
        raise ConfigError(["DIGEST_CHANNEL_ID is required"])

    return Settings(
        discord_token=token,
        guild_id=guild_id,
        digest_channel_id=channel_id,
        digest_hour=digest_hour,
        digest_minute=digest_minute,
        catchup_hours=catchup_hours,
        timezone_name=timezone_name,
        timezone=timezone,
        lookback_hours=lookback_hours,
        ai_api_key=api_key,
        ai_base_url=base_url,
        ai_model=model,
        ai_site_url=site_url,
        ai_app_name=app_name,
        ai_timeout=float(ai_timeout),
        ai_enabled=ai_enabled,
        providers=providers,
        database_path=str(database_path),
        max_messages=max_messages,
        max_messages_per_channel=max_per_channel,
        max_transcript_chars=max_transcript,
        log_level=log_level,
        startup_warnings=tuple(warnings),
        job_queue_channel_id=job_queue_channel_id,
        job_queue_max_age_hours=job_queue_max_age_hours,
        job_verified_channel_id=job_verified_channel_id,
        job_roundup_channel_id=job_roundup_channel_id,
        job_roundup_weekday=job_roundup_weekday,
        job_roundup_hour=job_roundup_hour,
        job_roundup_minute=job_roundup_minute,
        job_roundup_catchup_hours=job_roundup_catchup_hours,
    )


def _provider(
    name: str,
    api_key: str,
    base_url: str,
    model: str,
    problems: list[str],
) -> AIProvider | None:
    if not api_key or _is_placeholder(api_key):
        return None
    if not base_url.startswith(("http://", "https://")):
        problems.append(f"{name} AI base URL must start with http:// or https://")
        return None
    if not model:
        problems.append(f"{name} AI model is empty")
        return None
    return AIProvider(name=_label(base_url, name), api_key=api_key, base_url=base_url, model=model)


def _label(base_url: str, default: str) -> str:
    lowered = base_url.casefold()
    if "openrouter.ai" in lowered:
        return "OpenRouter"
    if "googleapis.com" in lowered:
        return "Gemini"
    if "groq.com" in lowered:
        return "Groq"
    return default


def _is_placeholder(value: str) -> bool:
    lowered = value.strip().casefold()
    return lowered in _PLACEHOLDERS or lowered.startswith(("your-", "your_"))


def _snowflake(problems: list[str], name: str, raw: str, *, required: bool) -> int | None:
    text = raw.strip()
    if not text:
        if required:
            problems.append(f"{name} is required")
        return None
    if _is_placeholder(text):
        problems.append(f"{name} is still a placeholder")
        return None
    try:
        value = int(text)
    except ValueError:
        problems.append(f"{name} must be an integer")
        return None
    if value < 10_000_000:
        problems.append(f"{name} does not look like a Discord snowflake")
        return None
    return value
