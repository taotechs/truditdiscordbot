# Morning Digest Bot

Current version: **1.2.0** (`version.py`). Released versions are git tags named `v1.0.0`, `v1.1.0`, and so on. See `CHANGELOG.md`.

A Discord bot that reads the last 24 hours of server chat, writes a morning digest, and keeps a SQLite task list so unfinished work shows up again the next day.

The digest has three parts:

- an executive summary of what the server was dealing with
- action items grouped by the person responsible, with Discord mentions
- open questions that nobody has answered yet

Decisions are still saved and shown to the model on the next run, so it does not repeat them. They are not printed in the digest. `/decision` still records one.

If the language model is down or no API key is set, the bot still posts a digest from message counts and explicit requests such as “please” plus a mention, or “todo”. Pending tasks are never dropped because the model failed.

## Layout

```text
bot.py                  Entry point, intents, cog loading, slash-command sync
config.py               Environment loading and startup checks
services/database.py    Async SQLite tasks, decisions, and digest logs
services/scanner.py     Text channels and active threads
services/ai_service.py  OpenRouter (or any OpenAI-compatible API) plus fallback
cogs/digest.py          Daily schedule and /digest
cogs/tasks.py           /task, /tasks, /done, /decision
cogs/jobs.py            Queue cleanup and the weekly verified job list
utils/formatting.py     Markdown rendering and 1,950-character pages
```

## Commands

| Command | What it does |
| --- | --- |
| `/digest` | Scan this server and post a digest here. Optional `hours` from 1 to 168. |
| `/task` | Add a pending task. Optional assignee and details. |
| `/tasks` | List pending, completed, or all tasks. Does not ping anyone. |
| `/done` | Mark a task complete. Suggests open tasks as you type. |
| `/decision` | Record a decision so later digests do not treat it as new. |
| `/jobs` | Post the last 7 days of verified job posts. Does nothing until the job channels are set. |

`/done` can be used by the assignee, the person who created the task, a member with Manage Messages, or anyone when the task has no assignee.

## Job queue

Leave `JOB_QUEUE_CHANNEL_ID` and `JOB_VERIFIED_CHANNEL_ID` empty to keep this off. When they are set:

- Every 10 minutes the bot deletes messages in the queue channel that are older than `JOB_QUEUE_MAX_AGE_HOURS` (24 by default). Pinned messages are kept, so a rules post can stay. The bot needs Manage Messages and Read Message History there.
- On Monday at 08:00 in `TIMEZONE`, it posts a numbered list of human messages from the verified channel for the previous 7 days. Set `JOB_ROUNDUP_CHANNEL_ID` to send that list somewhere else. `/jobs` posts the same kind of list immediately.

The queue and the verified channel can be in a different server from the morning digest, as long as this bot is a member of that server.

The automatic post goes to `DIGEST_CHANNEL_ID` once per local morning. `/digest` works in any server the bot has joined and stores tasks for that server only. Running it twice in 90 seconds is ignored so a double-click does not call the model twice.

Open tasks stay on the list until someone completes them. The morning post always reprints that list. New items are tagged `NEW`. Older ones are tagged `PENDING`. A repeated title is not added again while the first copy is still open.

## Requirements

- Python 3.11 or newer
- A Discord application with the Message Content intent
- An OpenRouter API key if you want model summaries. Without one, the keyword fallback still runs.

`tzdata` is included because Windows needs it to resolve `Africa/Lagos`.

## Discord Developer Portal

1. Open the [Discord Developer Portal](https://discord.com/developers/applications) and create an application.
2. Open **Bot**, reset the token, and copy it into `DISCORD_TOKEN`. Treat the token like a password.
3. On the same Bot page, turn **Message Content Intent** on. Leave Server Members Intent and Presence Intent off. Save.
4. Open **OAuth2 → URL Generator**.
5. Select the scopes `bot` and `applications.commands`.
6. Select these bot permissions: View Channels, Send Messages, Send Messages in Threads, Read Message History, Embed Links.
7. Open the generated URL and invite the bot to your server.

Developer Mode (User Settings → Advanced) lets you right-click a channel or the server icon and copy its ID. Put the server ID in `DISCORD_GUILD_ID` and the digest channel ID in `DIGEST_CHANNEL_ID`.

The bot only sees private threads it has been added to. Public threads that are still active are included. NSFW channels are skipped. Messages from bots are skipped, so yesterday’s digest is not summarized again.

## Local setup

From the project folder in PowerShell:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
copy .env.example .env
notepad .env
python bot.py
```

On macOS or Linux, use `python3 -m venv .venv`, `source .venv/bin/activate`, and `cp .env.example .env`.

Paths in `.env` are resolved from the project folder, so the process can be started from another working directory. Check the bot with `/digest` before relying on the morning schedule.

Run the offline checks with:

```powershell
python tests/smoke_test.py
```

## Schedule

`DIGEST_HOUR` and `DIGEST_MINUTE` are in `TIMEZONE`. The default is 08:00 `Africa/Lagos` (UTC+1, no daylight saving).

The scheduled window ends at that clock time. A digest that runs at 08:00 covers the previous 24 hours and does not include messages posted later that morning. Those wait for the next digest.

If the process is offline at 08:00 and comes back within `DIGEST_CATCHUP_HOURS` (default 3), it still sends that morning’s digest. If it comes back later, it waits until the next scheduled time. `/digest` always runs immediately and ends the window at the current time.

Keep a single running copy. Two processes would both try to post and would lock the SQLite file.

## Environment

| Variable | Default | Purpose |
| --- | --- | --- |
| `DISCORD_TOKEN` | required | Bot token |
| `DISCORD_GUILD_ID` | empty | Sync slash commands to one server immediately. Empty syncs globally and can take up to an hour |
| `DIGEST_CHANNEL_ID` | required | Channel for the automatic morning post |
| `DIGEST_HOUR` | `8` | Hour in `TIMEZONE` |
| `DIGEST_MINUTE` | `0` | Minute in `TIMEZONE` |
| `DIGEST_CATCHUP_HOURS` | `3` | How late a missed morning post can still go out. `0` means the next day |
| `TIMEZONE` | `Africa/Lagos` | IANA timezone name |
| `LOOKBACK_HOURS` | `24` | History included in a digest |
| `AI_API_KEY` | empty | Provider key. Empty uses the keyword fallback |
| `AI_BASE_URL` | OpenRouter | Any OpenAI-compatible base URL |
| `AI_MODEL` | `openrouter/free` | Model id for that provider |
| `AI_SITE_URL` | `http://localhost` | Sent to OpenRouter as `HTTP-Referer` |
| `AI_APP_NAME` | `Morning Digest Bot` | Sent to OpenRouter as `X-Title` |
| `AI_TIMEOUT_SECONDS` | `60` | Model request timeout |
| `AI_FALLBACK_API_KEY` | empty | Second provider, used after the first one fails |
| `AI_FALLBACK_BASE_URL` | OpenRouter | OpenAI-compatible base URL for the second provider |
| `AI_FALLBACK_MODEL` | Nemotron free | Model id for the second provider |
| `DATABASE_PATH` | `data/digest.db` | SQLite file |
| `MAX_MESSAGES` | `500` | Newest messages kept per digest |
| `MAX_MESSAGES_PER_CHANNEL` | `100` | Newest messages read from one channel or thread |
| `MAX_TRANSCRIPT_CHARS` | `14000` | Transcript size sent to the model |
| `LOG_LEVEL` | `INFO` | `DEBUG`, `INFO`, `WARNING`, `ERROR`, or `CRITICAL` |

Changing `AI_BASE_URL` and `AI_MODEL` is enough to move between Gemini, OpenRouter, and Groq. If `AI_FALLBACK_API_KEY` is set, that provider is tried after the first one times out or returns an error. The keyword digest runs only when every configured provider fails. OpenRouter-only headers are sent only when the base URL contains `openrouter.ai`.

Groq example:

```text
AI_API_KEY=your-groq-key
AI_BASE_URL=https://api.groq.com/openai/v1
AI_MODEL=llama-3.3-70b-versatile
```

The model is asked to return JSON. User ids it invents are not pinged. `@everyone` and `@here` are neutralized, and role mentions do not notify.

## Railway

The `Procfile` starts a background worker:

```text
worker: python bot.py
```

SQLite on Railway’s container disk is wiped on redeploy. Mount a volume and point the database at it.

1. Push this project to GitHub. Do not commit `.env`.
2. Create a Railway project from that repo.
3. Add a volume mounted at `/data`.
4. Set the variables from `.env.example`. Use a real token, channel id, and API key. Set `DATABASE_PATH=/data/digest.db`.
5. Set the service to one replica.
6. Confirm the start command is `python bot.py`. If the platform expects a web port, this service should be a worker, not a web process. It does not listen on a port.
7. Set `PYTHON_VERSION=3.12` if the builder does not pick Python 3.11+.
8. Deploy and watch the logs for `Logged in as` and `Synced`.

After a restart on the same local day, inside the catch-up window, the bot posts the morning digest if that day’s scheduled post is not already in `digest_logs`.

## Troubleshooting

**The bot logs `PrivilegedIntentsRequired` or every digest says message text was missing.**  
Turn on Message Content Intent, save, and restart the bot.

**Slash commands do not appear.**  
Set `DISCORD_GUILD_ID` and restart. The invite URL must include the `applications.commands` scope. Global sync without a guild id can take about an hour.

**Commands appear twice.**  
That happens when the same commands were synced both to the guild and globally. Keep `DISCORD_GUILD_ID` set for a single server. Remove the stale set in the server’s Integrations menu, or clear the old guild commands in the Developer Portal, then restart once.

**The morning post never arrives.**  
Confirm `DIGEST_CHANNEL_ID` is a text channel in a server the bot has joined, and that the bot can send messages there. If you started the bot more than `DIGEST_CATCHUP_HOURS` after the scheduled time, it waits until tomorrow. Use `/digest` to test immediately.

**Tasks disappeared after a Railway deploy.**  
The database path was on the container disk. Mount a volume and set `DATABASE_PATH` to a file on that volume.

**The digest says it used keyword rules.**  
Gemini and the backup model both failed to return a usable digest, or no AI key is set. Discord itself is still connected. The bot log names the exception. Pending tasks and open questions already in SQLite are still listed. Each digest reads the last day of messages from Discord; it does not keep a copy of the chat. SQLite stores tasks, decisions, open questions, and a short log of each digest.
