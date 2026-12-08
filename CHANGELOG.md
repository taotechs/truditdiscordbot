# Changelog

This bot uses [semantic versioning](https://semver.org/):

- **Patch** (`1.0.1`): a fix that does not change what the digest or commands do.
- **Minor** (`1.1.0`): a new section, command, or behavior that existing servers can keep using.
- **Major** (`2.0.0`): a change that breaks a command, saved data, or the way a digest is read.

The number lives in `version.py`. Update that file and add a section here in the same change. When the change is pushed, tag that commit `vX.Y.Z`.

## 1.2.0

- Messages in the job queue channel are deleted once they are older than 24 hours. Pinned messages stay.
- A weekly list of verified job posts is posted on Monday at 08:00. `/jobs` posts the last seven days immediately.

## 1.1.1

- A model outage no longer leaves the summary as one raw question.
- Quoted tasks and questions are cleaned even when the model does not rewrite them. Greetings such as "Good morning" and "Please" are removed, and titles are cut on a word.
- The OpenRouter backup no longer uses `openrouter/free`, which sometimes returns an empty answer. It asks Nemotron instead, and Gemini is given 25 seconds before that backup runs.

## 1.1.0

- The executive summary is a short overview of the server, without message counts or a most-active list.
- Channel notes are removed.
- Action items are one line, and near-duplicate tasks are not added again.
- A later message can finish a task or answer a question, including in another channel.
- Open questions stay listed until they are answered.
- Key decisions are kept for the next run and are no longer printed.
- Quoted pending tasks are rewritten into one instruction, and casual requests are included.

## 1.0.0

- First production bot: morning digest, tasks, decisions, and `/digest`, `/task`, `/tasks`, `/done`, `/decision`.
- Gemini is tried first. OpenRouter runs when Gemini does not return a usable digest. Keyword rules are last.
