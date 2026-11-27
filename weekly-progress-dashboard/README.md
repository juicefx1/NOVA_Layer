# Weekly Progress Dashboard

A small, privacy-conscious dashboard for weekly project updates. It reads recent messages from configured Slack channels and progress rows from Google Sheets, combines them into a consistent weekly view, and serves KPI cards, project progress, a weekly trend, and a notes panel.

There is no OpenAI integration. The server uses read-only source access, keeps fetched content in memory for the request, and does not write messages or metrics to disk. It binds to `127.0.0.1` by default.

## Run locally

```bash
cd weekly-progress-dashboard
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
cp .env.example .env
python server.py
```

Use Python 3.10 or newer, then open <http://127.0.0.1:8000>. Before credentials are added, the dashboard displays clearly labeled sample data so the layout can be reviewed.

Edit `.env` with your source settings. `.env`, service-account JSON files, and the local virtual environment are ignored by Git. Keep credentials on the server and do not put them in `app.js` or any other browser file.

## Connect Slack

1. In Slack API, create an internal app for your workspace and add a bot user.
2. Add the read-only bot scopes `channels:history` for public channels. Add `groups:history` only if the app needs private channels.
3. Install or reinstall the app so the workspace grants the new scopes. Invite the bot to every configured channel; private channels require an explicit invitation.
4. Copy the bot token (`xoxb-…`) into `SLACK_BOT_TOKEN` in `.env`.
5. Set `SLACK_CHANNEL_IDS` to a comma-separated list of channel IDs, for example `C0123456789,C0987654321`.

The server calls `conversations.history` with the configured reporting week's start and end timestamps. It does not read DMs, search the workspace, fetch user profiles, or fetch replies in message threads. Notes shown on the dashboard include message text, so only configure channels whose updates are appropriate for dashboard viewers.

## Connect Google Sheets

1. Enable the Google Sheets API in a Google Cloud project.
2. Create a service account and download its JSON key to a private location on the server. Do not commit the key.
3. Share the progress spreadsheet with the service account email as **Viewer**.
4. Set `GOOGLE_APPLICATION_CREDENTIALS` to the key file path and set `PROGRESS_SHEET_ID` to the ID in the spreadsheet URL.
5. Set `PROGRESS_SHEET_RANGE` to the rows containing data. The default is `WeeklyProgress!A2:G`, which skips a header row.

Rows use these columns, in order:

| Column | Value | Example |
| --- | --- | --- |
| A | Project | Atlas refresh |
| B | Owner | Mina Park |
| C | Metric | Milestones |
| D | Target | 8 |
| E | Current value | 6 |
| F | Week | `2026-09-28` (week start; ISO date recommended) |
| G | Status | `on_track`, `at_risk`, `blocked`, or `complete` |

The connector reads dated historical rows as well as the current week so the trend chart can show up to eight weeks. Current-week KPIs and the project table use rows for the configured reporting week. If status is blank or unrecognized, it is inferred from completion: 100% or more is complete, 75% or more is on track, otherwise at risk.

## Settings

| Variable | Default | Purpose |
| --- | --- | --- |
| `SLACK_BOT_TOKEN` | empty | Slack bot token; never exposed by the API |
| `SLACK_CHANNEL_IDS` | empty | Comma-separated channel IDs |
| `GOOGLE_APPLICATION_CREDENTIALS` | empty | Service account JSON key path |
| `GOOGLE_SERVICE_ACCOUNT_FILE` | empty | Alternate service account path variable |
| `PROGRESS_SHEET_ID` | empty | Spreadsheet ID |
| `PROGRESS_SHEET_RANGE` | `WeeklyProgress!A2:G` | A1 range to read |
| `REPORTING_TIMEZONE` | `Asia/Seoul` | Timezone used to define Monday through Sunday |
| `HOST` | `127.0.0.1` | Network bind address; keep local unless protected by access control |
| `PORT` | `8000` | Local HTTP port |

The example file contains placeholder IDs only. Replace them with your own values. The server silently treats those placeholders as unconfigured and will keep showing sample data until at least one source has usable credentials.

## Routes and refresh behavior

- `GET /api/weekly-progress` fetches configured source data and returns the normalized model.
- `POST /api/refresh` performs the same fresh read for the dashboard's Refresh button.
- `GET /api/health` reports whether source settings are present without returning credential values.

The browser fetches current source data on page load and on demand from the Refresh button. Each request recomputes the reporting window from the configured timezone, so the dashboard rolls forward automatically each week without storing a stale snapshot.

The server is intended to run locally or behind your organization's authentication proxy. If you change the bind address to expose it to a network, put access control and TLS in front of it because Slack notes are returned to authorized dashboard viewers.
