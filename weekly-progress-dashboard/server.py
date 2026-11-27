"""Small, read-only weekly progress dashboard server."""

from __future__ import annotations

import json
import math
import os
import re
import urllib.error
import urllib.parse
import urllib.request
from datetime import date, datetime, time, timedelta, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

ROOT = Path(__file__).resolve().parent
MAX_SLACK_PAGES = 20
SLACK_PAGE_SIZE = 100
STATUS_ALIASES = {
    "on track": "on_track",
    "on_track": "on_track",
    "green": "on_track",
    "at risk": "at_risk",
    "at-risk": "at_risk",
    "at_risk": "at_risk",
    "watch": "at_risk",
    "blocked": "blocked",
    "blocker": "blocked",
    "complete": "complete",
    "completed": "complete",
    "done": "complete",
}
BLOCKER_WORDS = re.compile(r"\b(blocked|blocker|blocked by|at risk|at-risk|delay|delayed|stuck|waiting on)\b", re.I)
HIGHLIGHT_WORDS = re.compile(r"\b(shipped|launched|completed|complete|milestone|unblocked|delivered)\b", re.I)


def load_dotenv() -> None:
    """Load simple KEY=value entries without overriding process environment."""
    env_path = ROOT / ".env"
    if not env_path.is_file():
        return
    for raw_line in env_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key, value = key.strip(), value.strip().strip("\"'")
        if key and key not in os.environ:
            os.environ[key] = value


def report_window() -> tuple[datetime, datetime, str, str, str]:
    tz_name = os.getenv("REPORTING_TIMEZONE", "Asia/Seoul")
    try:
        zone = ZoneInfo(tz_name)
    except ZoneInfoNotFoundError:
        zone = timezone.utc
        tz_name = "UTC"
    now = datetime.now(zone)
    monday = (now - timedelta(days=now.weekday())).date()
    start = datetime.combine(monday, time.min, tzinfo=zone)
    end = start + timedelta(days=7)
    return start, end, monday.isoformat(), (end.date() - timedelta(days=1)).isoformat(), tz_name


def parse_number(value: Any) -> float | None:
    if value is None or str(value).strip() == "":
        return None
    if isinstance(value, (int, float)):
        number = float(value)
        return number if math.isfinite(number) else None
    text = str(value).strip().replace(",", "")
    text = text.removesuffix("%")
    try:
        number = float(text)
        return number if math.isfinite(number) else None
    except ValueError:
        return None


def normalize_status(raw_status: Any, ratio: float | None) -> str:
    status = str(raw_status or "").strip().lower()
    normalized = STATUS_ALIASES.get(status)
    if normalized:
        return normalized
    if ratio is not None and ratio >= 1:
        return "complete"
    if ratio is not None and ratio >= 0.75:
        return "on_track"
    return "at_risk"


def sheet_row_to_metric(values: list[Any], index: int) -> dict[str, Any] | None:
    row = (values + [""] * 7)[:7]
    project, owner, metric, target_raw, current_raw, week_raw, status_raw = row
    if not any(str(cell).strip() for cell in row):
        return None
    target = parse_number(target_raw)
    current = parse_number(current_raw)
    # Values above target are kept in the model; the UI caps the progress bar.
    ratio = current / target if target not in (None, 0) and current is not None else None
    week = normalize_week(week_raw)
    return {
        "id": f"metric-{index}",
        "project": str(project or "Unassigned project").strip(),
        "owner": str(owner or "Unassigned").strip(),
        "metric": str(metric or "Progress").strip(),
        "target": target,
        "current": current,
        "completion": ratio,
        "week": week,
        "status": normalize_status(status_raw, ratio),
    }


def normalize_week(value: Any) -> str:
    raw = str(value or "").strip()
    if not raw:
        return ""
    # Google Sheets may return a date cell as its serial day number when the
    # API uses UNFORMATTED_VALUE.
    if isinstance(value, (int, float)) and 20000 <= value <= 100000:
        try:
            return (date(1899, 12, 30) + timedelta(days=int(value))).isoformat()
        except (OverflowError, ValueError):
            return raw
    iso_week = re.fullmatch(r"(\d{4})-W(\d{2})", raw)
    if iso_week:
        try:
            return date.fromisocalendar(int(iso_week.group(1)), int(iso_week.group(2)), 1).isoformat()
        except ValueError:
            return ""
    try:
        return date.fromisoformat(raw[:10]).isoformat()
    except ValueError:
        pass
    for fmt in ("%m/%d/%Y", "%m/%d/%y", "%Y-W%W"):
        try:
            parsed = datetime.strptime(raw, fmt).date()
            if fmt == "%Y-W%W":
                parsed -= timedelta(days=parsed.weekday())
            return parsed.isoformat()
        except ValueError:
            continue
    return ""


def slack_api(method: str, token: str, params: dict[str, Any]) -> dict[str, Any]:
    body = urllib.parse.urlencode(params).encode("utf-8")
    request = urllib.request.Request(
        f"https://slack.com/api/{method}",
        data=body,
        headers={"Authorization": f"Bearer {token}", "Content-Type": "application/x-www-form-urlencoded"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=20) as response:
            payload = json.loads(response.read().decode("utf-8"))
    except (urllib.error.URLError, TimeoutError, json.JSONDecodeError) as exc:
        raise RuntimeError("Slack could not be reached. Check the server network and app token.") from exc
    if not payload.get("ok"):
        error = str(payload.get("error", "request_failed"))
        # Keep API diagnostics useful without echoing tokens or message content.
        raise RuntimeError(f"Slack request failed ({error}). Check token scopes and channel access.")
    return payload


def fetch_slack_notes(start: datetime, end: datetime) -> list[dict[str, Any]]:
    token = os.getenv("SLACK_BOT_TOKEN", "").strip()
    channel_ids = [item.strip() for item in os.getenv("SLACK_CHANNEL_IDS", "").split(",") if item.strip()]
    channel_ids = [item for item in channel_ids if not item.lower().startswith("your_") and item != "C0123456789"]
    if not token or not channel_ids:
        return []
    notes: list[dict[str, Any]] = []
    oldest = str(start.astimezone(timezone.utc).timestamp())
    latest = str(end.astimezone(timezone.utc).timestamp())
    for channel in channel_ids:
        cursor = ""
        for _ in range(MAX_SLACK_PAGES):
            params: dict[str, Any] = {"channel": channel, "oldest": oldest, "latest": latest, "limit": SLACK_PAGE_SIZE}
            if cursor:
                params["cursor"] = cursor
            payload = slack_api("conversations.history", token, params)
            for message in payload.get("messages", []):
                text = str(message.get("text", "")).strip()
                if not text:
                    continue
                ts = str(message.get("ts", ""))
                try:
                    created = datetime.fromtimestamp(float(ts), timezone.utc).astimezone(start.tzinfo)
                except (ValueError, TypeError, OSError):
                    created = start
                notes.append({
                    "id": f"slack-{channel}-{ts}",
                    "channel": channel,
                    "text": text,
                    "timestamp": created.isoformat(),
                    "kind": "blocker" if BLOCKER_WORDS.search(text) else "highlight" if HIGHLIGHT_WORDS.search(text) else "update",
                })
            cursor = str((payload.get("response_metadata") or {}).get("next_cursor", "")).strip()
            if not cursor:
                break
    return sorted(notes, key=lambda note: note["timestamp"], reverse=True)


def fetch_sheet_rows() -> list[list[Any]]:
    sheet_id = os.getenv("PROGRESS_SHEET_ID", "").strip()
    credential_file = os.getenv("GOOGLE_APPLICATION_CREDENTIALS", os.getenv("GOOGLE_SERVICE_ACCOUNT_FILE", "")).strip()
    if not sheet_id or not credential_file or "your_" in sheet_id.lower() or not Path(credential_file).is_file():
        return []
    try:
        import google.auth
        from google.auth.transport.requests import AuthorizedSession
    except ImportError as exc:
        raise RuntimeError("Install the dashboard requirements to enable Google Sheets access.") from exc
    try:
        credentials, _ = google.auth.load_credentials_from_file(
            credential_file,
            scopes=["https://www.googleapis.com/auth/spreadsheets.readonly"],
        )
        session = AuthorizedSession(credentials)
        sheet_range = os.getenv("PROGRESS_SHEET_RANGE", "WeeklyProgress!A2:G").strip()
        encoded_range = urllib.parse.quote(sheet_range, safe="!:$'")
        url = f"https://sheets.googleapis.com/v4/spreadsheets/{urllib.parse.quote(sheet_id, safe='')}/values/{encoded_range}?valueRenderOption=UNFORMATTED_VALUE"
        response = session.get(url, timeout=25)
        if response.status_code >= 400:
            raise RuntimeError(f"Google Sheets request failed (HTTP {response.status_code}). Check the sheet ID and service account access.")
        result = response.json()
    except RuntimeError:
        raise
    except Exception as exc:
        raise RuntimeError("Google Sheets could not be reached. Check the server network and spreadsheet access.") from exc
    return result.get("values", [])


def demo_data(start: datetime, start_date: str, end_date: str, timezone_name: str) -> dict[str, Any]:
    current_monday = start.date()
    project_specs = [
        ("Atlas refresh", "Mina Park", "Milestones", 8, 6, "on_track"),
        ("Signal pipeline", "Jae Kim", "Events validated", 12, 8, "at_risk"),
        ("Growth experiments", "Ari Chen", "Tests launched", 6, 6, "complete"),
        ("Mobile onboarding", "Noah Lee", "Completion rate", 80, 58, "blocked"),
    ]
    metrics = []
    for index, (project, owner, metric, target, current, status) in enumerate(project_specs):
        metrics.append({"id": f"demo-{index}", "project": project, "owner": owner, "metric": metric,
                        "target": target, "current": current, "completion": current / target,
                        "week": start_date, "status": status})
    trend = []
    for offset, value in enumerate((0.49, 0.55, 0.61, 0.66, 0.79)):
        monday = current_monday - timedelta(weeks=4 - offset)
        trend.append({"week": monday.isoformat(), "completion": value, "label": monday.strftime("%b %d")})
    now = datetime.now(start.tzinfo)
    notes = [
        {"id": "demo-note-1", "channel": "#proj-mobile-onboarding", "text": "Blocked on the identity provider sandbox; access request is with the platform team.", "timestamp": (now - timedelta(minutes=35)).isoformat(), "kind": "blocker"},
        {"id": "demo-note-2", "channel": "#proj-atlas-refresh", "text": "Milestone 6 shipped today. QA is reviewing the final export flow.", "timestamp": (now - timedelta(hours=2)).isoformat(), "kind": "highlight"},
        {"id": "demo-note-3", "channel": "#weekly-updates", "text": "Signal validation is moving, but two edge cases need another pass before Friday.", "timestamp": (now - timedelta(hours=5)).isoformat(), "kind": "update"},
    ]
    return compose_model(metrics, notes, trend, start_date, end_date, timezone_name, "demo", [])


def compose_model(metrics: list[dict[str, Any]], notes: list[dict[str, Any]], trend: list[dict[str, Any]],
                  start_date: str, end_date: str, timezone_name: str, source_mode: str,
                  warnings: list[str]) -> dict[str, Any]:
    # Week-start values are standard, and this also accepts an actual date
    # anywhere inside the current reporting window.
    current_metrics = [row for row in metrics if row["week"] and start_date <= row["week"] <= end_date]
    ratios = [max(0.0, min(1.0, row["completion"])) for row in current_metrics if row["completion"] is not None]
    total = len(current_metrics)
    complete_count = sum(1 for row in current_metrics if row["status"] == "complete")
    blocker_count = sum(1 for note in notes if note["kind"] == "blocker")
    average = sum(ratios) / len(ratios) if ratios else 0
    status_rank = {"complete": 0, "on_track": 1, "at_risk": 2, "blocked": 3}
    project_statuses: dict[str, str] = {}
    for row in current_metrics:
        current_status = project_statuses.get(row["project"])
        if current_status is None or status_rank[row["status"]] > status_rank[current_status]:
            project_statuses[row["project"]] = row["status"]
    if not trend and metrics:
        by_week: dict[str, list[float]] = {}
        for row in metrics:
            if row["completion"] is not None and row["week"]:
                by_week.setdefault(row["week"], []).append(max(0, min(1, row["completion"])))
        trend = [{"week": week, "completion": sum(values) / len(values),
                  "label": datetime.fromisoformat(week).strftime("%b %d")}
                 for week, values in sorted(by_week.items())[-8:]]
    return {
        "reportingWindow": {"start": start_date, "end": end_date, "timezone": timezone_name},
        "refreshedAt": datetime.now().astimezone().isoformat(timespec="minutes"),
        "sourceMode": source_mode,
        "warnings": warnings,
        "kpis": {"completion": average, "projects": len(project_statuses),
                 "onTrack": sum(1 for status in project_statuses.values() if status in ("on_track", "complete")),
                 "atRisk": sum(1 for status in project_statuses.values() if status in ("at_risk", "blocked")),
                 "riskProjects": sum(1 for status in project_statuses.values() if status == "at_risk"),
                 "blockedProjects": sum(1 for status in project_statuses.values() if status == "blocked"),
                 "blockers": blocker_count,
                 "completed": complete_count, "metricCount": total},
        "metrics": current_metrics,
        "history": trend,
        "notes": notes,
    }


def build_weekly_model() -> dict[str, Any]:
    start, end, start_date, end_date, timezone_name = report_window()
    token_present = bool(os.getenv("SLACK_BOT_TOKEN", "").strip())
    channels = [item.strip() for item in os.getenv("SLACK_CHANNEL_IDS", "").split(",") if item.strip()]
    sheet_id = os.getenv("PROGRESS_SHEET_ID", "").strip()
    credential_file = os.getenv("GOOGLE_APPLICATION_CREDENTIALS", os.getenv("GOOGLE_SERVICE_ACCOUNT_FILE", "")).strip()
    slack_ready = token_present and any(item != "C0123456789" and not item.lower().startswith("your_") for item in channels)
    sheet_ready = bool(sheet_id and credential_file and "your_" not in sheet_id.lower() and Path(credential_file).is_file())
    if not slack_ready and not sheet_ready:
        return demo_data(start, start_date, end_date, timezone_name)

    warnings: list[str] = []
    if not slack_ready:
        warnings.append("Slack is not configured; weekly notes are unavailable.")
    if not sheet_ready:
        warnings.append("Google Sheets is not configured; progress metrics are unavailable.")
    notes: list[dict[str, Any]] = []
    metrics: list[dict[str, Any]] = []
    if slack_ready:
        try:
            notes = fetch_slack_notes(start, end)
        except RuntimeError as exc:
            warnings.append(str(exc))
    if sheet_ready:
        try:
            raw_rows = fetch_sheet_rows()
            metrics = [metric for i, row in enumerate(raw_rows, start=2)
                       if (metric := sheet_row_to_metric(list(row), i)) is not None]
        except (RuntimeError, OSError, ValueError) as exc:
            warnings.append(str(exc))
    by_week: dict[str, list[float]] = {}
    for metric in metrics:
        if metric["week"] and metric["completion"] is not None:
            by_week.setdefault(metric["week"], []).append(max(0, min(1, metric["completion"])))
    trend = [{"week": week, "completion": sum(values) / len(values),
              "label": datetime.fromisoformat(week).strftime("%b %d")}
             for week, values in sorted(by_week.items())[-8:]]
    mode = "live" if not warnings else "mixed"
    return compose_model(metrics, notes, trend, start_date, end_date, timezone_name, mode, warnings)


class DashboardHandler(BaseHTTPRequestHandler):
    server_version = "WeeklyProgress/1.0"

    def do_GET(self) -> None:
        path = urllib.parse.urlsplit(self.path).path
        if path == "/api/weekly-progress":
            self.send_model()
        elif path == "/api/health":
            self.send_json({"ok": True, "configured": {
                "slack": bool(os.getenv("SLACK_BOT_TOKEN", "").strip() and os.getenv("SLACK_CHANNEL_IDS", "").strip()),
                "sheets": bool(os.getenv("PROGRESS_SHEET_ID", "").strip() and os.getenv("GOOGLE_APPLICATION_CREDENTIALS", os.getenv("GOOGLE_SERVICE_ACCOUNT_FILE", "")).strip()),
            }})
        elif path in ("/", "/index.html"):
            self.send_file("index.html", "text/html; charset=utf-8")
        elif path == "/styles.css":
            self.send_file("styles.css", "text/css; charset=utf-8")
        elif path == "/table-tweaks.css":
            self.send_file("table-tweaks.css", "text/css; charset=utf-8")
        elif path == "/app.js":
            self.send_file("app.js", "text/javascript; charset=utf-8")
        else:
            self.send_error(404)

    def do_POST(self) -> None:
        if urllib.parse.urlsplit(self.path).path == "/api/refresh":
            self.send_model()
        else:
            self.send_error(404)

    def send_model(self) -> None:
        try:
            self.send_json(build_weekly_model())
        except Exception:
            self.send_json({"error": "The weekly update could not be loaded. Check server configuration."}, status=502)

    def send_json(self, payload: dict[str, Any], status: int = 200) -> None:
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def send_file(self, name: str, content_type: str) -> None:
        body = (ROOT / name).read_bytes()
        self.send_response(200)
        self.send_header("Content-Type", content_type)
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, format: str, *args: Any) -> None:
        # Do not log request query strings, which could contain internal data.
        print(f"{self.address_string()} {self.command} {urllib.parse.urlsplit(self.path).path}")


def main() -> None:
    load_dotenv()
    port = int(os.getenv("PORT", "8000"))
    host = os.getenv("HOST", "127.0.0.1")
    server = ThreadingHTTPServer((host, port), DashboardHandler)
    display_host = "127.0.0.1" if host == "0.0.0.0" else host
    print(f"Weekly Progress Dashboard running at http://{display_host}:{port}")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopping dashboard.")
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
