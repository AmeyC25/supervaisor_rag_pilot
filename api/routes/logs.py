from __future__ import annotations

import csv
import io
import json
import os
from datetime import datetime, timedelta, timezone
from typing import Any, Optional

from fastapi import APIRouter, HTTPException
from fastapi.responses import FileResponse, HTMLResponse, StreamingResponse

from telemetry.event_logger import event_logger

router = APIRouter()


def _serialize_payload_for_export(payload: Any) -> str:
    if payload is None:
        return ""
    if isinstance(payload, (dict, list)):
        try:
            return json.dumps(payload, ensure_ascii=False)
        except TypeError:
            return str(payload)
    return str(payload)


def _parse_timestamp(value: Optional[str]) -> Optional[datetime]:
    if not value:
        return None
    try:
        cleaned = value.replace("Z", "+00:00") if "Z" in value else value
        dt = datetime.fromisoformat(cleaned)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt
    except Exception:
        return None


def _stringify(val: Any) -> str:
    if val is None:
        return ""
    if isinstance(val, str):
        return val
    try:
        return str(val)
    except Exception:
        return str(val)


def _compact_text(val: Any, limit: int = 160) -> str:
    text = _stringify(val).strip()
    if len(text) <= limit:
        return text
    return text[: limit - 1].rstrip() + "..."


def _summarize_sessions(logs: list[dict], *, since: Optional[datetime] = None) -> list[dict]:
    summary: dict[str, dict[str, Any]] = {}
    for log in logs:
        sid = log.get("session_id")
        ts = _parse_timestamp(log.get("timestamp"))
        if since and ts and ts < since:
            continue
        entry = summary.setdefault(
            sid,
            {
                "session_id": sid,
                "latest": ts,
                "first": ts,
                "count": 0,
            },
        )
        entry["count"] += 1
        if ts:
            if not entry["latest"] or ts > entry["latest"]:
                entry["latest"] = ts
            if not entry["first"] or ts < entry["first"]:
                entry["first"] = ts
    sessions = []
    for _, meta in summary.items():
        sessions.append(
            {
                "session_id": meta["session_id"],
                "latest": meta["latest"].isoformat() if meta["latest"] else None,
                "first": meta["first"].isoformat() if meta["first"] else None,
                "count": meta["count"],
            }
        )
    fallback = datetime.min.replace(tzinfo=timezone.utc)
    sessions.sort(key=lambda s: _parse_timestamp(s.get("latest")) or fallback, reverse=True)
    return sessions


def _build_turns_for_session(logs: list[dict]) -> list[dict]:
    turns: dict[str, dict[str, Any]] = {}
    order: list[str] = []
    transcriptions: list[dict[str, Any]] = []
    last_turn_id: Optional[str] = None

    def ensure_turn(turn_id: str, started_at: Optional[str]) -> dict[str, Any]:
        nonlocal last_turn_id
        turn = turns.get(turn_id)
        if not turn:
            turn = {"request_id": turn_id, "started_at": started_at, "nodes": []}
            turns[turn_id] = turn
            order.append(turn_id)
        if started_at:
            existing_ts = _parse_timestamp(turn.get("started_at"))
            new_ts = _parse_timestamp(started_at)
            if existing_ts is None or (new_ts and new_ts < existing_ts):
                turn["started_at"] = started_at
        last_turn_id = turn_id
        return turn

    def add_node(turn_id: Optional[str], node: dict[str, Any]) -> None:
        if not turn_id:
            return
        turn = ensure_turn(turn_id, node.get("ts"))
        turn["nodes"].append(node)

    for log in logs:
        ts = log.get("timestamp")
        payload = log.get("payload") if isinstance(log.get("payload"), dict) else {}
        req_id = None
        if isinstance(payload, dict):
            for key in ("request_id", "requestId", "request-id"):
                if payload.get(key):
                    req_id = payload.get(key)
                    break
        etype = log.get("event_type")
        stage = log.get("stage")
        detail = log.get("detail")

        if etype == "transcription":
            transcriptions.append({"ts": ts, "payload": payload})
            continue

        if stage == "pipeline_entry":
            rid = req_id or f"turn-{len(order) + 1}"
            turn = ensure_turn(rid, ts)
            turn["query"] = payload.get("query")
            add_node(
                rid,
                {
                    "kind": "user_query",
                    "label": "User Query",
                    "ts": ts,
                    "text": _compact_text(payload.get("query") or ""),
                    "full": payload.get("query") or "",
                    "meta": payload,
                },
            )
            continue

        target_id = req_id or last_turn_id
        if not target_id:
            continue

        if stage == "router_context":
            label = "Router Context" if detail == "input_payload" else "Router Stage"
            add_node(
                target_id,
                {
                    "kind": "router_context",
                    "label": label,
                    "ts": ts,
                    "text": _compact_text(payload),
                    "full": _stringify(payload),
                    "meta": payload,
                },
            )
            continue

        if stage == "intent_router":
            if detail == "router_prompt":
                add_node(
                    target_id,
                    {
                        "kind": "router_prompt",
                        "label": "Router Prompt",
                        "ts": ts,
                        "text": _compact_text(payload.get("user_prompt") or payload),
                        "full": _stringify(payload),
                        "meta": payload,
                    },
                )
                continue
            if detail == "decision_router":
                add_node(
                    target_id,
                    {
                        "kind": "router_decision",
                        "label": "Router Output",
                        "ts": ts,
                        "text": _compact_text(payload.get("route_payload") or payload),
                        "full": _stringify(payload),
                        "meta": payload,
                    },
                )
                continue

        if etype == "tool":
            tool_label = stage or "Tool"
            add_node(
                target_id,
                {
                    "kind": "tool",
                    "label": f"{tool_label} ({detail})" if detail else tool_label,
                    "ts": ts,
                    "text": _compact_text(payload),
                    "full": _stringify(payload),
                    "meta": payload,
                },
            )
            continue

        if stage == "llm_input":
            add_node(
                target_id,
                {
                    "kind": "llm_prompt",
                    "label": "Response Prompt" if detail == "prompt_construction" else f"LLM Prompt ({detail})",
                    "ts": ts,
                    "text": _compact_text(payload.get("full_prompt") or payload.get("prompt") or payload),
                    "full": _stringify(payload),
                    "meta": payload,
                },
            )
            continue

        if stage == "llm_response":
            add_node(
                target_id,
                {
                    "kind": "llm_output",
                    "label": "LLM Output",
                    "ts": ts,
                    "text": _compact_text(payload.get("answer") or payload),
                    "full": _stringify(payload),
                    "meta": payload,
                },
            )
            add_node(
                target_id,
                {
                    "kind": "kokoro",
                    "label": "Kokoro Stream",
                    "ts": ts,
                    "text": _compact_text(payload.get("answer") or payload),
                    "full": _stringify(payload),
                    "meta": payload,
                },
            )
            continue

        if stage == "canvas_generation":
            add_node(
                target_id,
                {
                    "kind": "canvas",
                    "label": "Canvas LLM",
                    "ts": ts,
                    "text": _compact_text(payload),
                    "full": _stringify(payload),
                    "meta": payload,
                },
            )
            continue

        if stage == "pipeline_complete":
            add_node(
                target_id,
                {
                    "kind": "pipeline_complete",
                    "label": "Pipeline Complete",
                    "ts": ts,
                    "text": _compact_text(payload),
                    "full": _stringify(payload),
                    "meta": payload,
                },
            )
            continue

        if etype == "api_response":
            add_node(
                target_id,
                {
                    "kind": "api_response",
                    "label": stage or "API Response",
                    "ts": ts,
                    "text": _compact_text(payload),
                    "full": _stringify(payload),
                    "meta": payload,
                },
            )
            continue

    for item in transcriptions:
        ts = item.get("ts")
        dt = _parse_timestamp(ts)
        if not dt or not order:
            continue
        closest_id = None
        closest_diff = None
        for turn_id in order:
            start_ts = turns.get(turn_id, {}).get("started_at")
            start_dt = _parse_timestamp(start_ts) if start_ts else None
            if not start_dt:
                continue
            delta = abs((start_dt - dt).total_seconds())
            if closest_diff is None or delta < closest_diff:
                closest_diff = delta
                closest_id = turn_id
        if closest_id is not None and (closest_diff is None or closest_diff <= 300):
            payload = item.get("payload") or {}
            add_node(
                closest_id,
                {
                    "kind": "transcription",
                    "label": "Transcription",
                    "ts": ts,
                    "text": _compact_text(payload.get("transcript") or payload),
                    "full": _stringify(payload.get("transcript") or payload),
                    "meta": payload,
                },
            )

    for turn in turns.values():
        turn["nodes"].sort(key=lambda n: _parse_timestamp(n.get("ts")) or datetime.max.replace(tzinfo=timezone.utc))

    return sorted(
        turns.values(),
        key=lambda t: _parse_timestamp(t.get("started_at")) or datetime.min.replace(tzinfo=timezone.utc),
        reverse=True,
    )


@router.get("/logs")
async def list_logs(
    session_id: Optional[str] = None,
    event_type: Optional[str] = None,
    stage: Optional[str] = None,
    limit: int = 200,
    offset: int = 0,
    clear: bool = False,
):
    if clear:
        deleted = event_logger.clear_logs()
        return {"cleared": deleted}
    safe_limit = max(1, min(limit, 1000))
    safe_offset = max(0, offset)
    logs = event_logger.get_logs(
        limit=safe_limit,
        offset=safe_offset,
        session_id=session_id,
        event_type=event_type,
        stage=stage,
    )
    return {
        "logs": logs,
        "limit": safe_limit,
        "offset": safe_offset,
    }


@router.get("/logs/download")
async def download_logs(
    format: str = "db",
    session_id: Optional[str] = None,
    event_type: Optional[str] = None,
    stage: Optional[str] = None,
    limit: int = 10000,
    offset: int = 0,
):
    fmt = (format or "db").lower()
    if fmt == "db":
        db_path = event_logger.db_file_path()
        if not os.path.exists(db_path):
            raise HTTPException(status_code=404, detail="Log database not initialized")
        filename = os.path.basename(db_path)
        return FileResponse(db_path, media_type="application/x-sqlite3", filename=filename)

    safe_limit = max(1, min(limit, 50000))
    safe_offset = max(0, offset)
    logs = event_logger.get_logs(
        limit=safe_limit,
        offset=safe_offset,
        session_id=session_id,
        event_type=event_type,
        stage=stage,
        ascending=True,
    )
    headers = ["id", "timestamp", "session_id", "event_type", "stage", "detail", "payload"]
    timestamp = datetime.utcnow().strftime("%Y%m%d_%H%M%S")

    if fmt == "csv":
        output = io.StringIO()
        writer = csv.writer(output)
        writer.writerow(headers)
        for log_entry in logs:
            writer.writerow(
                [
                    log_entry.get("id"),
                    log_entry.get("timestamp"),
                    log_entry.get("session_id"),
                    log_entry.get("event_type"),
                    log_entry.get("stage"),
                    log_entry.get("detail"),
                    _serialize_payload_for_export(log_entry.get("payload")),
                ]
            )
        data = io.BytesIO(output.getvalue().encode("utf-8"))
        data.seek(0)
        filename = f"interaction_logs_{timestamp}.csv"
        return StreamingResponse(
            data,
            media_type="text/csv",
            headers={"Content-Disposition": f'attachment; filename="{filename}"'},
        )

    if fmt in {"xlsx", "excel"}:
        try:
            from openpyxl import Workbook  # type: ignore
        except ImportError as exc:  # pragma: no cover - dependency guard
            raise HTTPException(status_code=500, detail="Excel export requires openpyxl") from exc
        workbook = Workbook()
        sheet = workbook.active
        sheet.title = "Logs"
        sheet.append(headers)
        for log_entry in logs:
            sheet.append(
                [
                    log_entry.get("id"),
                    log_entry.get("timestamp"),
                    log_entry.get("session_id"),
                    log_entry.get("event_type"),
                    log_entry.get("stage"),
                    log_entry.get("detail"),
                    _serialize_payload_for_export(log_entry.get("payload")),
                ]
            )
        buffer = io.BytesIO()
        workbook.save(buffer)
        buffer.seek(0)
        filename = f"interaction_logs_{timestamp}.xlsx"
        return StreamingResponse(
            buffer,
            media_type="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            headers={"Content-Disposition": f'attachment; filename="{filename}"'},
        )

    raise HTTPException(status_code=400, detail="Unsupported format. Use db, csv, or xlsx.")


@router.get("/logs/visual/data")
async def visual_logs_data(
    session_id: Optional[str] = None,
    minutes: int = 720,
    limit: int = 2000,
):
    since: Optional[datetime] = None
    if minutes and minutes > 0:
        since = datetime.now(timezone.utc) - timedelta(minutes=minutes)

    all_logs = event_logger.get_logs(limit=5000, offset=0, ascending=False)
    sessions = _summarize_sessions(all_logs, since=since)
    selected_session = session_id or (sessions[0]["session_id"] if sessions else None)

    turns: list[dict[str, Any]] = []
    if selected_session:
        safe_limit = max(200, min(limit, 10000))
        session_logs = event_logger.get_logs(
            limit=safe_limit,
            offset=0,
            session_id=selected_session,
            ascending=True,
        )
        if since:
            session_logs = [
                log
                for log in session_logs
                if (ts := _parse_timestamp(log.get("timestamp"))) is None or ts >= since
            ]
        turns = _build_turns_for_session(session_logs)

    return {
        "sessions": sessions,
        "selected_session": selected_session,
        "turns": turns,
    }


LOGS_VISUAL_HTML = """
<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>Session Log Visualizer</title>
  <link rel="preconnect" href="https://fonts.googleapis.com">
  <link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
  <link href="https://fonts.googleapis.com/css2?family=Space+Grotesk:wght@400;500;600&family=DM+Mono:wght@400;500&display=swap" rel="stylesheet">
  <style>
    :root {
      --bg: #0a0f1a;
      --panel: #0f172a;
      --muted: #a3b3d9;
      --text: #e4ecff;
      --accent: #22d3ee;
      --router: #60a5fa;
      --tool: #f97316;
      --prompt: #8b5cf6;
      --llm: #f472b6;
      --kokoro: #34d399;
      --canvas: #fbbf24;
      --line: #1f2a44;
    }
    * { box-sizing: border-box; }
    body {
      margin: 0;
      background: radial-gradient(circle at 20% 20%, rgba(96,165,250,0.08), transparent 35%),
                  radial-gradient(circle at 80% 0%, rgba(52,211,153,0.08), transparent 30%),
                  var(--bg);
      color: var(--text);
      font-family: 'Space Grotesk', 'DM Mono', system-ui, -apple-system, sans-serif;
      padding: 24px;
    }
    .page { max-width: 1280px; margin: 0 auto; display: flex; flex-direction: column; gap: 18px; }
    header {
      display: flex; justify-content: space-between; align-items: flex-end;
      background: linear-gradient(120deg, rgba(34,211,238,0.18), rgba(79,70,229,0.12), rgba(52,211,153,0.12));
      border: 1px solid rgba(255,255,255,0.07);
      border-radius: 16px; padding: 16px 18px;
      box-shadow: 0 24px 80px rgba(0,0,0,0.25);
    }
    header h1 { margin: 0; font-size: 24px; letter-spacing: 0.4px; }
    header p { margin: 6px 0 0; color: var(--muted); font-size: 14px; }
    .controls {
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(240px, 1fr));
      gap: 12px;
    }
    .panel {
      background: var(--panel);
      border: 1px solid rgba(255,255,255,0.06);
      border-radius: 14px;
      padding: 14px;
      box-shadow: 0 20px 40px rgba(0,0,0,0.28);
    }
    label { font-size: 12px; color: var(--muted); display: block; margin-bottom: 6px; text-transform: uppercase; letter-spacing: 0.04em;}
    select, button {
      width: 100%;
      background: #111827;
      color: var(--text);
      border: 1px solid rgba(255,255,255,0.08);
      border-radius: 10px;
      padding: 10px 12px;
      font-size: 14px;
      font-family: 'Space Grotesk', sans-serif;
    }
    button {
      background: linear-gradient(135deg, #22d3ee, #0ea5e9);
      color: #041019;
      font-weight: 600;
      cursor: pointer;
      border: none;
      transition: transform 120ms ease, box-shadow 120ms ease;
    }
    button:hover { transform: translateY(-1px); box-shadow: 0 12px 30px rgba(34,211,238,0.24); }
    table { width: 100%; border-collapse: collapse; }
    th, td { padding: 10px; text-align: left; font-size: 13px; }
    th { color: var(--muted); font-weight: 600; }
    tr { border-bottom: 1px solid rgba(255,255,255,0.05); }
    tr:hover td { background: rgba(255,255,255,0.02); }
    .timeline { display: flex; flex-direction: column; gap: 14px; }
    .turn {
      background: var(--panel);
      border: 1px solid rgba(255,255,255,0.08);
      border-radius: 16px;
      padding: 12px 12px 14px;
      box-shadow: 0 14px 36px rgba(0,0,0,0.24);
    }
    .turn-header { display: flex; justify-content: space-between; align-items: center; margin-bottom: 10px; }
    .turn-header .meta { color: var(--muted); font-size: 12px; }
    .nodes { display: flex; align-items: center; flex-wrap: wrap; gap: 8px; }
    .node {
      min-width: 120px;
      padding: 12px 12px;
      position: relative;
      color: #0b0f1b;
      font-weight: 600;
      font-size: 13px;
      cursor: pointer;
      transition: transform 120ms ease, box-shadow 120ms ease;
      text-align: center;
    }
    .node:hover { transform: translateY(-2px); box-shadow: 0 10px 26px rgba(0,0,0,0.26); }
    .node .sub { display: block; color: rgba(0,0,0,0.62); font-weight: 500; font-size: 12px; margin-top: 4px; line-height: 1.2; }
    .connector {
      width: 46px; height: 2px;
      background: linear-gradient(90deg, transparent, var(--line), transparent);
      position: relative;
    }
    .connector::after {
      content: '';
      position: absolute; right: -6px; top: -4px;
      border-top: 6px solid transparent;
      border-bottom: 6px solid transparent;
      border-left: 8px solid var(--line);
    }
    .shape-square { border-radius: 12px; }
    .shape-circle { border-radius: 999px; }
    .shape-rect { border-radius: 10px; }
    .shape-hex { clip-path: polygon(25% 0%, 75% 0%, 100% 50%, 75% 100%, 25% 100%, 0% 50%); }
    .shape-diamond { clip-path: polygon(50% 0%, 100% 50%, 50% 100%, 0% 50%); }
    .shape-parallelogram { transform: skew(-12deg); }
    .shape-parallelogram .sub, .shape-parallelogram span { transform: skew(12deg); display: block; }
    .kind-user { background: linear-gradient(135deg, #22d3ee, #0ea5e9); }
    .kind-transcription { background: linear-gradient(135deg, #34d399, #059669); }
    .kind-router { background: linear-gradient(135deg, #93c5fd, #60a5fa); }
    .kind-tool { background: linear-gradient(135deg, #fbbf24, #f97316); color: #1f1300; }
    .kind-prompt { background: linear-gradient(135deg, #c084fc, #8b5cf6); }
    .kind-llm { background: linear-gradient(135deg, #f9a8d4, #f472b6); }
    .kind-kokoro { background: linear-gradient(135deg, #6ee7b7, #34d399); }
    .kind-canvas { background: linear-gradient(135deg, #fde68a, #fbbf24); color: #1f1300; }
    .kind-complete { background: linear-gradient(135deg, #c7d2fe, #818cf8); }
    .kind-api { background: linear-gradient(135deg, #67e8f9, #22d3ee); }
    .detail {
      position: sticky;
      bottom: 0;
      background: rgba(15,23,42,0.9);
      border: 1px solid rgba(255,255,255,0.08);
      border-radius: 14px;
      padding: 12px;
      backdrop-filter: blur(10px);
    }
    .detail pre {
      max-height: 200px;
      overflow: auto;
      background: #0b1222;
      border-radius: 10px;
      padding: 10px;
      border: 1px solid rgba(255,255,255,0.06);
      color: #cbd5f5;
      font-family: 'DM Mono', monospace;
      font-size: 12px;
    }
    .empty { color: var(--muted); font-size: 14px; padding: 8px 0; }
  </style>
</head>
<body>
  <div class="page">
    <header>
      <div>
        <h1>Session Log Visualizer</h1>
        <p>Navigate sessions, filter by time, and inspect every RAG turn as connected shapes.</p>
      </div>
      <div class="meta">Bubbles: squares=user, circles=transcription/kokoro, hex=LLMs, rectangles=prompts, diamonds=tools.</div>
    </header>

    <div class="controls">
      <div class="panel">
        <label for="sessionSelect">Session ID</label>
        <select id="sessionSelect"></select>
      </div>
      <div class="panel">
        <label for="timeSelect">Window</label>
        <select id="timeSelect">
          <option value="30">Last 30 minutes</option>
          <option value="180">Last 3 hours</option>
          <option value="720" selected>Last 12 hours</option>
          <option value="1440">Last 24 hours</option>
          <option value="0">All time</option>
        </select>
      </div>
      <div class="panel">
        <label>&nbsp;</label>
        <button id="refreshBtn">Refresh</button>
      </div>
    </div>

    <div class="panel">
      <label>Latest Sessions</label>
      <div class="table-wrap">
        <table>
          <thead><tr><th>Session</th><th>Latest (IST)</th><th>Events</th></tr></thead>
          <tbody id="sessionTable"></tbody>
        </table>
      </div>
    </div>

    <div class="panel">
      <label>Timeline</label>
      <div id="timeline" class="timeline"></div>
    </div>

    <div class="detail" id="detailPanel">
      <strong>Hover or click a bubble to inspect payloads.</strong>
      <pre id="detailContent">Select a node to see its content and metadata.</pre>
    </div>
  </div>

  <script>
    const state = {
      selectedSession: null,
      minutes: 720,
      data: null,
    };

    const KIND_STYLES = {
      user_query: { shape: 'shape-square', color: 'kind-user' },
      transcription: { shape: 'shape-circle', color: 'kind-transcription' },
      router_context: { shape: 'shape-rect', color: 'kind-router' },
      router_prompt: { shape: 'shape-rect', color: 'kind-router' },
      router_decision: { shape: 'shape-hex', color: 'kind-router' },
      tool: { shape: 'shape-diamond', color: 'kind-tool' },
      llm_prompt: { shape: 'shape-rect', color: 'kind-prompt' },
      llm_output: { shape: 'shape-hex', color: 'kind-llm' },
      kokoro: { shape: 'shape-circle', color: 'kind-kokoro' },
      canvas: { shape: 'shape-parallelogram', color: 'kind-canvas' },
      pipeline_complete: { shape: 'shape-hex', color: 'kind-complete' },
      api_response: { shape: 'shape-circle', color: 'kind-api' },
    };

    const sessionSelect = document.getElementById('sessionSelect');
    const timeSelect = document.getElementById('timeSelect');
    const refreshBtn = document.getElementById('refreshBtn');
    const sessionTable = document.getElementById('sessionTable');
    const timelineEl = document.getElementById('timeline');
    const detailContent = document.getElementById('detailContent');

    function toIST(ts) {
      if (!ts) return '-';
      return new Date(ts).toLocaleString('en-IN', { timeZone: 'Asia/Kolkata', hour12: false });
    }

    function renderSessions(sessions) {
      sessionTable.innerHTML = '';
      if (!sessions || !sessions.length) {
        sessionTable.innerHTML = '<tr><td colspan=\"3\" class=\"empty\">No sessions yet.</td></tr>';
        return;
      }
      sessions.forEach((s) => {
        const row = document.createElement('tr');
        row.innerHTML = `<td>${s.session_id || 'unknown'}</td><td>${toIST(s.latest)}</td><td>${s.count ?? '-'}</td>`;
        sessionTable.appendChild(row);
      });
    }

    function renderSessionDropdown(sessions) {
      sessionSelect.innerHTML = '';
      if (!sessions || !sessions.length) {
        const opt = document.createElement('option');
        opt.value = '';
        opt.textContent = 'No sessions';
        sessionSelect.appendChild(opt);
        return;
      }
      sessions.forEach((s, idx) => {
        const opt = document.createElement('option');
        opt.value = s.session_id;
        opt.textContent = s.session_id;
        if (!state.selectedSession && idx === 0) state.selectedSession = s.session_id;
        if (state.selectedSession === s.session_id) opt.selected = true;
        sessionSelect.appendChild(opt);
      });
    }

    function buildNodeEl(node) {
      const style = KIND_STYLES[node.kind] || { shape: 'shape-rect', color: 'kind-api' };
      const el = document.createElement('div');
      el.className = `node ${style.shape} ${style.color}`;
      el.title = `${node.label} @ ${toIST(node.ts)} IST`;
      const label = document.createElement('span');
      label.textContent = node.label || node.kind;
      const sub = document.createElement('span');
      sub.className = 'sub';
      sub.textContent = node.text || '';
      el.appendChild(label);
      el.appendChild(sub);
      el.dataset.full = node.full || node.text || '';
      el.dataset.meta = JSON.stringify(node.meta || {}, null, 2);
      el.dataset.label = node.label || node.kind;
      el.dataset.ts = node.ts || '';
      el.addEventListener('click', () => {
        const metaBlock = el.dataset.meta && el.dataset.meta !== '{}' ? `\\n\\nMetadata:\\n${el.dataset.meta}` : '';
        detailContent.textContent = `${el.dataset.label} (${toIST(el.dataset.ts)} IST)\\n\\n${el.dataset.full}${metaBlock}`;
      });
      return el;
    }

    function renderTurns(turns) {
      timelineEl.innerHTML = '';
      if (!turns || !turns.length) {
        timelineEl.innerHTML = '<div class=\"empty\">No events found for this window.</div>';
        return;
      }
      turns.forEach((turn) => {
        const turnEl = document.createElement('div');
        turnEl.className = 'turn';
        const head = document.createElement('div');
        head.className = 'turn-header';
        head.innerHTML = `<strong>${turn.request_id || 'turn'}</strong><div class=\"meta\">${toIST(turn.started_at)} IST${turn.query ? ' | ' + turn.query : ''}</div>`;
        turnEl.appendChild(head);
        const nodesRow = document.createElement('div');
        nodesRow.className = 'nodes';
        (turn.nodes || []).forEach((node, idx) => {
          if (idx > 0) {
            const conn = document.createElement('div');
            conn.className = 'connector';
            nodesRow.appendChild(conn);
          }
          nodesRow.appendChild(buildNodeEl(node));
        });
        turnEl.appendChild(nodesRow);
        timelineEl.appendChild(turnEl);
      });
    }

    async function loadData() {
      const params = new URLSearchParams();
      if (state.selectedSession) params.set('session_id', state.selectedSession);
      if (state.minutes !== undefined) params.set('minutes', state.minutes);
      const res = await fetch(`/logs/visual/data?${params.toString()}`);
      const data = await res.json();
      state.selectedSession = data.selected_session || state.selectedSession;
      renderSessions(data.sessions || []);
      renderSessionDropdown(data.sessions || []);
      renderTurns(data.turns || []);
    }

    sessionSelect.addEventListener('change', (e) => {
      state.selectedSession = e.target.value || null;
      loadData();
    });
    timeSelect.addEventListener('change', (e) => {
      state.minutes = Number(e.target.value);
      loadData();
    });
    refreshBtn.addEventListener('click', loadData);
    loadData();
  </script>
</body>
</html>
"""


@router.get("/logs/visual", response_class=HTMLResponse)
async def visual_logs_page():
    return HTMLResponse(content=LOGS_VISUAL_HTML)
