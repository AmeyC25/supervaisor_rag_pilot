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


def _compact_text(val: Any, limit: int = 120) -> str:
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
      --panel-2: #0b1222;
      --muted: #9fb1d9;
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
      background:
        radial-gradient(circle at 20% 20%, rgba(96,165,250,0.10), transparent 35%),
        radial-gradient(circle at 80% 0%, rgba(52,211,153,0.12), transparent 30%),
        linear-gradient(to right, rgba(255,255,255,0.03) 1px, transparent 1px),
        linear-gradient(to bottom, rgba(255,255,255,0.03) 1px, transparent 1px),
        var(--bg);
      background-size: auto, auto, 80px 80px, 80px 80px, auto;
      color: var(--text);
      font-family: 'Space Grotesk', 'DM Mono', system-ui, -apple-system, sans-serif;
      padding: 24px;
    }
    .page { max-width: 1400px; margin: 0 auto; display: flex; flex-direction: column; gap: 18px; }
    header {
      display: flex;
      justify-content: space-between;
      align-items: center;
      gap: 20px;
      flex-wrap: wrap;
      background: linear-gradient(120deg, rgba(34,211,238,0.18), rgba(79,70,229,0.12), rgba(52,211,153,0.12));
      border: 1px solid rgba(255,255,255,0.08);
      border-radius: 18px;
      padding: 16px 18px;
      box-shadow: 0 24px 80px rgba(0,0,0,0.25);
    }
    header h1 { margin: 0; font-size: 24px; letter-spacing: 0.4px; }
    header p { margin: 6px 0 0; color: var(--muted); font-size: 14px; }
    .legend { display: flex; flex-wrap: wrap; gap: 10px; align-items: center; }
    .chip {
      display: inline-flex;
      align-items: center;
      gap: 8px;
      padding: 6px 10px;
      border-radius: 999px;
      background: rgba(11,18,34,0.8);
      border: 1px solid rgba(255,255,255,0.08);
      font-size: 12px;
      color: var(--muted);
    }
    .chip-shape {
      width: 14px;
      height: 14px;
      display: inline-block;
      box-shadow: 0 0 10px rgba(0,0,0,0.25);
    }
    .controls {
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(220px, 1fr));
      gap: 12px;
    }
    .panel {
      background: rgba(15,23,42,0.88);
      border: 1px solid rgba(255,255,255,0.08);
      border-radius: 16px;
      padding: 14px;
      box-shadow: 0 20px 40px rgba(0,0,0,0.28);
      backdrop-filter: blur(6px);
    }
    label {
      font-size: 12px;
      color: var(--muted);
      display: block;
      margin-bottom: 6px;
      text-transform: uppercase;
      letter-spacing: 0.08em;
    }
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
    .layout {
      display: grid;
      grid-template-columns: minmax(0, 1fr) 360px;
      gap: 16px;
      align-items: start;
    }
    @media (max-width: 1100px) {
      .layout { grid-template-columns: 1fr; }
      .detail { position: relative; top: 0; }
    }
    .timeline { display: flex; flex-direction: column; gap: 14px; }
    .turn {
      border: 1px solid rgba(255,255,255,0.08);
      border-radius: 18px;
      padding: 14px;
      background: rgba(8,14,28,0.7);
      box-shadow: inset 0 0 0 1px rgba(255,255,255,0.02), 0 14px 36px rgba(0,0,0,0.24);
    }
    .turn-header {
      display: flex;
      justify-content: space-between;
      align-items: center;
      gap: 12px;
      flex-wrap: wrap;
      margin-bottom: 12px;
    }
    .turn-title { font-size: 16px; font-weight: 600; }
    .turn-meta { color: var(--muted); font-size: 12px; }
    .flow {
      position: relative;
      display: flex;
      flex-wrap: nowrap;
      align-items: center;
      gap: 18px;
      overflow-x: auto;
      padding: 14px 8px 10px;
      scroll-snap-type: x proximity;
    }
    .flow::before {
      content: '';
      position: absolute;
      left: 0;
      right: 0;
      top: 50%;
      height: 1px;
      background: linear-gradient(90deg, transparent, rgba(255,255,255,0.08), transparent);
      pointer-events: none;
    }
    .flow::-webkit-scrollbar { height: 6px; }
    .flow::-webkit-scrollbar-thumb {
      background: rgba(148,163,184,0.35);
      border-radius: 999px;
    }
    .edge {
      width: 54px;
      height: 2px;
      background: linear-gradient(90deg, transparent, var(--line), rgba(255,255,255,0.1));
      position: relative;
      flex: 0 0 auto;
    }
    .edge::after {
      content: '';
      position: absolute;
      right: -6px;
      top: -4px;
      border-top: 6px solid transparent;
      border-bottom: 6px solid transparent;
      border-left: 8px solid var(--line);
    }
    .node {
      flex: 0 0 auto;
      min-width: 170px;
      max-width: 240px;
      min-height: 90px;
      padding: 12px 14px;
      position: relative;
      color: #0b0f1b;
      font-weight: 600;
      font-size: 13px;
      cursor: pointer;
      transition: transform 120ms ease, box-shadow 120ms ease;
      text-align: center;
      border: 1px solid rgba(0,0,0,0.15);
      box-shadow: 0 14px 30px rgba(0,0,0,0.28);
      scroll-snap-align: start;
      overflow: hidden;
    }
    .node:hover { transform: translateY(-2px); box-shadow: 0 16px 34px rgba(0,0,0,0.32); }
    .node.selected { outline: 2px solid rgba(34,211,238,0.6); box-shadow: 0 0 0 2px rgba(34,211,238,0.25), 0 16px 34px rgba(0,0,0,0.35); }
    .node::after {
      content: attr(data-time);
      position: absolute;
      bottom: calc(100% + 8px);
      left: 50%;
      transform: translateX(-50%) translateY(6px);
      padding: 6px 10px;
      background: rgba(10,15,26,0.95);
      border: 1px solid rgba(255,255,255,0.1);
      color: var(--text);
      font-size: 11px;
      border-radius: 8px;
      opacity: 0;
      pointer-events: none;
      transition: opacity 120ms ease, transform 120ms ease;
      white-space: nowrap;
      z-index: 4;
    }
    .node:hover::after { opacity: 1; transform: translateX(-50%) translateY(0); }
    .label {
      display: flex;
      align-items: center;
      justify-content: center;
      gap: 6px;
      font-size: 11px;
      letter-spacing: 0.08em;
      text-transform: uppercase;
      color: rgba(5,10,20,0.6);
      margin-bottom: 6px;
    }
    .badge {
      display: inline-flex;
      align-items: center;
      justify-content: center;
      padding: 2px 6px;
      border-radius: 999px;
      border: 1px solid rgba(0,0,0,0.2);
      background: rgba(255,255,255,0.35);
      font-size: 10px;
    }
    .summary {
      color: rgba(5,10,20,0.75);
      font-weight: 500;
      font-size: 12px;
      line-height: 1.3;
      display: -webkit-box;
      -webkit-line-clamp: 2;
      -webkit-box-orient: vertical;
      overflow: hidden;
    }
    .shape-square { border-radius: 14px; }
    .shape-circle { border-radius: 999px; }
    .shape-rect { border-radius: 10px; }
    .shape-hex { clip-path: polygon(25% 0%, 75% 0%, 100% 50%, 75% 100%, 25% 100%, 0% 50%); }
    .shape-diamond { clip-path: polygon(50% 0%, 100% 50%, 50% 100%, 0% 50%); }
    .shape-parallelogram { transform: skew(-12deg); }
    .shape-parallelogram .label, .shape-parallelogram .summary { transform: skew(12deg); }
    .kind-user { background: linear-gradient(135deg, #22d3ee, #0ea5e9); box-shadow: 0 0 24px rgba(34,211,238,0.35); }
    .kind-transcription { background: linear-gradient(135deg, #34d399, #059669); box-shadow: 0 0 24px rgba(52,211,153,0.35); }
    .kind-router { background: linear-gradient(135deg, #93c5fd, #60a5fa); box-shadow: 0 0 24px rgba(96,165,250,0.35); }
    .kind-tool { background: linear-gradient(135deg, #fbbf24, #f97316); color: #1f1300; box-shadow: 0 0 24px rgba(249,115,22,0.35); }
    .kind-prompt { background: linear-gradient(135deg, #c084fc, #8b5cf6); box-shadow: 0 0 24px rgba(139,92,246,0.35); }
    .kind-llm { background: linear-gradient(135deg, #f9a8d4, #f472b6); box-shadow: 0 0 24px rgba(244,114,182,0.35); }
    .kind-kokoro { background: linear-gradient(135deg, #6ee7b7, #34d399); box-shadow: 0 0 24px rgba(52,211,153,0.35); }
    .kind-canvas { background: linear-gradient(135deg, #fde68a, #fbbf24); color: #1f1300; box-shadow: 0 0 24px rgba(251,191,36,0.35); }
    .kind-complete { background: linear-gradient(135deg, #c7d2fe, #818cf8); box-shadow: 0 0 24px rgba(129,140,248,0.35); }
    .kind-api { background: linear-gradient(135deg, #67e8f9, #22d3ee); box-shadow: 0 0 24px rgba(34,211,238,0.35); }
    .detail {
      position: sticky;
      top: 16px;
      background: rgba(15,23,42,0.92);
      border: 1px solid rgba(255,255,255,0.08);
      border-radius: 16px;
      padding: 14px;
    }
    .detail pre {
      max-height: 320px;
      overflow: auto;
      background: #0b1222;
      border-radius: 10px;
      padding: 12px;
      border: 1px solid rgba(255,255,255,0.06);
      color: #cbd5f5;
      font-family: 'DM Mono', monospace;
      font-size: 12px;
      white-space: pre-wrap;
    }
    .empty { color: var(--muted); font-size: 14px; padding: 8px 0; }
  </style>
</head>
<body>
  <div class="page">
    <header>
      <div>
        <h1>Session Log Visualizer</h1>
        <p>Directed graph timeline with hover timestamps and click-to-focus details.</p>
      </div>
      <div class="legend">
        <div class="chip"><span class="chip-shape shape-square kind-user"></span>User</div>
        <div class="chip"><span class="chip-shape shape-circle kind-transcription"></span>Transcription</div>
        <div class="chip"><span class="chip-shape shape-rect kind-router"></span>Router</div>
        <div class="chip"><span class="chip-shape shape-diamond kind-tool"></span>Tool</div>
        <div class="chip"><span class="chip-shape shape-rect kind-prompt"></span>Prompt</div>
        <div class="chip"><span class="chip-shape shape-hex kind-llm"></span>LLM</div>
        <div class="chip"><span class="chip-shape shape-circle kind-kokoro"></span>Kokoro</div>
        <div class="chip"><span class="chip-shape shape-parallelogram kind-canvas"></span>Canvas</div>
      </div>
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

    <div class="layout">
      <div class="panel">
        <label>Timeline</label>
        <div id="timeline" class="timeline"></div>
      </div>
      <aside class="detail panel" id="detailPanel">
        <label>Selected Node</label>
        <pre id="detailContent">Select a node to see its content and metadata.</pre>
      </aside>
    </div>
  </div>

  <script>
    const state = {
      selectedSession: null,
      minutes: 720,
      selectedNode: null,
    };

    const KIND_META = {
      user_query: { shape: 'shape-square', color: 'kind-user', icon: 'Q' },
      transcription: { shape: 'shape-circle', color: 'kind-transcription', icon: 'STT' },
      router_context: { shape: 'shape-rect', color: 'kind-router', icon: 'RC' },
      router_prompt: { shape: 'shape-rect', color: 'kind-router', icon: 'RP' },
      router_decision: { shape: 'shape-hex', color: 'kind-router', icon: 'RO' },
      tool: { shape: 'shape-diamond', color: 'kind-tool', icon: 'T' },
      llm_prompt: { shape: 'shape-rect', color: 'kind-prompt', icon: 'P' },
      llm_output: { shape: 'shape-hex', color: 'kind-llm', icon: 'LLM' },
      kokoro: { shape: 'shape-circle', color: 'kind-kokoro', icon: 'K' },
      canvas: { shape: 'shape-parallelogram', color: 'kind-canvas', icon: 'C' },
      pipeline_complete: { shape: 'shape-hex', color: 'kind-complete', icon: 'OK' },
      api_response: { shape: 'shape-circle', color: 'kind-api', icon: 'API' },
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
        sessionTable.innerHTML = '<tr><td colspan="3" class="empty">No sessions yet.</td></tr>';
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
      const meta = KIND_META[node.kind] || { shape: 'shape-rect', color: 'kind-api', icon: 'N' };
      const el = document.createElement('div');
      el.className = `node ${meta.shape} ${meta.color}`;
      el.setAttribute('data-time', `${toIST(node.ts)} IST`);
      const label = document.createElement('div');
      label.className = 'label';
      const badge = document.createElement('span');
      badge.className = 'badge';
      badge.textContent = meta.icon;
      label.appendChild(badge);
      label.appendChild(document.createTextNode(node.label || node.kind));
      const summary = document.createElement('div');
      summary.className = 'summary';
      summary.textContent = node.text || '';
      el.appendChild(label);
      el.appendChild(summary);
      el.dataset.full = node.full || node.text || '';
      el.dataset.meta = JSON.stringify(node.meta || {}, null, 2);
      el.dataset.label = node.label || node.kind;
      el.dataset.ts = node.ts || '';
      el.addEventListener('click', () => {
        if (state.selectedNode) state.selectedNode.classList.remove('selected');
        state.selectedNode = el;
        el.classList.add('selected');
        const metaBlock = el.dataset.meta && el.dataset.meta !== '{}' ? `\\n\\nMetadata:\\n${el.dataset.meta}` : '';
        detailContent.textContent = `${el.dataset.label} (${toIST(el.dataset.ts)} IST)\\n\\n${el.dataset.full}${metaBlock}`;
      });
      return el;
    }

    function renderTurns(turns) {
      timelineEl.innerHTML = '';
      if (!turns || !turns.length) {
        timelineEl.innerHTML = '<div class="empty">No events found for this window.</div>';
        return;
      }
      turns.forEach((turn) => {
        const turnEl = document.createElement('div');
        turnEl.className = 'turn';
        const head = document.createElement('div');
        head.className = 'turn-header';
        const queryText = turn.query ? (turn.query.length > 90 ? turn.query.slice(0, 90) + '...' : turn.query) : '';
        head.innerHTML = `<div class="turn-title">${turn.request_id || 'turn'}</div><div class="turn-meta">${toIST(turn.started_at)} IST${queryText ? ' | ' + queryText : ''}</div>`;
        turnEl.appendChild(head);
        const flow = document.createElement('div');
        flow.className = 'flow';
        (turn.nodes || []).forEach((node, idx) => {
          if (idx > 0) {
            const edge = document.createElement('div');
            edge.className = 'edge';
            flow.appendChild(edge);
          }
          flow.appendChild(buildNodeEl(node));
        });
        turnEl.appendChild(flow);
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
