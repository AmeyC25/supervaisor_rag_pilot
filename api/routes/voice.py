from __future__ import annotations

import asyncio
import contextlib
import functools
import json
import random
import threading
import time
import uuid
from collections import deque
from typing import Any, Optional

from fastapi import APIRouter, WebSocket, WebSocketDisconnect
from starlette.websockets import WebSocketState

from RealtimeSTT import AudioToTextRecorder
from rag_pipeline.pipeline import EnhancedPipeline
from telemetry.event_logger import event_logger
from tts_stt.chunker import SentenceChunker
from tts_stt.kokoro_tts import KokoroStreamer

from ..core.lifecycle import (
    ACK_MESSAGES,
    AUDIO_EXECUTOR,
    MIN_GAP_BETWEEN_RECORDINGS,
    RAG_EXECUTOR,
    SILERO_SENSITIVITY,
    WEBRTC_SENSITIVITY,
    logger,
    state,
)
from ..helpers import pcm16le_to_wav_bytes
from ..utils import decode_and_resample, q_put_or_drop, send_json_safe

router = APIRouter()


@router.websocket("/ws/voice")
async def websocket_endpoint(websocket: WebSocket):
    """
    Unified voice+chat socket using the built-in faster-whisper / RealtimeSTT pipeline.

    Client can:
      1) Send BINARY audio frames
         - 4-byte little-endian header for metadata length, then UTF-8 JSON metadata, then raw PCM16LE
      2) Send TEXT control packets:
         - {"type":"text_query","text":"..."}        -> runs a normal turn with the given text
         - {"type":"context","text":"..."}           -> logs to memory only, sends NOTHING back
         - {"type":"cancel_tts"}                     -> barge-in: cancels current TTS/audio stream (if any)

    Outbound (normal turns only): "text_delta" (stream), "canvas_update", "text_chunk", "assistant_transcript", "turn_end".
    """
    await websocket.accept()
    logger.info("voice_ws.accepted")

    loop = asyncio.get_running_loop()

    session_id = websocket.headers.get("X-Session-Id") or websocket.query_params.get("session_id")
    if not session_id:
        await websocket.close(code=1008)
        return

    assert state.session_store is not None
    session = await state.session_store.get(session_id)
    if not session:
        await websocket.close(code=1008)
        return

    stt_backend = "faster-whisper"

    event_logger.log_event(
        session_id,
        "api_request",
        "voice_ws_connect",
        payload={"stt_backend": stt_backend},
    )

    messages = [{"role": "system", "content": "CanvasAgent session"}]
    ws_send_lock = asyncio.Lock()
    transcripts_q: asyncio.Queue[dict[str, Any]] = asyncio.Queue(maxsize=4)
    events_q: asyncio.Queue[dict] = asyncio.Queue(maxsize=128)
    cancel_tts_event = asyncio.Event()
    stop_event = asyncio.Event()
    tts_active = asyncio.Event()
    current_ks: Optional[KokoroStreamer] = None
    last_transcription_start_ts: Optional[float] = None

    generation = 0
    gen_lock = asyncio.Lock()
    current_turn_task: asyncio.Task | None = None

    async def bump_generation(reason: str):
        nonlocal generation, current_turn_task, current_ks
        async with gen_lock:
            generation += 1
            logger.info("barge_in: bump_generation -> %s (gen=%d)", reason, generation)
            cancel_tts_event.set()
            if current_ks:
                with contextlib.suppress(Exception):
                    current_ks.cancel()
            if current_turn_task and not current_turn_task.done():
                current_turn_task.cancel()
                with contextlib.suppress(asyncio.CancelledError, asyncio.TimeoutError):
                    await asyncio.wait_for(current_turn_task, timeout=1.0)
            await send_json_safe(websocket, {"type": "cancel_tts"}, ws_send_lock, logger)
            cancel_tts_event.clear()

    recorder: Optional[AudioToTextRecorder] = None
    recorder_ready = threading.Event()
    recorder_stop = threading.Event()

    utterance_audio_q: asyncio.Queue[bytes] = asyncio.Queue(maxsize=4)
    _pcm_chunks: deque[bytes] = deque()
    _pcm_lock = asyncio.Lock()
    _current_sample_rate = 16000

    rag_pipeline: EnhancedPipeline = session.pipeline["rag_pipeline"]

    def _trim_messages(max_len: int = 40) -> None:
        nonlocal messages
        if len(messages) > max_len:
            del messages[:-max_len]

    async def stream_short_response(text: str, label: str = "short") -> None:
        if not text or stop_event.is_set():
            return
        nonlocal current_ks

        async def _send_text_once():
            await send_json_safe(
                websocket,
                {"type": "text_delta", "data": text},
                ws_send_lock,
                logger,
            )
            await send_json_safe(
                websocket,
                {"type": "assistant_transcript", "data": text},
                ws_send_lock,
                logger,
            )

        ks = KokoroStreamer(
            stream_callback=lambda pkt: loop.call_soon_threadsafe(
                asyncio.create_task,
                send_json_safe(
                    websocket,
                    {"type": "audio_chunk", "data": pkt["audio"]},
                    ws_send_lock,
                    logger,
                ),
            ),
            voice="af_heart",
            lang_code="a",
            min_chars=10,
            max_wait_ms=200,
            chunk_bytes_sz=24_000,
            label=label,
            transcription_start_ts=None,
            on_first_audio=lambda ts: tts_active.set(),
            on_ttfa_ms=lambda ms: logger.info("metrics.kokoro_ttfa_ms label=%s kokoro_ttfa_ms=%.1f", label, ms),
            on_tta_from_transcription_ms=None,
        )
        current_ks = ks
        try:
            await _send_text_once()
            ks.feed_text(text)
            ks.flush()
        except Exception:
            logger.exception("stream_short_response.failed label=%s", label)
        finally:
            current_ks = None
            tts_active.clear()

    async def llm_worker_main():
        logger.info("llm_worker.start")

        async def handle_turn(
            user_text: str,
            wav_bytes: bytes | None,
            transcription_done_at: float | None = None,
            transcription_start_at: float | None = None,
        ):
            nonlocal generation
            async with gen_lock:
                my_gen = generation

            def is_stale() -> bool:
                return (my_gen != generation) or stop_event.is_set()

            if is_stale():
                return

            turn_id = uuid.uuid4().hex[:8]
            t0 = time.perf_counter()
            _trim_messages()
            messages.append({"role": "user", "content": user_text})
            _trim_messages()

            token_q: asyncio.Queue[str] = asyncio.Queue(maxsize=256)
            STREAM_END = object()

            ttft_ms: Optional[int] = None
            first_audio_ms: Optional[int] = None
            first_audio_since_transcription_ms: Optional[int] = None
            ttft_trigger = False
            first_audio_trigger = False
            audio_seen = False
            ks = KokoroStreamer(
                stream_callback=lambda pkt: loop.call_soon_threadsafe(
                    asyncio.create_task,
                    send_json_safe(
                        websocket,
                        {"type": "audio_chunk", "data": pkt["audio"]},
                        ws_send_lock,
                        logger,
                    ),
                ),
                voice="af_heart",
                lang_code="a",
                min_chars=120,
                max_wait_ms=350,
                chunk_bytes_sz=24_000,
                label=f"turn.{turn_id}",
                transcription_start_ts=transcription_start_at or transcription_done_at,
                on_first_audio=lambda ts: _mark_first_audio(ts),
                on_ttfa_ms=lambda ms: logger.info("metrics.kokoro_ttfa_ms turn_id=%s kokoro_ttfa_ms=%.1f", turn_id, ms),
                on_tta_from_transcription_ms=lambda ms: logger.info(
                    "metrics.kokoro_tta_from_transcription_ms turn_id=%s tta_ms=%.1f", turn_id, ms
                ),
            )
            current_ks = ks

            def _mark_first_audio(now: float) -> None:
                nonlocal first_audio_ms, first_audio_since_transcription_ms, first_audio_trigger, audio_seen
                if first_audio_trigger:
                    return
                first_audio_trigger = True
                audio_seen = True
                first_audio_ms = int((now - t0) * 1000)
                if transcription_done_at is not None:
                    first_audio_since_transcription_ms = int((now - transcription_done_at) * 1000)
                    logger.info(
                        "metrics.first_audio_since_transcription_ms turn_id=%s latency_ms=%d",
                        turn_id,
                        first_audio_since_transcription_ms,
                    )
                logger.info("metrics.first_audio_ms turn_id=%s=%d", turn_id, first_audio_ms)
                tts_active.set()

            def _stream_cb(evt: Any) -> None:
                nonlocal ttft_ms, ttft_trigger, audio_seen
                if is_stale():
                    return
                try:
                    if isinstance(evt, dict) and "audio" in evt:
                        if cancel_tts_event.is_set() or is_stale():
                            return
                        try:
                            ks.cancel()
                        except Exception:
                            pass
                        _mark_first_audio(time.perf_counter())
                        b64 = evt["audio"]
                        loop.call_soon_threadsafe(
                            asyncio.create_task,
                            send_json_safe(
                                websocket,
                                {"type": "audio_chunk", "data": b64},
                                ws_send_lock,
                                logger,
                            ),
                        )
                        return

                    if isinstance(evt, str):
                        if not ttft_trigger:
                            ttft_trigger = True
                            ttft_ms = int((time.perf_counter() - t0) * 1000)
                            logger.info("metrics.ttft_ms turn_id=%s ttft=%d", turn_id, ttft_ms)
                        if not is_stale():
                            loop.call_soon_threadsafe(token_q.put_nowait, evt)
                        try:
                            ks.feed_text(evt)
                            ks.maybe_time_flush()
                        except Exception:
                            logger.exception("kokoro_streamer.feed_text failed")
                except Exception as e:
                    logger.warning("stream_cb.error turn_id=%s err=%s", turn_id, e)

            chunker = SentenceChunker(min_chunk_words=1, max_chunk_words=15)

            async def chunker_consumer():
                buf: list[str] = []
                while True:
                    item = await token_q.get()
                    if item is STREAM_END:
                        if is_stale():
                            return
                        tail = chunker.flush_unterminated().strip()
                        if tail:
                            await send_json_safe(
                                websocket,
                                {"type": "text_delta", "data": tail},
                                ws_send_lock,
                                logger,
                            )
                        return
                    buf.append(item)
                    delta = "".join(buf)
                    buf.clear()
                    for ch in chunker.feed(delta):
                        if not ch or not ch.strip():
                            continue
                        if is_stale():
                            return
                        ok = await send_json_safe(
                            websocket,
                            {"type": "text_delta", "data": ch.strip()},
                            ws_send_lock,
                            logger,
                        )
                        if not ok:
                            return

            chunk_task = asyncio.create_task(chunker_consumer())

            speak_text = ""
            completed_normally = False

            try:
                await send_json_safe(
                    websocket,
                    {"type": "canvas_update", "data": {"component": "Loading", "props": {}}},
                    ws_send_lock,
                    logger,
                )
                rag_result = await loop.run_in_executor(
                    RAG_EXECUTOR,
                    functools.partial(
                        rag_pipeline.handle,
                        user_text,
                        _stream_cb,
                        session_id=session_id,
                    ),
                )

                if is_stale():
                    return

                speak_text = (rag_result.get("answer") or "").strip()
                render_spec = (rag_result.get("canvas_spec") or "")
                component_json = {
                    "component": (render_spec or {}).get("component"),
                    "props": (render_spec or {}).get("props", {}),
                }
                if not await send_json_safe(
                    websocket,
                    {"type": "canvas_update", "data": component_json},
                    ws_send_lock,
                    logger,
                ):
                    stop_event.set()
                    return

                if speak_text and not is_stale():
                    await send_json_safe(
                        websocket,
                        {"type": "text_chunk", "data": speak_text},
                        ws_send_lock,
                        logger,
                    )

                completed_normally = True
            except Exception:
                logger.exception("turn_failed turn_id=%s", turn_id)
            finally:
                try:
                    await token_q.put(STREAM_END)  # type: ignore[arg-type]
                    await chunk_task
                except Exception:
                    pass
                try:
                    ks.flush()
                except Exception:
                    pass
                current_ks = None
                tts_active.clear()

                if completed_normally and not is_stale():
                    if speak_text:
                        await send_json_safe(
                            websocket,
                            {"type": "assistant_transcript", "data": speak_text},
                            ws_send_lock,
                            logger,
                        )
                    await send_json_safe(websocket, {"type": "turn_end"}, ws_send_lock, logger)

                total_ms = int((time.perf_counter() - t0) * 1000)
                logger.info("turn_done turn_id=%s total_ms=%d stale=%s", turn_id, total_ms, is_stale())

        while not stop_event.is_set():
            transcript_item = await transcripts_q.get()
            if transcript_item is None:
                break

            transcription_done_at = None
            transcription_start_at = None
            if isinstance(transcript_item, dict):
                transcript = (transcript_item.get("text") or "").strip()
                transcription_done_at = transcript_item.get("transcription_done_at")
                transcription_start_at = transcript_item.get("transcription_start_at")
            else:
                transcript = str(transcript_item).strip()

            if not transcript:
                continue

            try:
                wav_bytes = await asyncio.wait_for(utterance_audio_q.get(), timeout=0.8)
            except asyncio.TimeoutError:
                wav_bytes = b""

            await bump_generation("new_transcript")

            nonlocal current_turn_task
            current_turn_task = asyncio.create_task(
                handle_turn(transcript, wav_bytes, transcription_done_at, transcription_start_at)
            )

        logger.info("llm_worker.stop")

    async def event_sender():
        logger.info("event_sender.start")
        nonlocal last_transcription_start_ts
        while not stop_event.is_set():
            evt = await events_q.get()
            if evt is None:
                break
            etype = evt.get("type")

            if etype == "recording_start":
                await bump_generation("recording_start")
                last_transcription_start_ts = time.perf_counter()

                async with _pcm_lock:
                    _pcm_chunks.clear()

                await send_json_safe(websocket, {"type": "recording_start"}, ws_send_lock, logger)
                continue

            if etype == "realtime_transcript":
                transcript_text = (evt.get("data") or "").strip()
                if transcript_text:
                    await send_json_safe(
                        websocket,
                        {"type": "realtime_transcript", "data": transcript_text},
                        ws_send_lock,
                        logger,
                    )
                continue

            if etype == "recording_stop":
                last_transcription_start_ts = last_transcription_start_ts or time.perf_counter()
                ack = random.choice(ACK_MESSAGES)
                loop.create_task(stream_short_response(ack, label="ack"))
                try:
                    async with _pcm_lock:
                        pcm_bytes = b"".join(_pcm_chunks)
                        _pcm_chunks.clear()
                    wav_bytes = (
                        pcm16le_to_wav_bytes(pcm_bytes, sample_rate=_current_sample_rate, channels=1)
                        if pcm_bytes
                        else b""
                    )
                    await utterance_audio_q.put(wav_bytes)
                except Exception:
                    logger.exception("utterance_audio.finalize_failed")
                    with contextlib.suppress(Exception):
                        await utterance_audio_q.put(b"")

                await send_json_safe(websocket, {"type": "recording_stop"}, ws_send_lock, logger)
                continue

            if not await send_json_safe(websocket, evt, ws_send_lock, logger):
                stop_event.set()
                break

        logger.info("event_sender.stop")

    def recorder_worker(loop_):
        nonlocal recorder
        try:
            enable_rt = True

            def _push_event(evt: dict[str, Any]) -> None:
                asyncio.run_coroutine_threadsafe(
                    q_put_or_drop(events_q, evt, "events", logger),
                    loop_,
                )

            def _push_transcript(text: str) -> None:
                transcript_text = (text or "").strip()
                if not transcript_text:
                    return
                done_ts = time.perf_counter()
                asyncio.run_coroutine_threadsafe(
                    q_put_or_drop(
                        transcripts_q,
                        {
                            "text": transcript_text,
                            "transcription_done_at": done_ts,
                            "transcription_start_at": last_transcription_start_ts,
                        },
                        "transcripts",
                        logger,
                    ),
                    loop_,
                )
                asyncio.run_coroutine_threadsafe(
                    q_put_or_drop(
                        events_q,
                        {"type": "fullSentence", "data": transcript_text},
                        "events",
                        logger,
                    ),
                    loop_,
                )
                event_logger.log_transcription(
                    session_id,
                    transcript_text,
                    {
                        "input_type": "voice",
                        "stt_backend": stt_backend,
                    },
                )

            vocab_prompt = None
            if state.store_json and "products" in state.store_json:
                p_names = []
                for p in state.store_json["products"]:
                    if isinstance(p, dict):
                        n = p.get("name")
                        if n:
                            p_names.append(str(n))
                if p_names:
                    vocab_prompt = "Vocabulary: " + ", ".join(p_names) + "."
                    logger.info("Initialized STT with vocabulary prompt for %d products", len(p_names))

            rec = AudioToTextRecorder(
                model="Systran/faster-whisper-large-v3",
                device="cuda",
                realtime_model_type="Systran/faster-whisper-large-v3",
                language="en",
                enable_realtime_transcription=enable_rt,
                use_main_model_for_realtime=True,
                realtime_processing_pause=0.4,
                init_realtime_after_seconds=0.3,
                silero_sensitivity=SILERO_SENSITIVITY,
                webrtc_sensitivity=WEBRTC_SENSITIVITY,
                post_speech_silence_duration=0.8,
                min_length_of_recording=1.2,
                min_gap_between_recordings=MIN_GAP_BETWEEN_RECORDINGS,
                silero_deactivity_detection=True,
                early_transcription_on_silence=0.25,
                use_microphone=False,
                spinner=False,
                initial_prompt=vocab_prompt,
                on_realtime_transcription_update=(
                    (lambda text: _push_event({"type": "realtime_transcript_partial", "data": text}))
                    if enable_rt else None
                ),
                on_realtime_transcription_stabilized=(
                    (lambda text: _push_event({"type": "realtime_transcript", "data": text}))
                    if enable_rt else None
                ),
                on_recording_start=lambda: _push_event({"type": "recording_start"}),
                on_recording_stop=lambda: _push_event({"type": "recording_stop"}),
                on_vad_start=lambda: _push_event({"type": "vad_start"}),
                on_vad_stop=lambda: _push_event({"type": "vad_stop"}),
            )
            recorder = rec
            recorder_ready.set()

            while not recorder_stop.is_set():
                try:
                    rec.text(_push_transcript)
                except Exception as e:
                    logger.error(f"Recorder error: {e}")
                    time.sleep(0.1)
        finally:
            recorder_ready.set()
            if recorder:
                recorder.shutdown()
                recorder = None

    try:
        recorder_thread = threading.Thread(target=recorder_worker, args=(loop,), daemon=True)
        recorder_thread.start()
        if not recorder_ready.wait(timeout=20.0):
            logger.error("Recorder failed to start within timeout")
            stop_event.set()
            await send_json_safe(
                websocket,
                {"type": "error", "data": "recorder_start_failed"},
                ws_send_lock,
                logger,
            )
            return

        llm_task = asyncio.create_task(llm_worker_main())
        event_task = asyncio.create_task(event_sender())

        await send_json_safe(websocket, {"type": "stt_selected", "value": stt_backend}, ws_send_lock, logger)
        loop.create_task(stream_short_response("Hi I am Sam, your beauty voice assistant A.I., ready to help you", label="welcome"))

        while not stop_event.is_set():
            try:
                message = await websocket.receive()
            except WebSocketDisconnect:
                break
            except Exception as e:
                logger.error(f"receive_error: {e}")
                break

            if message["type"] == "websocket.disconnect":
                break

            if message["type"] == "websocket.receive":
                if "text" in message and message["text"]:
                    try:
                        payload = json.loads(message["text"])
                    except json.JSONDecodeError:
                        continue

                    pkt_type = payload.get("type")

                    if pkt_type == "text_query":
                        text = (payload.get("text") or "").strip()
                        if text:
                            event_logger.log_transcription(
                                session_id,
                                text,
                                {"input_type": "websocket_text"},
                            )
                            await bump_generation("text_query")
                            with contextlib.suppress(asyncio.QueueFull):
                                transcripts_q.put_nowait(
                                    {
                                        "text": text,
                                        "transcription_done_at": None,
                                        "transcription_start_at": None,
                                    }
                                )
                            with contextlib.suppress(Exception):
                                await utterance_audio_q.put(b"")
                        continue

                    if pkt_type == "context":
                        text = (payload.get("text") or "").strip()
                        if text:
                            try:
                                from rag_pipeline.semantic import classify_category_nlp

                                last_cat = rag_pipeline.memory.get_last_user_category()
                                category, conf, metrics = classify_category_nlp(
                                    text,
                                    rag_pipeline.memory,
                                    last_cat,
                                )
                                cat_key = rag_pipeline._category_for_memory(category)
                                rag_pipeline.memory.append_user(cat_key, text, None)
                            except Exception:
                                logger.exception("context_only append failed")
                        continue

                    if pkt_type == "cancel_tts":
                        await bump_generation("client_cancel")
                        continue

                    continue

                if "bytes" not in message or message["bytes"] is None:
                    continue
                raw = message["bytes"]
                if len(raw) < 4:
                    continue

                md_len = int.from_bytes(raw[:4], "little", signed=False)
                if md_len > len(raw) - 4:
                    continue

                meta_json = raw[4 : 4 + md_len].decode("utf-8", errors="ignore") if md_len else ""
                chunk = raw[4 + md_len :]

                try:
                    metadata = json.loads(meta_json) if meta_json else {}
                except json.JSONDecodeError:
                    metadata = {}

                sample_rate = int(metadata.get("sampleRate", 16000))
                if sample_rate != 16000:
                    try:
                        chunk = await loop.run_in_executor(
                            AUDIO_EXECUTOR,
                            functools.partial(decode_and_resample, chunk, sample_rate),
                        )
                    except Exception:
                        logger.exception("audio_resample_failed")
                        chunk = b""
                _current_sample_rate = 16000

                if recorder and chunk:
                    with contextlib.suppress(Exception):
                        recorder.feed_audio(chunk, original_sample_rate=16000)

                if chunk:
                    try:
                        async with _pcm_lock:
                            _pcm_chunks.append(chunk)
                    except Exception as e:
                        logger.warning(f"pcm_buffer.append_failed: {e}")

    finally:
        event_logger.log_event(
            session_id,
            "api_request",
            "voice_ws_disconnect",
            payload={"stt_backend": stt_backend},
        )
        stop_event.set()
        cancel_tts_event.set()
        for q in (transcripts_q, events_q):
            with contextlib.suppress(Exception):
                q.put_nowait(None)

        recorder_stop.set()
        if recorder:
            with contextlib.suppress(Exception):
                recorder.shutdown()
        if "recorder_thread" in locals() and recorder_thread.is_alive():
            recorder_thread.join(timeout=2.0)

        for t in [locals().get("llm_task"), locals().get("event_task")]:
            if t:
                t.cancel()
        with contextlib.suppress(Exception):
            await asyncio.gather(
                *[t for t in [locals().get("llm_task"), locals().get("event_task")] if t],
                return_exceptions=True,
            )

        if websocket.client_state == WebSocketState.CONNECTED:
            with contextlib.suppress(Exception):
                await websocket.close(code=1000)
        logger.info("voice_ws.cleaned_up")
