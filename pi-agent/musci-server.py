#!/usr/bin/env python3
"""Resident Musci-ASR transcription server (local, 127.0.0.1 only).

Model stays loaded and its weight pages are mlock'd, so a dictation after
hours of idle is the same ~1 s as the one before it. A silence heartbeat is
not enough: it never runs the decoder, and macOS then pages those weights
out (30 s first dictation, 2026-11-28 23:16). Managed by LaunchAgent
com.roman.musci-server (KeepAlive).

  GET  /health      -> {"ok": true, "model": ...}
  POST /transcribe  (raw 16 kHz mono wav bytes) -> {"text": "..."}

CORS is open (bound to 127.0.0.1 only) so the pi-web page can reach it
directly; remote clients (iPhone) fall back to Deepgram instead.

Run with: ~/.pi/agent/venvs/asr/bin/python ~/.pi/agent/bin/musci-server.py
"""
import ctypes
import io
import json
import resource
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

HOST, PORT = "127.0.0.1", 31046
MODEL_ID = "Musci-research/Musci-ASR-qwen-1019-hf"
MIN_RETRY_DUR_S = 1.0   # only retry when the user actually dictated
MIN_RETRY_RMS = 1e-4    # and the audio actually contains sound (not silence)
PAGE = 16384            # Apple Silicon page size (pagesize)
TOUCH_S = 20            # fallback residency cadence, only if mlock fails

import numpy as np  # noqa: E402
import torch  # noqa: E402
import soundfile as sf  # noqa: E402
from transformers import AutoProcessor, Qwen3ASRForConditionalGeneration  # noqa: E402


def log(msg):
    """Timestamped logging — plain prints made wake/slow-request correlation
    impossible (e.g. tracing the 20-40 s cold-weight inferences after standby)."""
    print(f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {msg}", flush=True)


log("loading model…")
t0 = time.time()
_proc = AutoProcessor.from_pretrained(MODEL_ID)
_model = Qwen3ASRForConditionalGeneration.from_pretrained(
    MODEL_ID, dtype=torch.float16, attn_implementation="sdpa"
).to("mps").eval()
log(f"model ready in {time.time()-t0:.1f}s")

_lock = threading.Lock()


def _decode_wav(b: bytes):
    # soundfile fast path: dictation wavs are 16 kHz mono already (rec -r 16000,
    # browser worklet resamples). Falls back to librosa for anything else.
    try:
        wav, sr = sf.read(io.BytesIO(b), dtype="float32")
        if wav.ndim > 1:
            wav = wav.mean(axis=1)
        if sr != 16000:
            import librosa
            wav = librosa.resample(wav, orig_sr=sr, target_sr=16000)
        return wav, 16000
    except Exception:  # noqa: BLE001 — exotic container, let librosa try
        import librosa
        wav, sr = librosa.load(io.BytesIO(b), sr=16000, mono=True)
        return wav, sr


def transcribe_array(wav: "np.ndarray", sr: int) -> str:
    inputs = _proc.apply_transcription_request(
        audio=[wav], sampling_rate=sr
    ).to("mps", torch.float16)
    with torch.no_grad():
        out = _model.generate(**inputs, max_new_tokens=512, do_sample=False)
    gen = out[:, inputs["input_ids"].shape[1]:]
    parsed = _proc.decode(gen, return_format="parsed")[0]
    return parsed["transcription"] if isinstance(parsed, dict) else str(parsed)


def transcribe_wav(b: bytes) -> str:
    """Transcribe wav bytes, with an empty-result retry.

    The model (any device/dtype — verified CPU-f32 too) occasionally emits an
    EMPTY transcript for perfectly good speech: ~3 of ~100 dictations, healthy
    levels, mic present, deterministic on re-post. Tiny ε-perturbation of the
    samples (dither σ=1e-4, proven on all archived failures) flips it back to
    a full correct transcript — model edge case, not bad audio. Retry only
    when the clip is long enough that the user was really dictating."""
    wav, sr = _decode_wav(b)
    text = transcribe_array(wav, sr)
    has_sound = float(np.sqrt((wav.astype(np.float64) ** 2).mean())) > MIN_RETRY_RMS
    if text.strip() or len(wav) / sr < MIN_RETRY_DUR_S or not has_sound:
        return text

    variants = [
        ("dither1e-4", wav + np.random.default_rng(42).normal(
            0, 1e-4, len(wav)).astype(np.float32)),
        ("dither1e-4+lead100ms", np.concatenate([
            np.zeros(int(0.1 * sr), np.float32),
            wav + np.random.default_rng(7).normal(
                0, 1e-4, len(wav)).astype(np.float32)])),
    ]
    for tag, v in variants:
        text = transcribe_array(v, sr)
        log(f"empty-asr retry ({tag}, {len(wav)/sr:.1f}s clip): "
            f"{'recovered' if text.strip() else 'still empty'}")
        if text.strip():
            return text
    return text


def align_page(ptr: int, nbytes: int, page: int = PAGE) -> tuple[int, int]:
    """mlock requires a page-aligned address and length."""
    start = ptr - (ptr % page)
    end = (ptr + nbytes + page - 1) & ~(page - 1)
    return start, end - start


def pin_weights() -> tuple[int, int]:
    """Wire every weight page so macOS cannot reclaim it.

    A silence heartbeat does not do this. The feature extractor pads every
    clip to 30 s, but the encoder then packs only the valid frames and the
    decoder runs one step on silence vs many on speech — so a 0.98 s silence
    keep-warm left the decoder pages cold, and the next dictation paid 30 s
    of page faults (2026-11-28 23:16, 75 s after a fast heartbeat). mlock is
    the residency mechanism; touching pages is only the fallback.
    Returns (bytes_locked, bytes_failed)."""
    try:
        resource.setrlimit(
            resource.RLIMIT_MEMLOCK,
            (resource.RLIM_INFINITY, resource.RLIM_INFINITY),
        )
    except (ValueError, OSError) as e:
        log(f"could not raise RLIMIT_MEMLOCK: {e}")
    libc = ctypes.CDLL("/usr/lib/libSystem.B.dylib", use_errno=True)
    seen: set[tuple[int, int]] = set()
    locked = failed = 0
    tensors = list(_model.parameters()) + list(_model.buffers())
    for t in tensors:
        if t.numel() == 0 or t.device.type != "mps":
            continue
        st = t.untyped_storage()
        ptr, n = st.data_ptr(), st.nbytes()
        if not ptr or (ptr, n) in seen:
            continue
        seen.add((ptr, n))
        start, size = align_page(ptr, n)
        rc = libc.mlock(ctypes.c_void_p(start), ctypes.c_size_t(size))
        if rc == 0:
            locked += size
        else:
            failed += size
            log(f"mlock failed errno={ctypes.get_errno()} after {locked/1e9:.2f} GB")
            break
    return locked, failed


_NOISE = np.random.default_rng(0).normal(0, 0.01, 32000).astype(np.float32)


def exercise_decode(reason: str) -> None:
    """One real generation with forced decode steps.

    Startup and wake only. Compiles the decoder kernels (silence exits at
    the first token, so it never did) and, after a GPU reset on standby,
    pays the revalidation cost before the user dictates."""
    t0 = time.time()
    with _lock:
        inputs = _proc.apply_transcription_request(
            audio=[_NOISE], sampling_rate=16000
        ).to("mps", torch.float16)
        with torch.no_grad():
            _model.generate(
                **inputs, max_new_tokens=16, min_new_tokens=8, do_sample=False
            )
    log(f"decode-exercise ({reason}) in {time.time()-t0:.2f}s")


def touch_weight_pages() -> None:
    """Read one element per page of every weight. Fallback when mlock fails."""
    stride = PAGE // 2  # fp16
    with torch.no_grad():
        pieces = []
        for t in list(_model.parameters()) + list(_model.buffers()):
            if t.numel() == 0 or t.device.type != "mps" or not t.is_floating_point():
                continue
            pieces.append(t.detach().view(-1)[::stride].float())
        if pieces:
            torch.cat(pieces).sum()
            torch.mps.synchronize()


def page_touch_loop():
    while True:
        time.sleep(TOUCH_S)
        if not _lock.acquire(blocking=False):
            continue  # a dictation is in flight; it touches the pages itself
        try:
            t0 = time.time()
            touch_weight_pages()
            log(f"page-touch in {time.time()-t0:.2f}s")
        except Exception as e:  # noqa: BLE001
            log(f"page-touch failed: {type(e).__name__}: {e}")
        finally:
            _lock.release()


_obs_holder = []  # keeps the wake observer alive (see wake_watcher)


def wake_watcher():
    """After standby the GPU context is reset even if weights stayed wired.
    Run a real decode at wake so that cost is paid before the user dictates."""
    try:
        from Foundation import NSObject
        from AppKit import NSWorkspace, NSWorkspaceDidWakeNotification

        class WakeObserver(NSObject):
            def didWake_(self, _note):
                def _go():
                    try:
                        exercise_decode("wake")
                    except Exception as e:  # noqa: BLE001
                        log(f"wake warmup failed: {type(e).__name__}: {e}")
                threading.Thread(target=_go, daemon=True).start()

        obs = WakeObserver.new()
        _obs_holder.append(obs)  # belt & braces: never let the observer be collected
        center = NSWorkspace.sharedWorkspace().notificationCenter()
        center.addObserver_selector_name_object_(
            obs, "didWake:", NSWorkspaceDidWakeNotification, None)
        log("wake watcher armed")
    except Exception as e:  # noqa: BLE001
        log(f"wake watcher unavailable: {type(e).__name__}: {e}")


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *a):  # silence request spam
        pass

    def _send(self, code: int, obj: dict):
        body = json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "*")
        self.end_headers()
        self.wfile.write(body)

    def do_OPTIONS(self):
        self.send_response(204)
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "*")
        self.send_header("Content-Length", "0")
        self.end_headers()

    def do_GET(self):
        if self.path == "/health":
            self._send(200, {"ok": True, "model": MODEL_ID})
        else:
            self._send(404, {"error": "not found"})

    def do_POST(self):
        if self.path.split("?")[0] != "/transcribe":
            self._send(404, {"error": "not found"})
            return
        n = int(self.headers.get("Content-Length", "0"))
        body = self.rfile.read(n)
        try:
            t0 = time.time()
            with _lock:
                text = transcribe_wav(body)
            log(f"transcribed {len(body)} bytes in {time.time()-t0:.2f}s -> {len(text)} chars")
            self._send(200, {"text": text})
        except Exception as e:  # noqa: BLE001
            log(f"transcribe failed: {type(e).__name__}: {e}")
            self._send(500, {"error": f"{type(e).__name__}: {e}"})


if __name__ == "__main__":
    locked, failed = pin_weights()
    if failed:
        log(f"pinned {locked/1e9:.2f} GB, {failed/1e9:.2f} GB failed — page-touch fallback")
        threading.Thread(target=page_touch_loop, daemon=True).start()
    else:
        log(f"pinned {locked/1e9:.2f} GB of weights (mlock)")

    # Compile the decoder path now. Silence never does — it exits at token 1,
    # which is why the first real dictation after a silence-only warmup took 30 s.
    exercise_decode("startup")

    threading.Thread(target=wake_watcher, daemon=True).start()
    ThreadingHTTPServer((HOST, PORT), Handler).serve_forever()
