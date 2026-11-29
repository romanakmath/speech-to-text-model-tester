#!/usr/bin/env python3
"""Resident Musci-ASR transcription server (local, 127.0.0.1 only).

Model stays loaded. Its weights live in a private Metal heap, which macOS
swaps out of IOAccelerator memory across sleep (mlock on the CPU pointer
does not cover that heap — 2.4 GB swapped, 41 s first dictation on
2026-11-29). A GPU read of every weight page, at wake and while awake,
is what keeps the next dictation at ~1 s. Managed by LaunchAgent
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
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

HOST, PORT = "127.0.0.1", 31046
MODEL_ID = "Musci-research/Musci-ASR-qwen-1019-hf"
MIN_RETRY_DUR_S = 1.0   # only retry when the user actually dictated
MIN_RETRY_RMS = 1e-4    # and the audio actually contains sound (not silence)
PAGE = 16384            # Apple Silicon page size
WAKE_POLL_S = 2
TOUCH_S = 30            # GPU read cadence while awake; sleep freezes the process
DECODE_S = 300          # recapture decoder kernels well before they go cold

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


def kern_waketime() -> int:
    """Seconds of the last full wake. Polled, because this process has no
    AppKit run loop — NSWorkspaceDidWakeNotification was armed and never
    delivered (lid opened 17:04, no wake log, dictation at 17:24 paid 41 s)."""

    class timeval(ctypes.Structure):
        _fields_ = [("tv_sec", ctypes.c_long), ("tv_usec", ctypes.c_int32)]

    tv = timeval()
    size = ctypes.c_size_t(ctypes.sizeof(tv))
    libc = ctypes.CDLL("/usr/lib/libSystem.B.dylib", use_errno=True)
    if libc.sysctlbyname(b"kern.waketime", ctypes.byref(tv), ctypes.byref(size), None, 0) != 0:
        raise OSError(ctypes.get_errno(), "sysctl kern.waketime")
    return int(tv.tv_sec)


_NOISE = np.random.default_rng(0).normal(0, 0.01, 32000).astype(np.float32)


def touch_weight_pages() -> int:
    """GPU-read one element per page of every weight.

    The weights sit in a private Metal heap (IOAccelerator), not in a
    malloc region. mlock on storage().data_ptr() locked 4.09 GB and the
    heap still swapped 2.4 GB (vmmap, 2026-11-29). Only a GPU read of the
    tensors marks those pages active. Returns bytes sampled."""
    with torch.no_grad():
        pieces = []
        sampled = 0
        for t in list(_model.parameters()) + list(_model.buffers()):
            if t.numel() == 0 or t.device.type != "mps" or not t.is_floating_point():
                continue
            stride = max(PAGE // t.element_size(), 1)
            pieces.append(t.detach().view(-1)[::stride].to(torch.float16))
            sampled += t.untyped_storage().nbytes()
        if pieces:
            torch.cat(pieces).sum()
            torch.mps.synchronize()
        return sampled


def _decode_exercise_locked() -> None:
    inputs = _proc.apply_transcription_request(
        audio=[_NOISE], sampling_rate=16000
    ).to("mps", torch.float16)
    with torch.no_grad():
        _model.generate(
            **inputs, max_new_tokens=16, min_new_tokens=8, do_sample=False
        )


def maintain_residency(reason: str, decode: bool) -> bool:
    """Caller must NOT hold _lock. False if skipped or failed, so the
    caller retries instead of treating the pages as warm."""
    if not _lock.acquire(blocking=False):
        log(f"residency {reason} skipped — dictation in flight")
        return False
    try:
        t0 = time.time()
        nbytes = touch_weight_pages()
        if decode:
            _decode_exercise_locked()
        log(f"residency {reason}: touched {nbytes/1e9:.2f} GB"
            f"{' + decode' if decode else ''} in {time.time()-t0:.2f}s")
        return True
    except Exception as e:  # noqa: BLE001
        log(f"residency {reason} failed: {type(e).__name__}: {e}")
        return False
    finally:
        _lock.release()


def residency_loop():
    """While awake, re-read the weight pages often enough that the VM does
    not swap the Metal heap. Across sleep the process is frozen, so the
    first poll after wake (kern.waketime changed) pays the swap-in then,
    not on the user's first sentence."""
    last_wake = kern_waketime()
    last_touch = time.monotonic()
    last_decode = time.monotonic()
    log(f"residency loop armed (wake={last_wake}, touch every {TOUCH_S}s)")
    while True:
        time.sleep(WAKE_POLL_S)
        try:
            wake = kern_waketime()
            woke = wake != last_wake
            now = time.monotonic()
            need_touch = woke or now - last_touch >= TOUCH_S
            need_decode = woke or now - last_decode >= DECODE_S
            if not need_touch and not need_decode:
                continue
            if maintain_residency("wake" if woke else "heartbeat", decode=need_decode):
                last_wake = wake
                last_touch = time.monotonic()
                if need_decode:
                    last_decode = time.monotonic()
        except Exception as e:  # noqa: BLE001
            log(f"residency loop: {type(e).__name__}: {e}")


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
    # Fault the Metal heap back in and compile the decoder before serving.
    # A silence generate does neither (exits at token 1, and never reads
    # most of the private heap).
    maintain_residency("startup", decode=True)
    threading.Thread(target=residency_loop, daemon=True).start()
    ThreadingHTTPServer((HOST, PORT), Handler).serve_forever()
