#!/usr/bin/env python3
"""On-demand local ASR transcription server (Cohere Transcribe 2.0, 127.0.0.1 only).

Engine: CohereLabs/cohere-transcribe-2.0 on PyTorch MPS (Apple GPU) since
2026-12-27 — the best measured local engine (speech-to-text-model-tester:
en 1.36 %, de 3.38 %, fr 3.90 % WER). It auto-detects among 14 languages and
has NO Russian (processor_config.json `prompt_slots.language`). Needs
transformers >= 5.27 (`cohere_asr_v2`) in the asr venv. Named `dictate-server`
since 2026-12-27 (was `musci-server`, after the Musci-ASR engine it used to
serve); LaunchAgent `com.roman.dictate-server`, port 31046. Clients: the
dictate-menubar ⌘⇧D app, the pi `dictate-webview` extension, the pi-web browser
overlay (pi-web-improvement).

The weights are ~4 GB (bf16, 2.15B params) and torch keeps another ~0.5 GB of
allocator pages after the weights are freed — measured, not theoretical.
Dropping Python references does not return that memory. So the model lives
in a child process: the parent is a proxy of a few tens of MB, and exiting
the child is what actually gives the memory back.

  GET  /health      -> {"ok": true, "loaded": false, "model": ...}
  POST /transcribe  (raw 16 kHz mono wav bytes) -> {"text": "..."}

First request of a burst pays a checkpoint load (~12 s). Hot, a short
sentence takes ~0.15–0.6 s. Then the child exits after IDLE_RELEASE_S.

CORS is open (bound to 127.0.0.1 only) and includes
`Access-Control-Allow-Private-Network: true` so the pi-web page can reach it
directly both from localhost and over HTTPS/HTTP2 (e.g. Tailscale Serve in
VS Code Integrated Browser, where Chromium sends a Private Network Access
preflight); remote clients (iPhone) fall back to Deepgram instead.

Run with: ~/.pi/agent/venvs/asr/bin/python ~/.pi/agent/bin/dictate-server.py
"""
import json
import os
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

HOST, PORT = "127.0.0.1", 31046
WORKER_PORT = 31047
MODEL_ID = "CohereLabs/cohere-transcribe-2.0"
IDLE_RELEASE_S = 90
RELEASE_POLL_S = 5
MIN_RETRY_DUR_S = 1.0
MIN_RETRY_RMS = 1e-4
STANDBY_FILE = os.path.expanduser("~/.pi/agent/dictate-standby")


def standby_enabled() -> bool:
    """Persisted so the mode survives server/launchd restarts."""
    try:
        with open(STANDBY_FILE) as f:
            return f.read().strip() == "on"
    except OSError:
        return False


def set_standby(on: bool) -> None:
    tmp = STANDBY_FILE + ".tmp"
    with open(tmp, "w") as f:
        f.write("on" if on else "off")
    os.replace(tmp, STANDBY_FILE)


def log(msg):
    print(f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {msg}", flush=True)


# ---------------------------------------------------------------- worker
def serve_worker() -> None:
    """Load the model and serve until the parent kills us."""
    import io

    import numpy as np
    import soundfile as sf
    import torch
    from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor

    def die_with_parent() -> None:
        parent = os.getppid()
        while True:
            time.sleep(2)
            if os.getppid() != parent:
                os._exit(0)

    threading.Thread(target=die_with_parent, daemon=True).start()

    # --- residency heartbeat -------------------------------------------------
    # The weights sit in a private Metal heap (IOAccelerator). macOS evicts
    # those GPU pages within minutes even while the process is "resident":
    # measured 2026-12-04, after ~6 min idle vmmap showed 1.8 GB swapped and
    # the next dictation took 27 s, then 0.32 s once paged back in. Only a
    # GPU read marks the pages active (mlock pins the CPU mapping only —
    # tried, 2.4 GB still swapped). One element per 16 KB page.
    #
    # The interval is set by GPU power-state decay, not by paging: measured
    # 2026-12-04, the first MPS dispatch after a >=2 s pause costs ~50–75 ms
    # extra even for a 2.5 ms matmul, and a dictation ~20 s after the last GPU
    # work costs 0.8–1.1 s vs 0.32 s hot. 30 s and 10 s both left cold windows.
    PAGE, TOUCH_S = 16384, 5
    infer_lock = threading.Lock()
    ready = threading.Event()
    t_touch = [time.time()]
    ticks = [0]

    def touch_weight_pages() -> float:
        t0 = time.perf_counter()
        with torch.no_grad():
            pieces = []
            for t in list(model.parameters()) + list(model.buffers()):
                if t.numel() == 0 or t.device.type != "mps" or not t.is_floating_point():
                    continue
                stride = max(PAGE // t.element_size(), 1)
                pieces.append(t.detach().view(-1)[::stride].to(torch.float16))
            if pieces:
                torch.cat(pieces).sum()
                torch.mps.synchronize()
        return time.perf_counter() - t0

    def residency_loop() -> None:
        ready.wait()
        while True:
            time.sleep(1)
            if time.time() - t_touch[0] < TOUCH_S or infer_lock.locked():
                continue  # a dictation is in flight — never delay it
            t_touch[0] = time.time()
            try:
                dt = touch_weight_pages()
                ticks[0] += 1
                if dt > 0.5 or ticks[0] % 60 == 1:  # ~hourly, or when slow
                    log(f"residency: touched in {dt*1000:.0f}ms")
            except Exception as e:  # noqa: BLE001
                log(f"residency touch failed: {type(e).__name__}: {e}")

    threading.Thread(target=residency_loop, daemon=True).start()

    log("loading model…")
    t0 = time.time()
    # bf16 is the checkpoint's dtype (config `dtype`) and what the benchmark
    # ran (device_map="auto" keeps it) — no reason to deviate from the
    # measured configuration. Explicit .to("mps") instead of device_map so
    # the venv does not need accelerate.
    proc = AutoProcessor.from_pretrained(MODEL_ID)
    model = AutoModelForSpeechSeq2Seq.from_pretrained(
        MODEL_ID, dtype=torch.bfloat16, attn_implementation="sdpa"
    ).to("mps").eval()
    log(f"model ready in {time.time()-t0:.1f}s")

    def decode_wav(b: bytes):
        try:
            wav, sr = sf.read(io.BytesIO(b), dtype="float32")
            if wav.ndim > 1:
                wav = wav.mean(axis=1)
            if sr != 16000:
                import librosa
                wav = librosa.resample(wav, orig_sr=sr, target_sr=16000)
            return wav, 16000
        except Exception:  # noqa: BLE001
            import librosa
            return librosa.load(io.BytesIO(b), sr=16000, mono=True)

    def transcribe_array(wav) -> str:
        # language=None -> auto-detect. transcript_mode "clean" drops fillers
        # (uh/um) — dictated text reads better without them ("verbatim" keeps
        # them). Audio longer than max_audio_clip_s (35 s) becomes one batch row
        # per chunk, so generation_config max_length=512 applies per chunk (~35 s
        # of speech is ~130 tokens); decode() stitches the chunk texts back into
        # one. Greedy decoding (model card default).
        inputs = proc.apply_transcription_request(
            wav, language=None, transcript_mode="clean"
        ).to("mps", torch.bfloat16)
        with torch.no_grad():
            out = model.generate(**inputs)
        return proc.decode(out, skip_special_tokens=True,
                           audio_chunk_index=inputs["audio_chunk_index"])[0]

    def transcribe_wav(b: bytes) -> str:
        wav, sr = decode_wav(b)
        text = transcribe_array(wav)
        rms = float(np.sqrt((wav.astype(np.float64) ** 2).mean()))
        if text.strip() or len(wav) / sr < MIN_RETRY_DUR_S or rms <= MIN_RETRY_RMS:
            return text
        # Qwen3-ASR/Musci edge case: healthy speech, deterministic empty
        # transcript; ε-dither recovered it (verified on archived failures).
        # Kept as a cheap guard — only runs on empty text with healthy RMS.
        variants = [
            wav + np.random.default_rng(42).normal(0, 1e-4, len(wav)).astype(np.float32),
            np.concatenate([
                np.zeros(int(0.1 * sr), np.float32),
                wav + np.random.default_rng(7).normal(0, 1e-4, len(wav)).astype(np.float32),
            ]),
        ]
        for i, v in enumerate(variants):
            text = transcribe_array(v)
            log(f"empty-asr retry {i}: {'recovered' if text.strip() else 'still empty'}")
            if text.strip():
                return text
        return text

    class Worker(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def _send(self, code, obj):
            body = json.dumps(obj).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            self._send(200, {"ok": True})

        def do_POST(self):
            n = int(self.headers.get("Content-Length", "0"))
            body = self.rfile.read(n)
            try:
                t0 = time.time()
                with infer_lock:
                    text = transcribe_wav(body)
                log(f"transcribed {len(body)} bytes in {time.time()-t0:.2f}s -> {len(text)} chars")
                self._send(200, {"text": text})
            except Exception as e:  # noqa: BLE001
                log(f"transcribe failed: {type(e).__name__}: {e}")
                self._send(500, {"error": f"{type(e).__name__}: {e}"})

    log(f"worker listening on {WORKER_PORT}")
    t_touch[0] = time.time()
    log(f"residency: initial touch in {touch_weight_pages()*1000:.0f}ms")
    ready.set()
    ThreadingHTTPServer.allow_reuse_address = True
    ThreadingHTTPServer((HOST, WORKER_PORT), Worker).serve_forever()


# ---------------------------------------------------------------- parent
_worker: subprocess.Popen | None = None
_lock = threading.Lock()
_last_use = 0.0


def _worker_alive() -> bool:
    return _worker is not None and _worker.poll() is None


def _worker_up() -> bool:
    try:
        with urllib.request.urlopen(
            f"http://{HOST}:{WORKER_PORT}/health", timeout=0.3
        ) as r:
            return r.status == 200
    except Exception:  # noqa: BLE001
        return False


def ensure_worker() -> None:
    """Start the model process if it is not already serving. Caller holds _lock."""
    global _worker, _last_use
    _last_use = time.monotonic()
    if _worker_alive() and _worker_up():
        return
    if _worker_alive():
        _worker.terminate()
    log("starting model process")
    _worker = subprocess.Popen(
        [sys.executable, os.path.abspath(__file__), "--worker"]
    )
    deadline = time.time() + 120
    while time.time() < deadline:
        if _worker.poll() is not None:
            raise RuntimeError(f"model process exited {_worker.returncode}")
        if _worker_up():
            log("model process ready")
            return
        time.sleep(0.2)
    raise TimeoutError("model process did not become ready")


def release_worker() -> None:
    global _worker
    if not _worker_alive():
        _worker = None
        return
    _worker.terminate()
    try:
        _worker.wait(timeout=5)
    except subprocess.TimeoutExpired:
        _worker.kill()
    _worker = None
    log("model released")


def idle_releaser() -> None:
    while True:
        time.sleep(RELEASE_POLL_S)
        if standby_enabled():
            continue  # standby ON: weights stay resident by design
        if not _worker_alive() or time.monotonic() - _last_use < IDLE_RELEASE_S:
            continue
        if not _lock.acquire(blocking=False):
            continue
        try:
            if _worker_alive() and time.monotonic() - _last_use >= IDLE_RELEASE_S:
                release_worker()
        finally:
            _lock.release()


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def _send(self, code, obj, extra=None):
        body = json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "*")
        self.send_header("Access-Control-Allow-Private-Network", "true")
        if extra:
            for k, v in extra.items():
                self.send_header(k, v)
        self.end_headers()
        self.wfile.write(body)

    def do_OPTIONS(self):
        self.send_response(204)
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "*")
        self.send_header("Access-Control-Allow-Private-Network", "true")
        self.send_header("Content-Length", "0")
        self.end_headers()

    def do_GET(self):
        path = self.path.split("?")[0]
        if path == "/health":
            self._send(200, {
                "ok": True,
                "loaded": _worker_alive(),
                "standby": standby_enabled(),
                "model": MODEL_ID,
            })
        elif path == "/standby":
            self._send(200, {"standby": standby_enabled()})
        else:
            self._send(404, {"error": "not found"})

    def do_POST(self):
        path = self.path.split("?")[0]
        if path == "/standby":
            n = int(self.headers.get("Content-Length", "0"))
            on = bool(json.loads(self.rfile.read(n).decode() or "{}").get("standby"))
            # Serialize flag write + load under the same lock the releaser
            # uses: two racing POSTs (rapid double-press) previously
            # interleaved and left the flag contradicting the last log line
            # (2026-12-04: log said ON, flag was off, releaser killed the
            # worker 90 s later).
            with _lock:
                set_standby(on)
                if on:
                    ensure_worker()  # load NOW so the next dictation is instant
            log("standby ON" if on else "standby OFF (worker releases after idle)")
            self._send(200, {"ok": True, "standby": on})
            return
        if path != "/transcribe":
            self._send(404, {"error": "not found"})
            return
        n = int(self.headers.get("Content-Length", "0"))
        body = self.rfile.read(n)
        try:
            t0 = time.time()
            with _lock:
                ensure_worker()
                req = urllib.request.Request(
                    f"http://{HOST}:{WORKER_PORT}/transcribe",
                    data=body,
                    headers={"Content-Type": "audio/wav"},
                    method="POST",
                )
                with urllib.request.urlopen(req, timeout=180) as r:
                    payload = r.read()
                global _last_use
                _last_use = time.monotonic()
            log(f"proxied {len(body)} bytes in {time.time()-t0:.2f}s")
            self._send(200, json.loads(payload.decode()))
        except Exception as e:  # noqa: BLE001
            log(f"transcribe failed: {type(e).__name__}: {e}")
            self._send(500, {"error": f"{type(e).__name__}: {e}"})


if __name__ == "__main__":
    if "--worker" in sys.argv:
        serve_worker()
    else:
        # A previous parent may have left a worker on WORKER_PORT.
        subprocess.run(
            ["sh", "-c", f"kill $(lsof -ti :{WORKER_PORT}) 2>/dev/null || true"],
            check=False,
        )
        if standby_enabled():
            # Standby persists across restarts: load immediately.
            try:
                with _lock:
                    ensure_worker()
            except Exception as e:  # noqa: BLE001
                log(f"standby startup load failed: {type(e).__name__}: {e}")
        log(f"listening, standby {'ON' if standby_enabled() else 'OFF'}, "
            f"release after {IDLE_RELEASE_S}s idle")
        threading.Thread(target=idle_releaser, daemon=True).start()
        ThreadingHTTPServer((HOST, PORT), Handler).serve_forever()
