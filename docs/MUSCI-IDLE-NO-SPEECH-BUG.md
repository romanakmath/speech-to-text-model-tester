# Musci dictation: after-standby bugs — full diagnosis (2026-11-28)

Three distinct root causes were confirmed for the user-visible symptoms
("after reopening from standby I wait unnecessarily long", "recording starts
but repressing does nothing, nothing gets pasted", intermittent
"no speech detected").

## 1. App crash mid-dictation → dictation silently lost

**Symptom**: press ⌘⇧D → "● REC" appears → press to stop → *nothing happens*,
nothing pasted (app crashes; launchd KeepAlive relaunches instantly, so it
*looks* like the stop press did nothing).

**Root cause (corrected after a wrong first diagnosis)**: AppKit UI access
from non-main threads. The overlay NSWindow was correctly marshaled to the
main thread via a queue, but rumps' `self.title = "●"` setter — called from
the **event-tap callback thread** (`toggle → start/stop`) and from the
**`_finish` worker thread** (`_done`) — mutates the NSStatusItem UI and
creates CoreAnimation transactions on those threads' runloops. Those CA
transactions race the main-thread overlay transactions on shared layer
state → CG display-list resource double-free.

**Evidence**: crash reports 11-23 (SIGSEGV), 11-24 & 14:28 (SIGABRT): both
the event-tap thread's runloop and the main runloop caught in
`CA::Transaction::flush_as_runloop_observer → CA::Layer::display_if_needed →
dl_Finalize → POINTER_BEING_FREED_WAS_NOT_ALLOCATED`. The tap runloop only
has CA observers because the title setter created transactions there. The
standby correlation was a red herring — post-wake CoreAnimation rebuild
widens the race window.

**Wrong first fix (kept for the record)**: "recreate the overlay window per
show + close()" — diagnosed as stale display-lists across standby. The
window-per-show part was harmless, but `win.close()` from pyobjc
**over-releases** the NSWindow (close() releases the ObjC object, the
Python wrapper releases it again → zombie → SIGSEGV in
`objc_autoreleasePoolPop`, crash 2026-11-28 17:02, introduced by that fix).

**Correct fix**: (a) ALL AppKit mutations go through the single main-thread
pump — the title is now set via the overlay queue ("title" op) drained by
the 0.10 s rumps timer; (b) persistent overlay window, created lazily on
the main thread, never destroyed (orderOut to hide; no close/release
anywhere). Plus: kill orphaned `rec` children at startup (a crashed parent
leaves sox recording forever), and a "still transcribing…" notification
when the hotkey is pressed during BUSY (previously silently ignored).

## 2. First transcription after idle takes ~30 s ("wait unnecessarily long")

**Evidence** (2026-11-28 23:16, machine awake — not only post-standby):

```
23:15:12  keep-warm ok (heartbeat, 0.98s)     # silence path hot
23:16:27  transcribed 168412 bytes in 30.41s  # first speech clip
23:16:52  transcribed 141008 bytes in 1.04s   # every later clip
```

A 0.5 s silence heartbeat every 240 s does not keep the model warm. The
feature extractor pads every clip to 30 s, but the encoder packs only the
valid frames and the decoder emits one token on silence versus many on
speech. Silence never touches the decoder weights, so macOS reclaims them
and the next real dictation page-faults ~4 GB. The same log shows the
silence heartbeat itself taking 8–20 s — and it held the request lock the
whole time, so a dictation during a cold heartbeat waited on it too.

**First attempt (failed, 2026-11-29):** `mlock` of `storage().data_ptr()`
reported 4.09 GB pinned. It pins the CPU mapping, not the private Metal
heap. `vmmap` after 18 h showed **2.4 GB of 4.4 GB IOAccelerator memory
swapped**. The AppKit wake watcher was armed and never ran — this process
has no run loop, so `NSWorkspaceDidWakeNotification` is never delivered.
Lid opened 17:04, first dictation 17:24, **41.73 s**.

**What we stopped doing:** pinning or repeatedly touching the 4 GB heap so
the OS cannot reclaim it. That keeps a dictation tool at ~5 GB all day for
a few minutes of actual use, and it still did not make the first sentence
after sleep instant.

**Current design:** the weights live in a child process. The parent is a
proxy. Measured idle: **17 MB**. While a burst is in progress the child
holds ~6 GB; the first sentence pays the checkpoint load (~10 s, overlay
says "loading model…"), later sentences are ~1 s. After 90 s with no
request the child is exited — that is what returns the memory. Deleting
the model inside one process did not: `empty_cache()` dropped the Metal
heap and left **503 MB** of allocator pages behind.

## 3. Intermittent empty transcription on healthy audio → "no speech detected"

**Evidence**: archived failed cycles (2026-11-28 00:23, 14:57, 15:01) show
healthy levels (rms 0.008–0.010, voiced/syllabic statistics identical to
known-good recordings, mic = MacBook Pro Microphone, no default-input flip
in the mic-poller log), yet the ASR returns '' — **deterministically**, on
re-post, AND on CPU+float32 (not an MPS/f16 numerics issue — it's a model
failure mode). Perturbation experiments: the exact same samples with
ε-dither (σ=1e-4) or lead-in silence transcribe perfectly; gain/DC-removal/
truncation do not. 3 occurrences in ~100 dictations.

**Fix** (`musci-server.py`): on empty result for clips ≥ 1 s, retry with
(1) dither σ=1e-4 (seed 42 — recovered all three archived failures),
(2) dither σ=1e-4 + 100 ms leading silence. Costs an extra 1–3 s only in
the rare failing case. The client-side amplify-rescue from 2026-11-18
remains as additional insurance.

## Earlier hypothesis (2026-11-18) — status

The "default input device flip after idle" hypothesis was **not confirmed**:
the mic-poller has logged zero default-input flips across 10 days; failures
showed the expected mic with healthy levels. The original pre-fix log's
quiet failures (rms ~0.002) may have been the same model issue combined
with far-field speech; the instrumentation deployed then (timestamps,
mic-poller, archives) is what made today's full diagnosis possible.

## Verification

- `test_empty_asr_retry.py` — post-deploy: all archived failed cycles must
  transcribe through the fixed server.
- `test_idle_bug_rescue.py` — quiet-audio level robustness (2026-11-18).
- Idle parent footprint measured at 17 MB (14 MB RSS). After one
  transcription and 90 s, log says `model released`, no worker process,
  parent still 17 MB.
- Crash fix verified by code + compile; real-world confirmation = absence of
  new crash reports in `~/Library/Logs/DiagnosticReports/` after standby
  cycles.
