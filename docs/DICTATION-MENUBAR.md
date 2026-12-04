# System-wide dictation (dictate-menubar) — findings & gotchas

`⌘⇧D` in **any** app → record → local Musci ASR → text at cursor.
The whole stack lives in `pi-agent/dictate-menubar.py` (rumps menu-bar app,
LaunchAgent `com.roman.dictate-menubar`, Python = `~/.pi/agent/venvs/asr`).

## Delivery matrix (the hard-won part)

| Frontmost app | Method | Why |
|---|---|---|
| Native apps (TextEdit, FSNotes…) | clipboard swap + synthetic ⌘V (System Events keystroke, pynput fallback) | proven |
| **Chromium forks** (Helium `net.imput.helium`, Chrome, Brave, Arc, Vivaldi, Edge) | **type the transcript directly** (System Events `keystroke`) | they silently swallow *every* synthetic paste vector we tried |

Synthetic paste vectors tried and **dead in Helium** (all work in TextEdit):

1. pynput `Controller` ⌘V (session CGEvent post)
2. System Events `keystroke "v" using command down`
3. `CGEventPostToPid` — event posted directly into the browser PID

`keystroke "some text"` (typing, no clipboard) gets through — that's what
TextExpander has always done in browsers. Chromium forks filter synthetic
*paste* (clipboard access is privacy-sensitive) but not synthetic typing.

## ALL-CAPS bug

Two stacked causes, both fixed:

1. **Phantom caps-lock latch**: the HID event-source state had
   `kCGEventFlagMaskAlphaShift` set even though the user's physical caps
   lock was off — manual typing unaffected, but *synthetic* typing
   (System Events `keystroke`, which maps through the layout honoring
   that state) came out ALL CAPS. Diagnosed via
   `CGEventSourceFlagsState(kCGEventSourceStateHIDSystemState)`;
   cleared by toggling keycode 57 synthetically.
2. **Held modifiers**: users hold the stop-press ⌘**⇧**D through the
   banner change; `keystroke` inherits held modifiers, shifting every
   letter. A synthetic `key up` cannot override a physically held key.

Final delivery method (immune to both): **CGEvent unicode injection** —
`CGEventKeyboardSetUnicodeString` carries the text inside each event with
flags=0, chunks of 20 chars; no layout mapping, no modifier state, no
caps state can touch it. System Events `keystroke` kept only as fallback.
Also: `_wait_mods_released` (pynput tracks live ⌘/⇧) protects the
clipboard-paste path.

## macOS 27 permission saga (exact order matters)

- **Input Monitoring** — global hotkey tap (pynput listener)
- **Accessibility** — synthetic keystroke injection
- **Microphone** — prompts on first ⌘⇧D press; allow once
- All three must be granted to the **real binary**, not a symlink:
  `/opt/homebrew/Cellar/python@3.13/<ver>/Frameworks/Python.framework/Versions/3.13/Resources/Python.app`
  The venv `bin/python` is a symlink — the System Settings picker can't
  resolve it. Use ⌘⇧G in the picker and paste the full path. A
  Homebrew python upgrade changes the Cellar path → grant silently detaches
  (symptom: hotkey dead, log shows "This process is not trusted!").
- A process started **before** the grant keeps a dead event tap — restart
  the agent after granting: `launchctl kickstart -k gui/$(id -u)/com.roman.dictate-menubar`

## Feedback channels (macOS gives bare scripts nothing)

- **Floating banner** (red ● REC / orange ⏳): AppKit NSWindow, level 25,
  `CanJoinAllSpaces | FullScreenAuxiliary`, `ignoresMouseEvents` — above
  every app/space/fullscreen. The only always-visible cue.
- **Toasts**: `osascript display notification` — the one channel that
  displays banners on this machine. rumps notifications were **silently
  invisible** even with "Python" enabled in System Settings → Notifications.

## Debug plumbing (all failures were invisible by default)

- every hotkey press logs `hotkey pressed, state=…`
- `audio: sr=… dur=… rms=… peak=…` before each POST (silence detector:
  room tone ≈ rms 0.009; healthy speech ≈ 0.04–0.15 quiet, 0.2+ loud)
- `asr returned N chars: '…'`, `deliver method: …`, `delivered -> <App>`
- rec stderr → `~/.pi/agent/logs/dictate-menubar-rec.err`
- wav → `~/.pi/agent/logs/dictate-last.wav` (stable path; see TMPDIR gotcha)

## Gotchas

- **launchd PATH** has no `/opt/homebrew/bin` — `rec` must be resolved
  absolutely (`shutil.which` at import, fallback hardcoded).
- `tempfile.mktemp` writes to the **per-user TMPDIR**
  (`/var/folders/…/T/`), not `/tmp` — don't glob `/tmp` for recordings.
- sox `rec -r 16000` warns "can't set sample rate 16000; using 48000"
  (device rate) but the **output file is still 16 kHz** — sox resamples.
- musci-server resamples anything non-16k via librosa fallback anyway.
- Raw sox capture has **no AGC** (browsers apply AGC — that's why pi-web
  dictation felt more reliable). +12 dB software gain tested then removed
  per preference; normal speaking volume works (rms ≈ 0.04).
- Killing the agent leaves a child `rec` orphan recording forever —
  `pkill -f "dictate-global"` / new cycles overwrite a stable path now.
- System Events keystroke with `\n` would hit **Return** (submits search
  boxes) — transcripts are flattened to single-line before typing.

## App-shortcut conflicts (⌘⇧D double-fires)

**Solved generically**: the hotkey now uses a *suppressing* CGEventTap

pyobjc pitfalls hit here: (1) `CFRunLoopAddSource(rl, source, 0)` —
integer 0 is not a valid run-loop mode; must pass
`kCFRunLoopCommonModes` (from `Foundation`), else the tap creates fine
but hears **nothing** (symptom: hotkey dead + apps beep). (2) Never put
`kCGEventTapDisabledByTimeout`/`...ByUserInput` into the event mask —
their enum values (0xFFFFFFFE…) make `CGEventMaskBit` overflow in
Python and `CGEventTapCreate` rejects the mask ("depythonifying
'unsigned long long'"). Use a watchdog `rumps.Timer` calling
`CGEventTapEnable(tap, True)` every few s instead.

**Why the watchdog is warranted (review verdict):** macOS silently
disables any event tap whose callback stalls (~1 s). A dead tap = dead
hotkey + the app-level beep returns — exactly the failures this saga
was full of. Primary fix: keep the callback sub-millisecond — the sox
`terminate()+wait(3)` teardown moved out of `stop()` into the
`_finish` worker thread. Watchdog remains as a 6-line idempotent
dead-man's switch (`CGEventTapEnable(tap, True)` is a no-op when the
tap is healthy) for pathological stalls (fork storms, system hiccups).
The "proper" alternative — receiving `kCGEventTapDisabledBy*` events —
is the broken-in-pyobjc path above.
(`kCGEventTapOptionDefault`, returns `None` for ⌘⇧D) — the keystroke
triggers dictation and is **swallowed before any app sees it**. No alert
beep, no double-actions (FSNotes Duplicate, Chrome Bookmark-All-Tabs, …)
anywhere. Requires Accessibility (already granted for the tap itself).

History: the original pynput listener was listen-only, so ⌘⇧D *also*
reached apps. FSNotes' File ▸ Duplicate was bound to it (every dictation
duplicated the note); unbound via
`defaults write co.fluder.FSNotes NSUserKeyEquivalents -dict-add "Duplicate" "^~D"`.
Unbound apps then *beeped* (macOS alert sound for unhandled key
equivalents) — the beep existed only because apps received the combo.
Verify app bindings live via System Events (`AXMenuItemCmdChar`,
`AXMenuItemCmdModifiers`).

## Ops

```bash
# restart after edits
launchctl kickstart -k gui/$(id -u)/com.roman.dictate-menubar
# logs
tail -f ~/.pi/agent/logs/dictate-menubar.log
# deploy from repo
cd speech-to-text-model-tester && ./bin/deploy.sh
```

## Standby mode (⌘⌥D)

Memory vs latency is a real trade-off: the weights are ~4 GB of private
Metal memory plus ~0.5 GB allocator pages, and torch cannot return the
allocator pages while staying alive in one process. The default is
memory-saving: the model loads in a child process on the first request of
a burst (~10 s), and exits 90 s after the last sentence (idle = 17 MB).

**Standby ON** (⌘⌥D, or the menu item): the weights stay resident — every
dictation is ~1 s, at the cost of ~6 GB held all day. The flag persists in
`~/.pi/agent/musci-standby` across restarts; the server loads the model at
startup when it is on. The menu item mirrors the state (synced from
`GET /standby`, updated through the main-thread pump like every other
AppKit mutation).

Both combos are swallowed by the event tap, so ⌘⌥D no longer reaches
macOS — the Dock hide/show shortcut is taken over by design.

Server API: `GET /standby`, `POST /standby {"standby": true|false}`.

## Standby feedback (fixed 2026-12-04)

`display notification` banners can be suppressed by notification settings —
the ON/OFF toggles fired all day while the user saw nothing. Feedback is now
visual and cannot be suppressed: the menubar title blinks ⏳ while the
request runs (model load ~12 s), then ⚡/💤 for ≥5 s with a center-screen
banner. Rapid double-presses are ignored while a toggle is in flight, and
the server serializes flag writes under its request lock — a racing pair of
POSTs used to leave the flag contradicting the last log line (and the idle
releaser then killed the "ON" worker 90 s later).
