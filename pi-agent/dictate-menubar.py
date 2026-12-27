#!/usr/bin/env python3
"""Global dictation hotkey — local ASR (Cohere Transcribe 2.0), everywhere on macOS.

⌘⇧D (Cmd+Shift+D) toggles recording from ANY app. On stop, the transcript is
pasted at the cursor of the frontmost application (via clipboard swap + ⌘V).

Runs as a menu-bar app (LaunchAgent com.roman.dictate-menubar, KeepAlive).

Permissions (first run):
  - Microphone    -> for `rec` (sox); macOS prompts on first press, allow it
  - Accessibility -> for the global hotkey tap and the synthetic ⌘V paste
                     (grant to "Python" in System Settings → Privacy & Security)
  - Input Monitoring -> for the global hotkey listener, same place

Engine: resident dictate-server on 127.0.0.1:31046 (LaunchAgent
com.roman.dictate-server). Audio never leaves this machine.
"""
import json
import os
import queue
import shutil
import signal
import subprocess
import threading
import time
import urllib.request

import rumps
from pynput import keyboard

def log(msg):
    """Timestamped logging — the old log had no timestamps, which made it
    impossible to correlate failures with idle/sleep/device events."""
    print(f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {msg}", flush=True)


try:
    from Foundation import NSMakeRect
    from AppKit import (NSWindow, NSColor, NSTextField, NSFont,
                        NSScreen, NSWindowCollectionBehaviorCanJoinAllSpaces,
                        NSWindowCollectionBehaviorFullScreenAuxiliary,
                        NSCenterTextAlignment)
    HAS_APPKIT = True
except Exception as _e:
    log(f"AppKit overlay unavailable: {_e}")
    HAS_APPKIT = False

try:
    from Quartz import CGEventTapEnable, CGEventTapIsEnabled
except Exception:
    CGEventTapEnable = CGEventTapIsEnabled = None

SERVER_URL = "http://127.0.0.1:31046/transcribe"
HOTKEY = "<cmd>+<shift>+d"
REC_BIN = shutil.which("rec") or "/opt/homebrew/bin/rec"  # launchd PATH has no /opt/homebrew/bin
REC_ERR_LOG = os.path.expanduser("~/.pi/agent/logs/dictate-menubar-rec.err")
WAV_PATH = os.path.expanduser("~/.pi/agent/logs/dictate-last.wav")
QUIET_RMS = 0.005  # below this we archive the wav even on success (diagnostics)

try:
    import audio_devices  # CoreAudio introspection, same directory
except Exception as _e:
    audio_devices = None
    print(f"audio_devices unavailable: {_e}", flush=True)


IDLE, REC, BUSY = "idle", "recording", "busy"

# live physical-modifier state (updated by the hotkey listener) — used to
# wait for ⌘⇧ release before typing, else every letter comes out SHIFTED
MODS = {"cmd": False, "shift": False, "opt": False}
TAP_STATS = {"events": 0}  # key events seen by the tap — liveness proof


def _wait_mods_released(timeout: float = 10.0) -> None:
    """Block until the user physically releases ⌘/⇧ (or timeout)."""
    t0 = time.time()
    while any(MODS.values()) and time.time() - t0 < timeout:
        time.sleep(0.05)
    log(f"mods at delivery: {dict(MODS)} (waited {time.time()-t0:.2f}s)")


def notify(title, text=""):
    log(f"notify: {title} | {text}")
    # osascript channel — the one proven to display banners on this machine
    try:
        subprocess.run(
            ["osascript", "-e",
             f'display notification {json.dumps(str(text)[:200])} '
             f'with title "Dictation" subtitle {json.dumps(str(title)[:80])}'],
            capture_output=True, timeout=5)
    except Exception as e:
        log(f"notify failed: {type(e).__name__}: {e}")


# Chromium-family apps that swallow session-level synthetic ⌘V
STUBBORN = ("helium", "chrom", "brave", "vivaldi", "edge", "arc", "orbit")


def _sanitize_for_typing(text: str) -> str:
    """newlines/tabs would hit Enter/Tab — flatten to spaces."""
    return text.replace("\r", " ").replace("\n", " ").replace("\t", " ")


def _type_text_quartz(text: str) -> bool:
    """Type via CGEvent unicode injection: each event carries its own text
    with flags=0 — immune to caps-lock latches, held modifiers, and keyboard
    layout (the cause of the ALL-CAPS bug). Chunks of 20 chars per event."""
    try:
        from Quartz import (CGEventCreateKeyboardEvent,
                            CGEventKeyboardSetUnicodeString,
                            CGEventPost, kCGHIDEventTap)
        for i in range(0, len(text), 20):
            chunk = text[i:i + 20]
            for down in (True, False):
                ev = CGEventCreateKeyboardEvent(None, 0, down)
                CGEventKeyboardSetUnicodeString(ev, len(chunk), chunk)
                CGEventPost(kCGHIDEventTap, ev)
            time.sleep(0.02)
        log("deliver method: typing (quartz unicode)")
        return True
    except Exception as e:
        log(f"quartz typing failed: {type(e).__name__}: {e}")
        return False


def _type_text(text: str) -> bool:
    if _type_text_quartz(_sanitize_for_typing(text)):
        return True
    # fallback: System Events keystroke (layout+modifier sensitive)
    t = _sanitize_for_typing(text).replace("\\", "\\\\").replace('"', '\\"')
    r = subprocess.run(
        ["osascript", "-e",
         f'tell application "System Events" to keystroke "{t}"'],
        capture_output=True, timeout=15)
    if r.returncode == 0:
        log("deliver method: typing (System Events)")
        return True
    log(f"typing failed: {r.stderr.decode()[:120]}")
    return False


def _paste_keystroke_quartz() -> bool:
    """⌘V via virtual keycode 9 (kVK_ANSI_V), posted at HID level.
    Virtual keycodes are layout-INDEPENDENT, so this works under any input
    source. The old osascript `keystroke "v"` is character-based: with the
    Russian layout active the layout has no 'v' (physical V = 'м'), no real
    ⌘V reaches the target, yet osascript still exits 0 — paste silently
    died under non-Latin input sources (2026-12-06)."""
    try:
        from Quartz import (CGEventCreateKeyboardEvent, CGEventPost,
                            CGEventSetFlags, kCGHIDEventTap,
                            kCGEventFlagMaskCommand)
        for down in (True, False):
            ev = CGEventCreateKeyboardEvent(None, 9, down)  # 9 = kVK_ANSI_V
            CGEventSetFlags(ev, kCGEventFlagMaskCommand)
            CGEventPost(kCGHIDEventTap, ev)
        log("deliver method: quartz ⌘V (keycode 9)")
        return True
    except Exception as e:
        log(f"quartz paste failed: {type(e).__name__}: {e}")
        return False


def _paste_keystroke_osascript() -> bool:
    # `key code 9` (= V), NOT `keystroke "v"` — keycodes are layout-
    # independent, characters are not (Russian input source broke the paste).
    r = subprocess.run(
        ["osascript", "-e",
         'tell application "System Events" to key code 9 using command down'],
        capture_output=True, timeout=5)
    if r.returncode == 0:
        log("deliver method: osascript ⌘V (key code 9)")
        return True
    log(f"osascript paste failed ({r.returncode}): {r.stderr.decode()[:120]}")
    return False


def _paste_keystroke_pynput() -> None:
    c = keyboard.Controller()
    c.press(keyboard.Key.cmd)
    c.tap(keyboard.KeyCode.from_vk(9))  # 9 = kVK_ANSI_V, layout-independent
    c.release(keyboard.Key.cmd)
    log("deliver method: pynput ⌘V (vk 9)")


def deliver_text(text: str) -> str:
    """Get the transcript into the focused field of the frontmost app.
    Returns the app name. Chromium forks: type directly (they block
    synthetic paste). Everyone else: clipboard swap + ⌘V."""
    _wait_mods_released()  # ⌘⇧ still physically held would SHIFT every letter
    target, bundle_id = "?", ""
    try:
        from AppKit import NSWorkspace
        # read-only probe (no layer/UI mutation -> creates no CA transaction);
        # safe off-main, unlike UI writes. All UI writes go through _ovq.
        app = NSWorkspace.sharedWorkspace().frontmostApplication()
        target = app.localizedName()
        bundle_id = app.bundleIdentifier() or ""
    except Exception as e:
        log(f"frontmost probe failed: {type(e).__name__}: {e}")

    if any(s in bundle_id.lower() for s in STUBBORN):
        if _type_text(text):
            return target
        # typing failed: leave transcript on the clipboard for a manual ⌘V
        subprocess.run(["pbcopy"], input=text.encode(), check=False)
        notify("press ⌘V to paste", text[:120])
        return target

    old = subprocess.run(["pbpaste"], capture_output=True, text=True).stdout
    subprocess.run(["pbcopy"], input=text.encode(), check=False)
    time.sleep(0.05)
    try:
        if not (_paste_keystroke_quartz() or _paste_keystroke_osascript()):
            _paste_keystroke_pynput()
        time.sleep(0.6)  # let the target app read the clipboard
    finally:
        subprocess.run(["pbcopy"], input=old.encode(), check=False)
    return target



class DictateApp(rumps.App):
    def __init__(self):
        super().__init__("🎙", quit_button=None)
        self.state = IDLE
        self.proc = None
        self.wav = None
        self.cancelled = False
        self.title = "🎙"
        self._overlay = None
        self._ovq = queue.Queue()  # overlay ops from any thread -> main thread
        self._mic = "?"  # cached default input name (mic poller)
        self._standby_item = rumps.MenuItem("Standby: OFF")
        self._blink = None          # standby blink state — main-thread pump only
        self._standby_busy = False  # one standby toggle in flight
        self._standby_overlay_mine = False
        self._tap_tick = [0]

        self.menu = [
            rumps.MenuItem("Start / Stop dictation"),
            rumps.MenuItem("Cancel recording"),
            None,
            self._standby_item,
            rumps.MenuItem("Check server"),
            rumps.MenuItem("Quit"),
        ]

        threading.Thread(target=self._sync_standby_menu, daemon=True).start()

        # tap liveness/list is shared with the tap thread: create the list
        # BEFORE the thread starts and only ever mutate it in place —
        # rebinding it raced __init__ (2026-12-04: __init__'s assignment
        # landed after the thread's and blanked the tap reference, silently
        # neutering the watchdog while the tap itself kept working).
        self._tap_holder = []
        threading.Thread(target=self._run_tap_probe, daemon=True).start()
        threading.Thread(target=self._run_event_tap, daemon=True).start()
        log(f"global hotkey registered: {HOTKEY}")
        if audio_devices:
            threading.Thread(target=self._run_mic_poller, daemon=True).start()
        self._kill_orphan_rec()

        # main-thread pump that applies overlay changes
        self._timer = rumps.Timer(self._drain_overlay, 0.10)
        self._timer.start()
        # tap watchdog: re-enable the event tap if macOS disabled it (timeout)
        self._watchdog = rumps.Timer(self._tap_watchdog, 5.0)
        self._watchdog.start()
        log(f"overlay pump started, AppKit: {HAS_APPKIT}")

    def _tap_watchdog(self, _sender=None):
        self._tap_tick[0] += 1
        if self._tap_tick[0] % 720 == 0:  # hourly at the 5 s pump
            # A tap that registers but routes no events (broken WindowServer
            # registration, wrong session) is silent otherwise — this line is
            # the proof it is (or is not) seeing real key activity.
            log(f"tap: {TAP_STATS['events']} key events seen in the last hour")
            TAP_STATS["events"] = 0
        if not self._tap_holder:
            return
        tap = self._tap_holder[0]
        try:
            if CGEventTapIsEnabled and not CGEventTapIsEnabled(tap):
                CGEventTapEnable(tap, True)
                log("tap watchdog: macOS had disabled the tap — re-enabled")
        except Exception:
            pass

    # ---------------- visual overlay (main thread only) ----------------

    def _drain_overlay(self, _sender=None):
        """Single place where AppKit gets touched: this rumps timer runs on
        the MAIN thread, and every AppKit mutation in the app is marshaled
        here via _ovq. Calling AppKit from other threads (the event-tap
        callback, _finish worker) was the root cause of the recurring
        SIGABRT/SIGSEGV crashes: rumps' self.title setter from the tap
        thread created CoreAnimation transactions there, racing the
        main-thread overlay transactions -> display-list double-free
        (crash reports 2026-11-23/24/28)."""
        try:
            while True:
                op, text, rgb = self._ovq.get_nowait()
                if op == "title":
                    self.title = text
                    self._blink = None  # dictation owns the title now
                elif op == "standby-item":
                    self._standby_item.title = text
                elif op == "standby-blink":
                    # blink the title between 🎙 and `text`: ⏳ inquiring
                    # (30 s — outlasts the ~12 s model load), ⚡/💤 result
                    # (≥5 s so the state is unmissable).
                    hold = 30.0 if text == "⏳" else 5.6
                    self._blink = {"icon": text, "until": time.monotonic() + hold,
                                   "tick": 0, "phase": True}
                    self.title = text
                elif op == "standby-blink-stop":
                    self._blink = None
                    self.title = "🎙"
                    if self._standby_overlay_mine:
                        self._overlay_hide()
                        self._standby_overlay_mine = False
                elif op == "standby-overlay":
                    self._overlay_show(text, rgb)
                    self._standby_overlay_mine = True
                elif op == "show":
                    self._overlay_show(text, rgb)
                else:
                    self._overlay_hide()
        except queue.Empty:
            pass
        if self._blink is not None:
            b = self._blink
            b["tick"] += 1
            if b["tick"] % 3 == 0:  # 0.3 s per phase at the 0.10 s pump
                b["phase"] = not b["phase"]
                self.title = b["icon"] if b["phase"] else "🎙"
            if time.monotonic() >= b["until"]:
                self._blink = None
                self.title = "🎙"
                # hide the standby banner, but never a dictation overlay
                if self._standby_overlay_mine and self.state == IDLE:
                    self._overlay_hide()
                    self._standby_overlay_mine = False

    def _overlay_show(self, text, rgb):
        if not HAS_APPKIT:
            return
        try:
            # Persistent window, created lazily here (main thread only) and
            # never destroyed: shown/hidden via orderFront/orderOut and
            # updated in place. No close()/release anywhere — manual teardown
            # of an NSWindow from pyobjc over-releases it (close() releases
            # the ObjC object, the Python wrapper releases it again -> zombie
            # -> SIGSEGV in autoreleasePoolPop, crash 2026-11-28 17:02).
            if self._overlay is None:
                win = NSWindow.alloc().initWithContentRect_styleMask_backing_defer_(
                    NSMakeRect(0, 0, 260, 64), 0, 2, False)
                win.setLevel_(25)  # NSStatusWindowLevel — above all normal windows
                win.setOpaque_(False)
                win.setHasShadow_(True)
                win.setIgnoresMouseEvents_(True)
                win.setCollectionBehavior_(
                    NSWindowCollectionBehaviorCanJoinAllSpaces |
                    NSWindowCollectionBehaviorFullScreenAuxiliary)
                label = NSTextField.alloc().initWithFrame_(NSMakeRect(0, 0, 260, 64))
                label.setEditable_(False)
                label.setBordered_(False)
                label.setDrawsBackground_(False)
                label.setAlignment_(NSCenterTextAlignment)
                label.setFont_(NSFont.boldSystemFontOfSize_(24))
                label.setTextColor_(NSColor.whiteColor())
                win.contentView().addSubview_(label)
                self._overlay = (win, label)
            win, label = self._overlay
            win.setBackgroundColor_(NSColor.colorWithCalibratedRed_green_blue_alpha_(
                rgb[0], rgb[1], rgb[2], 0.94))
            label.setStringValue_(text)
            frame = NSScreen.mainScreen().frame()
            win.setFrameOrigin_((frame.origin.x + (frame.size.width - 260) / 2,
                                 frame.origin.y + frame.size.height - 140))
            win.orderFrontRegardless()
        except Exception as e:
            log(f"overlay show failed: {type(e).__name__}: {e}")

    def _overlay_hide(self):
        if not HAS_APPKIT or self._overlay is None:
            return
        try:
            self._overlay[0].orderOut_(None)
        except Exception as e:
            log(f"overlay hide failed: {type(e).__name__}: {e}")

    def _ov(self, op, text="", rgb=(1, 1, 1)):
        self._ovq.put((op, text, rgb))

    def _run_mic_poller(self):
        """Watch default input device + device set; log every change with a
        timestamp (no audio stream is opened — non-perturbing).
        Deployed 2026-11-18 to test the default-input-flip hypothesis for the
        after-idle 'no speech detected' bug; 10 days of logs showed ZERO
        default-input flips and failures with healthy levels from the right
        mic — hypothesis falsified (real cause: model edge case, fixed
        server-side). Kept as cheap standing instrumentation: any future
        input-device weirdness lands in the log with timestamps."""
        last_def = None
        last_set = None
        while True:
            try:
                dev, name = audio_devices.default_input_device()
                devs = [n for _, n in audio_devices.all_devices()]
                if (dev, name) != last_def:
                    log(f"mic-poller: default input -> {name!r} (id {dev})")
                    last_def = (dev, name)
                if devs != last_set:
                    log(f"mic-poller: device set -> {devs}")
                    last_set = devs
                if name:
                    self._mic = name
            except Exception as e:
                log(f"mic-poller failed: {type(e).__name__}: {e}")
            time.sleep(10)

    def _kill_orphan_rec(self):
        """A crash mid-recording leaves the sox `rec` child running forever:
        it holds the microphone open and writes to an unlinked wav that grows
        without bound. Kill leftovers matching OUR exact invocation."""
        try:
            out = subprocess.run(["ps", "-axo", "pid=,command="],
                                 capture_output=True, text=True, timeout=10).stdout
            for line in out.splitlines():
                line = line.strip()
                if REC_BIN in line and WAV_PATH in line:
                    pid = int(line.split()[0])
                    try:
                        os.kill(pid, signal.SIGTERM)
                        log(f"killed orphaned rec (pid {pid})")
                    except ProcessLookupError:
                        pass
        except Exception as e:
            log(f"orphan rec cleanup failed: {type(e).__name__}: {e}")

    # ---------------- core toggle ----------------

    def _run_tap_probe(self):
        """Thread-based tap liveness probe. Deliberately NOT a rumps.Timer:
        the hourly timer-based stats line never appeared, so timers are part
        of the suspicion — a daemon thread cannot lie the same way. Logs the
        event counter delta (any keystroke anywhere counts), the holder and
        the enabled flag. This is what decides 'routing dead' vs 'callback
        broken' without touching the UI."""
        last = 0
        while True:
            time.sleep(120)
            n = TAP_STATS["events"]
            holder = len(self._tap_holder) if getattr(self, "_tap_holder", None) else 0
            enabled = "?"
            try:
                if CGEventTapIsEnabled and holder:
                    enabled = bool(CGEventTapIsEnabled(self._tap_holder[0]))
            except Exception as e:
                enabled = f"err:{type(e).__name__}"
            log(f"tap probe: events/2min={n - last} total={n} holder={holder} enabled={enabled}")
            last = n

    def _run_event_tap(self):
        """Suppressing CGEventTap: ⌘⇧D triggers dictation AND is swallowed —
        apps never see the combo, so no alert beep and no double-actions
        (FSNotes Duplicate, Chrome bookmark-all-tabs, …)."""
        try:
            from Quartz import (CGEventTapCreate, kCGSessionEventTap,
                                kCGHeadInsertEventTap, kCGEventTapOptionDefault,
                                CGEventMaskBit, kCGEventKeyDown, kCGEventFlagsChanged,
                                CGEventTapEnable,
                                CFMachPortCreateRunLoopSource, CFRunLoopGetCurrent,
                                CFRunLoopAddSource, CFRunLoopRun,
                                CGEventGetIntegerValueField, kCGKeyboardEventKeycode,
                                CGEventGetFlags, kCGEventFlagMaskCommand,
                                kCGEventFlagMaskShift, kCGEventFlagMaskAlternate)
            from Foundation import kCFRunLoopCommonModes
        except Exception as e:
            log(f"Quartz tap import failed: {e}")
            return
        # NOTE: do NOT add kCGEventTapDisabledBy* to the mask — their enum
        # values (0xFFFFFFFE…) make CGEventMaskBit overflow in pyobjc and
        # CGEventTapCreate rejects the mask. A watchdog timer re-enables the
        # tap instead (see self._tap_watchdog).
        mask = CGEventMaskBit(kCGEventKeyDown) | CGEventMaskBit(kCGEventFlagsChanged)

        def callback(_proxy, etype, event, _refcon):
            try:
                TAP_STATS["events"] += 1
                flags = CGEventGetFlags(event)
                MODS["cmd"] = bool(flags & kCGEventFlagMaskCommand)
                MODS["shift"] = bool(flags & kCGEventFlagMaskShift)
                MODS["opt"] = bool(flags & kCGEventFlagMaskAlternate)
                if etype == kCGEventKeyDown:
                    code = CGEventGetIntegerValueField(event, kCGKeyboardEventKeycode)
                    if code == 2 and MODS["cmd"] and MODS["shift"]:  # keycode 2 = D (9 is V!)
                        try:
                            self.toggle()
                        except Exception as e:
                            log(f"toggle failed: {type(e).__name__}: {e}")
                        return None  # swallow — apps never see ⌘⇧D
                    if code == 2 and MODS["cmd"] and MODS["opt"]:  # ⌘⌥D — standby
                        log("hotkey pressed: ⌘⌥D standby toggle")
                        threading.Thread(target=self.toggle_standby, daemon=True).start()
                        return None  # swallow — also takes over the dock shortcut
                return event
            except Exception as e:
                # Never let a callback error disable the tap or eat keystrokes.
                log(f"tap callback error: {type(e).__name__}: {e}")
                return event

        def build_tap():
            tap = CGEventTapCreate(kCGSessionEventTap, kCGHeadInsertEventTap,
                                   kCGEventTapOptionDefault, mask, callback, None)
            if tap is None:
                log("event tap create FAILED (accessibility?) — hotkey dead")
                return None
            self._tap_holder.append(tap)  # mutate in place — never rebind
            CFRunLoopAddSource(CFRunLoopGetCurrent(),
                               CFMachPortCreateRunLoopSource(None, tap, 0),
                               kCFRunLoopCommonModes)
            return tap

        while True:  # self-heal: a clean return from CFRunLoopRun means the
            # tap is unserviced (no error is raised) — rebuild it.
            if build_tap() is None:
                time.sleep(30)  # accessibility may be (re-)granted later
                continue
            log("suppressing event tap active")
            try:
                CFRunLoopRun()
            except Exception as e:
                log(f"tap runloop crashed: {type(e).__name__}: {e}")
            log("tap runloop exited — recreating tap in 1s")
            self._tap_holder.clear()  # drop the stale CFMachPortRef
            time.sleep(1)

    def toggle(self, _=None):
        log(f"hotkey pressed, state={self.state}")
        if self.state == IDLE:
            self.start()
        elif self.state == REC:
            self.stop()
        elif self.state == BUSY:
            # first request after standby can take ~20-40 s (weights paged
            # out); make the wait visible instead of silently swallowing the
            # hotkey press ("I repressed and nothing happened").
            # NOTE: async — the tap callback must return in milliseconds or
            # macOS disables the event tap; osascript notify takes seconds.
            now = time.time()
            if now - getattr(self, "_busy_noted", 0.0) > 10:
                self._busy_noted = now
                threading.Thread(
                    target=notify,
                    args=("still transcribing…",
                          "server may be warming up after standby"),
                    daemon=True).start()

    def start(self):
        if self.state != IDLE:
            return
        self.cancelled = False
        self.wav = WAV_PATH
        try:
            os.remove(self.wav)
        except OSError:
            pass
        try:
            self._rec_err = open(REC_ERR_LOG, "ab")
            self.proc = subprocess.Popen(
                [REC_BIN, "-q", "-r", "16000", "-c", "1", self.wav],
                stdout=subprocess.DEVNULL, stderr=self._rec_err,
            )
        except FileNotFoundError:
            notify("sox missing", REC_BIN)
            return
        self.state = REC
        self._ov("title", "●")
        self._ov("show", "● REC", (1.0, 0.22, 0.19))
        log(f"recording… [mic: {self._mic}]")

    def stop(self):
        if self.state != REC:
            return
        self.state = BUSY
        self._ov("title", "⏳")
        self._ov("show", "⏳ transcribing…", (1.0, 0.60, 0.0))
        # proc teardown happens in _finish (worker thread) — the tap callback
        # must return in milliseconds or macOS disables the tap
        threading.Thread(target=self._finish, daemon=True).start()

    # ---------------- menu callbacks ----------------

    @rumps.clicked("Start / Stop dictation")
    def toggle_menu(self, _):
        self.toggle()

    @rumps.clicked("Standby: OFF", "Standby: ON")
    def toggle_standby_menu(self, _):
        # HTTP in a thread; the menu callback runs on the main thread and the
        # ON branch blocks ~10 s while the model loads.
        threading.Thread(target=self.toggle_standby, daemon=True).start()

    def _sync_standby_menu(self):
        try:
            with urllib.request.urlopen("http://127.0.0.1:31046/standby", timeout=2) as r:
                on = json.loads(r.read().decode()).get("standby", False)
            self._ov("standby-item", "Standby: ON" if on else "Standby: OFF")
        except Exception:
            self._ov("standby-item", "Standby: ?")

    def toggle_standby(self):
        """⌘⌥D / menu: weights stay resident (ON) vs release after 90 s idle.

        Feedback is visual, not notification-dependent: the title blinks
        ⏳ while the request runs, then ⚡/💤 for ≥5 s with a center-screen
        banner — banners from `display notification` can be suppressed by
        notification settings, the blinking title cannot."""
        if self._standby_busy:
            log("standby toggle already in flight — ignored")
            return  # rapid double-press must not double-toggle (race 2026-12-04)
        self._standby_busy = True
        try:
            self._ov("standby-blink", "⏳")
            self._ov("standby-overlay", "standby…", (0.15, 0.40, 0.85))
            try:
                with urllib.request.urlopen("http://127.0.0.1:31046/standby", timeout=2) as r:
                    cur = bool(json.loads(r.read().decode()).get("standby", False))
            except Exception:
                self._ov("standby-blink-stop")
                notify("dictate-server unreachable", "standby not toggled")
                return
            new = not cur
            req = urllib.request.Request(
                "http://127.0.0.1:31046/standby",
                data=json.dumps({"standby": new}).encode(),
                headers={"Content-Type": "application/json"}, method="POST")
            try:
                # ON blocks ~10–12 s while the model loads; ⏳ keeps blinking
                with urllib.request.urlopen(req, timeout=120):
                    pass
            except Exception as e:
                self._ov("standby-blink-stop")
                notify("standby toggle failed", f"{type(e).__name__}: {str(e)[:60]}")
                return
            self._ov("standby-item", "Standby: ON" if new else "Standby: OFF")
            # re-arm the blink with the real icon — ≥5 s of result feedback
            self._ov("standby-blink", "⚡" if new else "💤")
            if new:
                self._ov("standby-overlay",
                         "⚡ STANDBY ON — weights stay in memory", (0.05, 0.55, 0.15))
            else:
                self._ov("standby-overlay",
                         "💤 STANDBY OFF — releases when idle", (0.15, 0.40, 0.85))
            if new:
                notify("Standby ON", "weights stay in memory — dictation always instant")
            else:
                notify("Standby OFF", "weights release after ~90 s idle")
        finally:
            self._standby_busy = False

    @rumps.clicked("Cancel recording")
    def cancel(self, _=None):
        if self.state == REC:
            self.cancelled = True
            if self.proc:
                self.proc.terminate()
        self.state = IDLE
        self._ov("title", "🎙")
        self._ov("hide")

    @rumps.clicked("Check server")
    def check_server(self, _=None):
        try:
            with urllib.request.urlopen("http://127.0.0.1:31046/health", timeout=2) as r:
                notify("dictate-server", r.read().decode()[:80])
        except Exception as e:
            notify("dictate-server down", str(e)[:80])

    @rumps.clicked("Quit")
    def quit(self, _=None):
        self.cancel()
        rumps.quit_application()

    # ---------------- transcribe + paste ----------------

    def _finish(self):
        if self.proc:
            self.proc.terminate()
            try:
                self.proc.wait(timeout=3)
            except Exception:
                self.proc.kill()
            self.proc = None
        if getattr(self, "_rec_err", None):
            try:
                self._rec_err.close()
            except Exception:
                pass
            self._rec_err = None
        # sox patches the RIFF sizes in place on SIGTERM; wait for the header
        # to agree with the file size instead of a blind 0.35 s sleep (that
        # sleep was ~a third of the whole post-speech latency).
        t0 = time.time()
        while time.time() - t0 < 0.5:
            try:
                with open(self.wav, "rb") as f:
                    hdr = f.read(44)
                size = os.path.getsize(self.wav)
                if len(hdr) == 44 and hdr[:4] == b"RIFF" and int.from_bytes(hdr[4:8], "little") == size - 8:
                    break
            except OSError:
                pass
            time.sleep(0.01)
        log(f"rec finalized in {time.time()-t0:.3f}s")
        if self.cancelled:
            self._done()
            return
        try:
            audio = open(self.wav, "rb").read()
        except OSError as e:
            rec_err = ""
            try:
                rec_err = open(REC_ERR_LOG).read()[-120:]
            except OSError:
                pass
            notify("recording failed", (f"{e}"[:60] + " | " + rec_err)[-120:])
            self._done()
            return
        log(f"posting {len(audio)} bytes to dictate-server… [mic: {self._mic}]")
        rms = peak = None
        try:
            import numpy as np
            import soundfile as sf
            w, sr = sf.read(self.wav, dtype="float32")
            rms = float(np.sqrt((w.astype(np.float64) ** 2).mean()))
            peak = float(np.abs(w).max())
            log(f"audio: sr={sr} dur={len(w)/sr:.1f}s rms={rms:.5f} peak={peak:.4f}")
            if rms < 1e-4:
                notify("recording is silent", "check microphone input device/level")
        except Exception as e:
            log(f"audio probe skipped: {type(e).__name__}: {e}")
        try:
            with urllib.request.urlopen("http://127.0.0.1:31046/health", timeout=1) as r:
                if not json.loads(r.read().decode()).get("loaded", True):
                    self._ov("show", "loading model…", (0.15, 0.40, 0.85))
        except Exception:
            pass
        try:
            req = urllib.request.Request(SERVER_URL, data=audio,
                headers={"Content-Type": "audio/wav"}, method="POST")
            with urllib.request.urlopen(req, timeout=120) as r:
                text = json.loads(r.read().decode()).get("text", "").strip()
        except Exception as e:
            notify("ASR failed", f"{type(e).__name__}: {str(e)[:80]}")
            self._done()
            return
        log(f"asr returned {len(text)} chars: {text[:100]!r}")

        # Empty-ASR retrying is owned by dictate-server (it knows the model's
        # failure mode; one owner for one concern). Verified 2026-11-28: the
        # model returns '' on healthy speech deterministically and eps-dither
        # recovers it server-side. No client-side retry needed.

        # Ground truth for the diagnosis: keep the audio of every failed /
        # ultra-quiet cycle (bounded retention). Synthetic tests proved quiet
        # speech still transcribes — so a failed cycle means the user's voice
        # wasn't really IN the captured signal; these archives are how we
        # confirm which mic/mode produced it.
        if not text or (rms is not None and rms < QUIET_RMS):
            try:
                import glob
                arch_dir = os.path.join(os.path.dirname(WAV_PATH), "dictate-failed")
                os.makedirs(arch_dir, exist_ok=True)
                mic_tag = "".join(c if c.isalnum() else "_" for c in self._mic)[:32]
                dst = os.path.join(arch_dir, time.strftime("%Y%m%d-%H%M%S") +
                                   f"-rms{rms if rms is None else round(rms, 5)}-{mic_tag}.wav")
                shutil.copyfile(self.wav, dst)
                for old in sorted(glob.glob(os.path.join(arch_dir, "*.wav")))[:-10]:
                    os.remove(old)
                log(f"archived failed cycle -> {dst}")
            except Exception as e:
                log(f"archive failed: {type(e).__name__}: {e}")

        if text:
            try:
                target = deliver_text(text)
                log(f"delivered -> {target}")
                notify(f"✓ pasted to {target}", text[:120])
            except Exception as e:
                notify("delivery failed", f"{type(e).__name__}: {str(e)[:80]}")
        else:
            notify("no speech detected", f"mic: {self._mic}, rms {rms if rms is None else round(rms, 5)}")
        self._done()

    def _done(self):
        self.state = IDLE
        self._ov("title", "🎙")
        self._ov("hide")
        log("cycle complete")


if __name__ == "__main__":
    DictateApp().run()
