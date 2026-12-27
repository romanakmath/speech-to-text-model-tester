#!/usr/bin/env bash
# Deploy the pi-agent integration files from this repo to their live locations.
# Run after editing the copies in pi-agent/ — then test dictation (⌘⇧D in any
# app, Meta+D inside pi).
#
#   ./bin/deploy.sh          copy files + restart the dictate-server and
#                            dictate-menubar LaunchAgents
#
# Live locations:
#   dictate-server.py, dictate-menubar.py, audio_devices.py -> ~/.pi/agent/bin/
#     (server = local ASR on 127.0.0.1:31046, menubar = global ⌘⇧D hotkey)
#   dictate-webview.ts              -> ~/.pi/agent/extensions/   (needs /reload or a new session)
#   com.roman.dictate-server.plist, com.roman.dictate-menubar.plist -> ~/Library/LaunchAgents/
#
# NOT deployed from here: the browser overlay pi-web-dictate.js and its
# installer belong to ~/Dropbox/Code/pi-web-improvement (overlays/dictate).
set -euo pipefail
cd "$(dirname "$0")/.."

PI=~/.pi/agent

cp pi-agent/dictate-server.py                "$PI/bin/dictate-server.py"
cp pi-agent/dictate-menubar.py               "$PI/bin/dictate-menubar.py"
cp pi-agent/audio_devices.py                 "$PI/bin/audio_devices.py"
cp pi-agent/dictate-webview.ts               "$PI/extensions/dictate-webview.ts"
cp pi-agent/com.roman.dictate-server.plist   ~/Library/LaunchAgents/com.roman.dictate-server.plist
cp pi-agent/com.roman.dictate-menubar.plist  ~/Library/LaunchAgents/com.roman.dictate-menubar.plist

launchctl kickstart -k gui/$(id -u)/com.roman.dictate-server
launchctl kickstart -k gui/$(id -u)/com.roman.dictate-menubar
echo "deployed. dictate-server restarting (health: http://127.0.0.1:31046/health)"
echo "running pi sessions need /reload (or a new session) for extension changes."
