# Denial Compositor Setup for IrohaDesk

## 1. Verified Display & Screencopy Status
- Primary output (`denialctl --json outputs`): `DP-2` (`2560x1440 @ 200Hz`, scale `1.0`).
- `grim` (`wlr-screencopy`) verified working on `WAYLAND_DISPLAY=wayland-1`.
- `denialctl` currently exposes `status`, `outputs`, `color`, `ui` (no active window-list subcommand yet), so `daemon/` uses `lswt` (`wlr-foreign-toplevel`) with `POST /workspace` manual override as fallback.

## 2. Avatar Window Positioning (`320x420` Bottom-Right)
- Launch `avatar-godot` via `./scripts/start-avatar.sh` (`--display-driver wayland`).
- Set the `IrohaDesk` window to **Floating** in Denial and anchor it to the bottom-right corner (`x = 2240, y = 1020`, size `320x420`).
- Because `IrohaController.gd` dynamically updates `DisplayServer.window_set_mouse_passthrough(polygon)`:
  - In `DOCKED` state, only a `20px` right-edge strip captures clicks; the rest of the `320x420` window passes mouse events directly to underlying apps.
  - In `SLEEP` state (`./scripts/hibernate.sh`), rendering drops to `2 FPS` with `AvatarPivot.visible = false`.

## 3. Global Hardware Kill-Switch Shortcut
Add the following entry to `~/.config/denial/shortcuts.json` (back up the file first) to bind `Super+Escape` to the Computer Use emergency stop script:

```json
{
  "shortcut": "Super+Escape",
  "target": {
    "type": "command",
    "command": "/home/lin/data/workspace/Monorepo/scripts/emergency-stop.sh"
  }
}
```

To resume after an emergency stop:
```bash
./scripts/emergency-stop.sh --resume
```
