#!/usr/bin/env python3
from __future__ import annotations

import json
import os
import sys

import gi

gi.require_version("Gtk", "4.0")
gi.require_version("WebKit", "6.0")
from gi.repository import Gio, Gtk, WebKit


class AetherLabApp(Gtk.Application):
    """Ultra-lightweight GTK4 + WebKitGTK 6.0 native desktop shell for AetherLab."""

    def __init__(self, url: str = "http://127.0.0.1:9090/studio") -> None:
        super().__init__(application_id="dev.iroha.AetherLab", flags=Gio.ApplicationFlags.FLAGS_NONE)
        self.url = url
        self.win: Gtk.ApplicationWindow | None = None
        self.webview: WebKit.WebView | None = None

    def do_activate(self) -> None:
        if self.win is not None:
            self.win.present()
            return

        ucm = WebKit.UserContentManager()
        ucm.register_script_message_handler("aetherlab")
        ucm.connect("script-message-received::aetherlab", self._on_js_message)

        webview = WebKit.WebView(user_content_manager=ucm)
        settings = webview.get_settings()
        settings.set_enable_developer_extras(os.getenv("AETHERLAB_DEVTOOLS") == "1")
        settings.set_hardware_acceleration_policy(WebKit.HardwareAccelerationPolicy.ALWAYS)
        webview.load_uri(self.url)

        win = Gtk.ApplicationWindow(application=self)
        win.set_title("AetherLab — 悬浮流光工作台")
        win.set_default_size(1380, 920)
        win.set_child(webview)
        win.present()

        self.win = win
        self.webview = webview

    def _on_js_message(self, _ucm: WebKit.UserContentManager, result: object) -> None:
        if self.win is None or self.webview is None:
            return
        try:
            raw = result.to_string() if hasattr(result, "to_string") else str(result)
            msg = json.loads(raw)
        except Exception:
            return

        if msg.get("type") == "pick_dir":
            target = str(msg.get("target") or "np-ds")
            dlg = Gtk.FileDialog(title="选择角色数据集目录")
            dlg.select_folder(self.win, None, self._on_folder_chosen, target)

    def _on_folder_chosen(self, dlg: Gtk.FileDialog, res: Gio.AsyncResult, target: str) -> None:
        if self.webview is None:
            return
        try:
            folder = dlg.select_folder_finish(res)
            path = folder.get_path() if folder else ""
            if path:
                js = f"window.__aetherlabSetDir({json.dumps(target)}, {json.dumps(path)});"
                self.webview.evaluate_javascript(js, -1, None, None, None)
        except Exception:
            pass


def main() -> int:
    url = os.getenv("AETHERLAB_URL", "http://127.0.0.1:9090/studio")
    app = AetherLabApp(url=url)
    return app.run(sys.argv)


if __name__ == "__main__":
    raise SystemExit(main())
