#!/usr/bin/env python3.12
"""桌面主 UI 启动入口（M1B ~ M5 共享 FrameHub 常驻画面与侧边栏状态框架）。

用法：
    python run_ui.py
    python run_ui.py --no-takeover
    python run_ui.py --allow-bot-control
    python run_ui.py --file assets/sample.png --dryrun
"""
from __future__ import annotations

import os
import shutil
import subprocess
import sys

def _ensure_runtime_python() -> None:
    try:
        import cv2  # noqa: F401
        import numpy  # noqa: F401
        return
    except ImportError:
        if os.name == "nt" and not os.environ.get("_MDXFF_REEXEC"):
            py_exe = shutil.which("py")
            if py_exe:
                env = dict(os.environ)
                env["_MDXFF_REEXEC"] = "1"
                rc = subprocess.call([py_exe, "-3.12", "-X", "utf8", os.path.abspath(__file__), *sys.argv[1:]], env=env)
                raise SystemExit(rc)
        raise


_ensure_runtime_python()

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from run_passthrough import run_desktop_app


def main() -> int:
    try:
        return run_desktop_app(window_title="MapleBot Desktop UI")
    finally:
        # 底层 run_desktop_app 与 MainWindow.run() 内已通过 try/finally 执行 release_all 兜底
        pass


if __name__ == "__main__":
    raise SystemExit(main())
