"""非阻塞键盘控制：space/回车/g 切换抓握，q 退出（需要交互终端）。"""

from __future__ import annotations

import sys
import threading


class KeyboardController:
    """非阻塞读取单键：space/回车/g 切换抓握 g，q 退出。需要交互终端（TTY）。"""

    def __init__(self) -> None:
        if not sys.stdin.isatty():
            raise RuntimeError(
                "闭环模式需要交互终端（TTY）来键盘切换 g；请在终端里运行，或改用 --dry-run。"
            )
        self._grasp = 0  # 初始张开
        self._quit = False
        self._stop_flag = threading.Event()
        self._thread: threading.Thread | None = None
        self._fd = sys.stdin.fileno()
        self._old_attrs = None

    @property
    def grasp(self) -> int:
        """当前抓握使能 g（0=张开，1=抓握）。"""
        return self._grasp

    @property
    def quit(self) -> bool:
        """是否请求退出。"""
        return self._quit

    def start(self) -> None:
        """切到 cbreak 模式并启动读键线程（保留 Ctrl+C 信号）。"""
        import termios
        import tty

        self._old_attrs = termios.tcgetattr(self._fd)
        tty.setcbreak(self._fd)
        self._thread = threading.Thread(target=self._run, name="Key-Reader", daemon=True)
        self._thread.start()

    def _run(self) -> None:
        import select

        while not self._stop_flag.is_set():
            ready, _, _ = select.select([self._fd], [], [], 0.05)
            if not ready:
                continue
            try:
                ch = sys.stdin.read(1)
            except (OSError, ValueError):
                break
            if ch in (" ", "\r", "\n", "g", "G"):
                self._grasp = 1 - self._grasp
            elif ch in ("q", "Q"):
                self._quit = True
                return

    def stop(self) -> None:
        """停止读键线程并恢复终端属性。"""
        self._stop_flag.set()
        if self._thread is not None:
            self._thread.join(timeout=1.0)
            self._thread = None
        if self._old_attrs is not None:
            import termios

            try:
                termios.tcsetattr(self._fd, termios.TCSADRAIN, self._old_attrs)
            except termios.error:
                pass
            self._old_attrs = None
