"""Full-resolution desktop view of FoundationPose inference frames."""

import multiprocessing as mp
from queue import Empty, Full
import time

import cv2


class _TkView:
    """One tkinter window showing a single image; callers choose caption or title."""

    def __init__(self, title, *, waiting=None):
        import tkinter as tk
        from PIL import Image, ImageTk

        self.root = tk.Tk()
        self.root.title(title)
        self.label = (
            tk.Label(self.root, text=waiting, compound="top")
            if waiting is not None
            else tk.Label(self.root)
        )
        self.label.pack()
        self._Image = Image
        self._PhotoImage = ImageTk.PhotoImage
        self.photo = None

    def bind_stop(self, callback):
        self.root.protocol("WM_DELETE_WINDOW", callback)
        for key in ("<Escape>", "<q>", "<Q>"):
            self.root.bind(key, lambda _: callback())

    def show(self, rgb, *, caption=None, title=None):
        if title is not None:
            self.root.title(title)
        self.photo = self._PhotoImage(self._Image.fromarray(rgb))
        self.label.configure(image=self.photo)
        if caption is not None:
            self.label.configure(text=caption)

    def destroy(self):
        self.root.destroy()


def _read_selection(selection):
    if selection is not None:
        with selection.get_lock():
            return tuple(selection[:])
    return None


def _set_selection(selection, class_id):
    with selection.get_lock():
        if selection[1] == class_id:
            return False
        selection[:] = (selection[0] + 1, class_id)
        return True


def _display(title, updates, stopped, stats, selection, names):
    view = _TkView(f"FoundationPose | {title}", waiting="Waiting for pose")
    view.bind_stop(stopped.set)
    if selection is not None:
        from tkinter import ttk

        row = ttk.Frame(view.root, padding=(8, 6))
        row.pack(side="top", fill="x", before=view.label)
        ttk.Label(row, text="管件类别 / Pipe type").pack(side="left", padx=(0, 8))
        selector = ttk.Combobox(row, state="readonly", values=names, width=23)
        selector.current(_read_selection(selection)[1])
        selector.pack(side="left")
        ttk.Label(row, text="黄色：YOLO 2D 框    彩色轴：FoundationPose").pack(side="left", padx=12)

        def on_select(_event):
            if selector.current() >= 0 and _set_selection(selection, selector.current()):
                view.label.configure(image="", text=f"{selector.get()} | 切换模型并重新注册…")
                view.photo = None

        selector.bind("<<ComboboxSelected>>", on_select)
    first = None
    try:
        while not stopped.is_set():
            view.root.update()
            try:
                target, status, rgb = updates.get(timeout=0.02)
            except Empty:
                continue
            if target != _read_selection(selection):
                continue  # A queued frame belongs to the previous target.
            view.show(rgb, caption=status)
            now = time.monotonic()
            if first is None:
                first = now
            with stats.get_lock():
                stats[0] += 1
                stats[1] = now - first
    finally:
        view.destroy()


class GeminiPreview:
    def __init__(self, title, *, names=(), initial_class=0):
        ctx = mp.get_context("spawn")  # Do not fork the initialized CUDA runtime.
        self.updates = ctx.Queue(maxsize=1)
        self.stop = ctx.Event()
        self.stats = ctx.Array("d", 2)
        self.selection = ctx.Array("q", [0, initial_class]) if names else None
        self.process = ctx.Process(
            target=_display,
            daemon=True,
            args=(title, self.updates, self.stop, self.stats, self.selection, names),
        )
        self.process.start()
        self.source = None

    @property
    def closed(self):
        if self.process.exitcode not in (None, 0):
            raise RuntimeError(f"Gemini preview exited with status {self.process.exitcode}")
        return self.stop.is_set()

    def selected(self):
        return _read_selection(self.selection)

    def present(self, bgr, status, *, target=None):
        if self.closed or target != self.selected():
            return False
        number, timestamp = self.source
        caption = f"{status}\nSource frame {number} | ROS {timestamp / 1000:.3f} s"
        try:
            self.updates.put_nowait((target, caption, cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)))
        except Full:
            pass  # Never block inference on a busy display.
        return True

    def measurements(self):
        with self.stats.get_lock():
            count, seconds = self.stats[:]
        return {
            "preview_frames": int(count),
            "preview_duration_s": seconds,
            "preview_fps": (count - 1) / seconds if seconds > 0 else None,
        }

    def close(self):
        self.stop.set()
        self.process.join(timeout=3)
        if self.process.is_alive():
            self.process.terminate()
            self.process.join()
        self.updates.cancel_join_thread()
        self.updates.close()


class PreviewWindow:
    """Show FoundationPose overlays on the Jetson desktop."""

    def __init__(self, camera_name):
        self.title = f"FoundationPose | {camera_name}"
        self.view = _TkView(self.title)
        self.view.bind_stop(self.request_close)
        self.closed = False

    def request_close(self, _event=None):
        self.closed = True

    def present(self, bgr, status):
        self.view.show(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), title=f"{self.title} | {status}")
        self.view.root.update()
        return not self.closed

    def close(self):
        self.view.destroy()


def make_preview(camera_name, *, show, spawned, names=(), initial_class=0):
    """Return (live_preview, preview); only the spawned view reports measurements."""
    if not show:
        return None, None
    if spawned:
        view = GeminiPreview(camera_name, names=names, initial_class=initial_class)
        return view, view
    return None, PreviewWindow(camera_name)
