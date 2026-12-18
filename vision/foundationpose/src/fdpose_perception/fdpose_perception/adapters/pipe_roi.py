"""User-prompted SAM2 pipe segmentation; no charger-specific detector."""

import numpy as np


def choose_roi(bgr, read_bgr=None):
    import tkinter as tk
    from PIL import Image, ImageTk

    height, width = bgr.shape[:2]
    window = tk.Tk()
    window.title("Pipe: drag a tight box around ONE pipe; Enter accepts; Esc cancels")
    scale = min(1.0, 1100 / width, 750 / height)
    image = Image.fromarray(bgr[:, :, ::-1]).resize((round(width * scale), round(height * scale)))
    photo = ImageTk.PhotoImage(image)
    canvas = tk.Canvas(window, width=image.width, height=image.height)
    canvas.pack()
    image_item = canvas.create_image(0, 0, anchor="nw", image=photo)
    state = {}
    result = []

    def press(event):
        state["start"] = (event.x, event.y)
        if "rect" in state:
            canvas.delete(state["rect"])
        state["rect"] = canvas.create_rectangle(
            event.x, event.y, event.x, event.y, outline="yellow", width=2
        )

    def move(event):
        if "start" in state:
            x, y = state["start"]
            canvas.coords(state["rect"], x, y, event.x, event.y)

    def accept(event=None):
        if "rect" not in state:
            return
        x0, y0, x1, y1 = canvas.coords(state["rect"])
        x0, x1 = sorted((x0 / image.width, x1 / image.width))
        y0, y1 = sorted((y0 / image.height, y1 / image.height))
        box = np.clip([x0, y0, x1, y1], 0, 1)
        if (box[2] - box[0]) * width >= 10 and (box[3] - box[1]) * height >= 10:
            result.extend(box.tolist())
            window.destroy()

    canvas.bind("<ButtonPress-1>", press)
    canvas.bind("<B1-Motion>", move)
    window.bind("<Return>", accept)
    window.bind("<Escape>", lambda _: window.destroy())

    def refresh():
        nonlocal photo
        if read_bgr is not None:
            frame = read_bgr()
            latest = Image.fromarray(frame[:, :, ::-1]).resize((image.width, image.height))
            photo = ImageTk.PhotoImage(latest)
            canvas.itemconfigure(image_item, image=photo)
            window.after(100, refresh)

    if read_bgr is not None:
        window.after(100, refresh)
    window.mainloop()
    if not result:
        raise KeyboardInterrupt("Pipe selection cancelled")
    return result


class PipeRoiDetector:
    def __init__(self, segmenter, roi):
        self.segmenter = segmenter
        self.roi = roi

    def predict(self, bgr, confidence=0.50):
        if self.roi is None:
            self.roi = choose_roi(bgr)
        h, w = bgr.shape[:2]
        box = np.array(self.roi) * [w, h, w, h]
        mask, score = self.segmenter.segment_box(np.ascontiguousarray(bgr[:, :, ::-1]), box)
        if score < confidence or np.count_nonzero(mask) < 128:
            return None
        ys, xs = np.nonzero(mask)
        mask_box = np.array([xs.min(), ys.min(), xs.max() + 1, ys.max() + 1], dtype=float)
        return mask_box, float(score), mask
