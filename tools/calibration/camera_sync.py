"""Manually align two local recordings and save an immutable sync anchor."""

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import tkinter as tk
from tkinter import messagebox, ttk

import cv2
from PIL import Image, ImageTk


class CameraPanel:
    def __init__(self, parent, path, name, on_change, width):
        self.path = path
        self.name = name
        self.on_change = on_change
        self.width = width
        self.capture = cv2.VideoCapture(str(path))
        if not self.capture.isOpened():
            raise RuntimeError(f"Video açılamadı: {path}")
        self.total = int(self.capture.get(cv2.CAP_PROP_FRAME_COUNT))
        self.index = None
        self.timestamp = None
        self.frame = None
        self.zoom = 1
        self.center = (0.5, 0.5)
        self.widget = ttk.Frame(parent, padding=8)
        self.title = tk.StringVar()
        ttk.Label(self.widget, textvariable=self.title, font=("TkDefaultFont", 12, "bold")).pack(anchor="w")
        self.preview = tk.Label(self.widget, background="#15191d", borderwidth=0)
        self.preview.pack(pady=8)
        self.preview.bind("<Button-1>", self.focus)
        controls = ttk.Frame(self.widget)
        controls.pack()
        for delta in (-25, -5, -1, 1, 5, 25):
            ttk.Button(controls, text=f"{delta:+d}", width=5,
                       command=lambda n=delta: self.step(n)).pack(side="left")
        ttk.Button(controls, text="Yakınlaştır", command=self.toggle_zoom).pack(side="left", padx=8)
        jump = ttk.Frame(self.widget)
        jump.pack(pady=8)
        ttk.Label(jump, text="Saniye").pack(side="left")
        self.entry = ttk.Entry(jump, width=12)
        self.entry.pack(side="left", padx=6)
        self.entry.bind("<Return>", lambda _: self.jump())
        ttk.Button(jump, text="Git", command=self.jump).pack(side="left")

    def jump(self):
        try:
            seconds = float(self.entry.get().replace(",", "."))
            if not 0 <= seconds < float("inf"):
                raise ValueError
            self.seek_seconds(seconds)
        except (ValueError, RuntimeError) as error:
            messagebox.showerror(self.name, str(error) or "Geçerli bir saniye gir.")

    def seek_seconds(self, seconds):
        if not self.capture.set(cv2.CAP_PROP_POS_MSEC, 1000 * seconds):
            raise RuntimeError("Zamana gidilemedi")
        self.read()

    def step(self, delta):
        target = max(0, min(self.total - 1, self.index + delta))
        if target == self.index:
            return
        try:
            if target != self.index + 1:
                if not self.capture.set(cv2.CAP_PROP_POS_FRAMES, target):
                    raise RuntimeError("Kareye gidilemedi")
            self.read(expected_index=target)
        except RuntimeError as error:
            messagebox.showerror(self.name, str(error))

    def read(self, expected_index=None):
        ok, frame = self.capture.read()
        if not ok:
            self.index = None
            self.on_change()
            raise RuntimeError("Kare okunamadı")
        index = int(self.capture.get(cv2.CAP_PROP_POS_FRAMES)) - 1
        timestamp = self.capture.get(cv2.CAP_PROP_POS_MSEC) / 1000
        if expected_index is not None and index != expected_index:
            self.index = None
            self.on_change()
            raise RuntimeError(f"Beklenen kare {expected_index}, okunan kare {index}")
        self.frame, self.index, self.timestamp = frame, index, timestamp
        self.title.set(f"{self.name}  ·  Kare {index}  ·  {timestamp:.6f} s")
        self.draw()
        self.on_change()

    def focus(self, event):
        if self.zoom != 1:
            return
        self.center = (event.x / self.preview.winfo_width(), event.y / self.preview.winfo_height())
        self.zoom = 2
        self.draw()

    def toggle_zoom(self):
        self.zoom = 1 if self.zoom == 2 else 2
        self.draw()

    def draw(self):
        image = self.frame
        h, w = image.shape[:2]
        if self.zoom == 2:
            x = min(max(0, int(self.center[0] * w - w / 4)), w // 2)
            y = min(max(0, int(self.center[1] * h - h / 4)), h // 2)
            image = image[y:y+h//2, x:x+w//2]
        image = cv2.resize(image, (self.width, round(self.width * h / w)), interpolation=cv2.INTER_AREA)
        self.photo = ImageTk.PhotoImage(Image.fromarray(cv2.cvtColor(image, cv2.COLOR_BGR2RGB)))
        self.preview.configure(image=self.photo)

    def anchor(self):
        h, w = self.frame.shape[:2]
        stat = self.path.stat()
        return dict(source=str(self.path), source_size_bytes=stat.st_size,
                    source_mtime_ns=stat.st_mtime_ns, frame_index=self.index,
                    timestamp_s=self.timestamp, dimensions_px=[w, h])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--start", type=float, default=1500.7)
    parser.add_argument("--source", type=Path, default=Path("data/input_videos/legacy_4k"))
    parser.add_argument("--lock", type=Path, default=Path("assets/calibration/legacy_reference/camera_sync_lock.json"))
    args = parser.parse_args()
    root = tk.Tk()
    root.title("Soccer Analyzer · Kamera senkronu")
    panels = []
    status = tk.StringVar()
    lock_status = tk.StringVar(value=f"Kayıt hedefi  {args.lock}")
    layout = ttk.Frame(root)
    layout.pack(padx=8, pady=8)

    def refresh():
        valid = len(panels) == 2 and all(panel.index is not None for panel in panels)
        lock_button.configure(state="normal" if valid else "disabled")
        if valid:
            delta = panels[1].timestamp - panels[0].timestamp
            status.set(f"Cam 2 − Cam 1  {1000 * delta:+.3f} ms")

    def lock():
        a, b = (panel.anchor() for panel in panels)
        offset = a["timestamp_s"] - b["timestamp_s"]
        if not messagebox.askyesno("Senkronu kilitle",
                                   f"Cam 1 kare {a['frame_index']} ve Cam 2 kare {b['frame_index']} kilitlensin mi?"):
            return
        data = dict(schema="soccer_analyzer_camera_sync_v1",
                    saved_utc=datetime.now(timezone.utc).isoformat(), reference_camera="cam1",
                    anchors={"cam1": a, "cam2": b}, cam2_to_cam1_offset_s=offset,
                    convention="cam2 timestamp on cam1 timeline = cam2 native timestamp + offset")
        try:
            with args.lock.open("x", encoding="utf-8") as stream:
                stream.write(json.dumps(data, indent=2) + "\n")
        except OSError as error:
            messagebox.showerror("Kayıt başarısız", str(error))
            return
        lock_status.set(f"Kilit kaydedildi  {args.lock}")
        lock_button.configure(state="disabled")
        messagebox.showinfo("Senkron kilitlendi", f"Cam 2 zamanına {1000 * offset:+.3f} ms eklenir.")

    ttk.Label(root, textvariable=status).pack(pady=4)
    lock_button = ttk.Button(root, text="Bu iki kareyi eşle ve kilitle", command=lock, state="disabled")
    lock_button.pack(pady=4)
    ttk.Label(root, textvariable=lock_status).pack(pady=4)
    ttk.Label(root, text="A / D  Cam 1 ±1 kare     J / L  Cam 2 ±1 kare     Görüntüye tıkla  2×").pack(pady=8)
    width = min(900, max(400, (root.winfo_screenwidth() - 60) // 2))
    for column, name in enumerate(("cam1", "cam2")):
        panel = CameraPanel(layout, args.source / f"full_match_{name}.mp4", name.upper(), refresh, width)
        panels.append(panel)
        panel.widget.grid(row=0, column=column)
        panel.entry.insert(0, str(args.start))
        panel.seek_seconds(args.start)
    for key, camera, delta in (("a", 0, -1), ("d", 0, 1), ("j", 1, -1), ("l", 1, 1)):
        def step(event, index=camera, amount=delta):
            if not isinstance(event.widget, ttk.Entry):
                panels[index].step(amount)
        root.bind(f"<KeyPress-{key}>", step)
    if args.lock.is_file():
        lock_status.set(f"Mevcut kilit  {args.lock}")
    print("Kamera senkron uygulaması hazır", flush=True)
    try:
        root.mainloop()
    finally:
        for panel in panels:
            panel.capture.release()


if __name__ == "__main__":
    main()
