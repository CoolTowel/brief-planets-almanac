"""Tk label editor: raster preview with movable typographic label overlays."""
from datetime import datetime
from pathlib import Path
from queue import Empty, Queue
from threading import Thread
from uuid import uuid4

import numpy as np

from .label_layout import load_layout, project_fraction, save_layout, validate_positions


def prepare_preview(run_dir):
    """Load a verified dataset and build a 120-dpi preview off the UI thread.

    Returns dataset, figure, lettering artist and a PIL background image.
    Uses the normal plot pipeline; errors propagate to the GUI. No files change.
    """
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure
    from PIL import Image
    from .dataset import load_dataset
    from .render import RenderOptions, _AlmanacPlot, _validate_render_dataset

    dataset = load_dataset(run_dir)
    _validate_render_dataset(dataset)
    figure = Figure(figsize=(15, 15), dpi=120)
    canvas = FigureCanvasAgg(figure)
    plot = _AlmanacPlot(dataset, RenderOptions(dpi=120))
    plot.draw(figure)
    lettering = plot.lettering
    lettering.hide_editable = True
    canvas.draw()
    background = Image.fromarray(np.asarray(canvas.buffer_rgba()).copy()).convert("RGB")
    return dataset, figure, lettering, background


def glyph_tile(glyphs, renderer, dpi):
    """Render event glyphs to a cropped transparent PIL tile plus pixel bounds.

    Coordinates use Matplotlib's bottom-left pixel origin. This reuses glyph
    fonts, baseline anchors and rotations; it does not change chart geometry.
    """
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure
    from matplotlib.text import Text
    from matplotlib.transforms import Bbox, IdentityTransform
    from PIL import Image

    bounds = Bbox.union([g.get_window_extent(renderer) for g in glyphs]).padded(2)
    x0, y0 = np.floor(bounds.p0).astype(int)
    x1, y1 = np.ceil(bounds.p1).astype(int)
    figure = Figure(figsize=((x1 - x0) / dpi, (y1 - y0) / dpi), dpi=dpi)
    figure.patch.set_alpha(0)
    canvas = FigureCanvasAgg(figure)
    for source in glyphs:
        x, y = source.get_position()
        glyph = Text(x - x0, y - y0, source.get_text(),
                     fontproperties=source.get_fontproperties(), color=source.get_color(),
                     rotation=source.get_rotation(), rotation_mode="anchor",
                     ha=source.get_ha(), va=source.get_va(), transform=IdentityTransform())
        figure.add_artist(glyph)
    canvas.draw()
    tile = Image.fromarray(np.asarray(canvas.buffer_rgba()).copy())
    figure.clear()
    return tile, (int(x0), int(y0), int(x1), int(y1))


class LabelEditorWindow:
    """Edit a single verified dataset, with per-label undo and portable layouts."""

    def __init__(self, root, run_dir=None):
        import tkinter as tk
        from tkinter import ttk

        self.root = root
        self.messages = Queue()
        self.busy = False
        self.dataset = None
        self.figure = None
        self.layout_path = None
        self.positions = {}
        self.saved_positions = {}
        self.initial_positions = {}
        self.records = {}
        self.tiles = {}
        self.images = {}
        self.items = {}
        self.undo_stack = []
        self.redo_stack = []
        self.selected = None
        self.drag = None
        self.zoom = tk.StringVar(value="60%")
        self.status = tk.StringVar(value="打开数据目录后，选择并拖动标签；也可从左侧列表选择。")
        self.heading = tk.StringVar(value="尚未打开年历")
        root.title("年历 · 标签位置编辑")
        root.geometry("1200x860")
        root.minsize(960, 640)
        bar = ttk.Frame(root, padding=8)
        bar.pack(fill="x")
        self.buttons = []
        for title, command in (("打开数据目录", self.open_dataset),
                               ("读取排版", self.open_layout), ("保存排版", self.save),
                               ("导出 PNG / PDF", self.export), ("撤销", self.undo),
                               ("重做", self.redo), ("恢复选中", self.reset_selected),
                               ("恢复全部", self.reset_all)):
            button = ttk.Button(bar, text=title, command=command)
            button.pack(side="left", padx=2)
            self.buttons.append(button)
        ttk.Label(bar, text="缩放").pack(side="left", padx=(10, 2))
        zoom = ttk.Combobox(bar, textvariable=self.zoom, values=("40%", "60%", "80%", "100%", "150%", "200%"),
                            width=6, state="readonly")
        zoom.pack(side="left")
        zoom.bind("<<ComboboxSelected>>", lambda event: self.refresh_canvas())
        ttk.Label(root, textvariable=self.heading, padding=(10, 4)).pack(anchor="w")
        body = ttk.Frame(root)
        body.pack(fill="both", expand=True)
        sidebar = ttk.Frame(body, padding=(8, 4))
        sidebar.pack(side="left", fill="y")
        ttk.Label(sidebar, text="可调整标签").pack(anchor="w", pady=(0, 5))
        self.listbox = tk.Listbox(sidebar, width=25, exportselection=False)
        self.listbox.pack(fill="both", expand=True)
        self.listbox.bind("<<ListboxSelect>>", self.select_list)
        ttk.Label(sidebar, text="拖动：沿原曲线移动\n滚轮：上下浏览\nShift＋滚轮：左右浏览\nCtrl＋Z / Y：撤销 / 重做\n\n手动位置优先；请检查重叠。",
                  justify="left").pack(anchor="w", pady=10)
        viewport = ttk.Frame(body)
        viewport.pack(fill="both", expand=True)
        self.canvas = tk.Canvas(viewport, background="#d9dde2", highlightthickness=0)
        horizontal = ttk.Scrollbar(viewport, orient="horizontal", command=self.canvas.xview)
        vertical = ttk.Scrollbar(viewport, orient="vertical", command=self.canvas.yview)
        self.canvas.configure(xscrollcommand=horizontal.set, yscrollcommand=vertical.set)
        self.canvas.grid(row=0, column=0, sticky="nsew")
        vertical.grid(row=0, column=1, sticky="ns")
        horizontal.grid(row=1, column=0, sticky="ew")
        viewport.rowconfigure(0, weight=1)
        viewport.columnconfigure(0, weight=1)
        self.canvas.bind("<ButtonPress-1>", self.press)
        self.canvas.bind("<B1-Motion>", self.motion)
        self.canvas.bind("<ButtonRelease-1>", self.release)
        self.canvas.bind("<MouseWheel>", self.wheel)
        self.canvas.bind("<Shift-MouseWheel>", lambda event: self.wheel(event, horizontal=True))
        root.bind("<Control-z>", lambda event: self.undo())
        root.bind("<Control-y>", lambda event: self.redo())
        root.bind("<Control-s>", lambda event: self.save())
        ttk.Label(root, textvariable=self.status, padding=8, wraplength=1100).pack(fill="x")
        root.protocol("WM_DELETE_WINDOW", self.close)
        root.after(100, self.poll)
        self.set_busy(False)
        if run_dir is not None:
            root.after(150, lambda: self.load_dataset(run_dir))

    def set_busy(self, value):
        self.busy = value
        for index, button in enumerate(self.buttons):
            button.state(["disabled"] if value or (index > 0 and self.dataset is None) else ["!disabled"])

    def launch_job(self, kind, function):
        self.set_busy(True)

        def worker():
            try:
                self.messages.put((kind, function()))
            except Exception as exc:
                self.messages.put(("error", str(exc)))

        Thread(target=worker, daemon=True).start()

    def poll(self):
        from tkinter import messagebox

        try:
            while True:
                kind, value = self.messages.get_nowait()
                self.set_busy(False)
                if kind == "error":
                    self.status.set("操作失败：" + value)
                    messagebox.showerror("无法完成", value, parent=self.root)
                elif kind == "preview":
                    if self.figure is not None:
                        self.figure.clear()
                    self.dataset, self.figure, self.lettering, self.background = value
                    self.records = self.lettering.editable_labels.copy()
                    self.specs = {s.label_id: s for s in self.lettering.labels if s.label_id is not None}
                    self.positions = {key: value["fraction"] for key, value in self.records.items()}
                    self.initial_positions = self.positions.copy()
                    self.saved_positions = self.positions.copy()
                    self.layout_path = None
                    self.undo_stack.clear()
                    self.redo_stack.clear()
                    self.selected = None
                    self.tiles = {key: glyph_tile(r["glyphs"], self.figure.canvas.get_renderer(),
                                                   self.figure.dpi) for key, r in self.records.items()}
                    self.heading.set(f"{self.dataset.topo.year} 年 · {self.dataset.run_dir.name}")
                    self.update_list()
                    self.refresh_canvas()
                    self.set_busy(False)
                    self.status.set("预览就绪。拖动标签沿线移动，或放大后精调；保存排版可供下次继续编辑。")
                elif kind == "export":
                    self.status.set(f"已导出 PNG、PDF 和排版文件：{value}")
                    messagebox.showinfo("导出完成", str(value), parent=self.root)
        except Empty:
            pass
        self.root.after(100, self.poll)

    def discard_changes(self):
        from tkinter import messagebox

        if self.positions == self.saved_positions:
            return True
        answer = messagebox.askyesnocancel("尚未保存", "先保存当前标签排版吗？", parent=self.root)
        return self.save() if answer else answer is False

    def open_dataset(self):
        from tkinter import filedialog
        from .cli import PROJECT_ROOT

        if self.busy or not self.discard_changes():
            return
        directory = filedialog.askdirectory(title="选择包含 manifest.json 的数据目录",
                                            initialdir=PROJECT_ROOT / "data" / "runs", parent=self.root)
        if directory:
            self.load_dataset(directory)

    def load_dataset(self, directory):
        self.status.set("正在读取数据并生成预览，首次加载需要一些时间……")
        self.launch_job("preview", lambda: prepare_preview(directory))

    def update_list(self):
        self.keys = list(self.positions)
        self.listbox.delete(0, "end")
        for key in self.keys:
            spec = self.records[key]["spec"]
            segment, slot = key.split(":")[-2:]
            self.listbox.insert("end", f"{spec.text} · 第{int(segment)+1}段 / {int(slot)+1}")

    @property
    def scale(self):
        return float(self.zoom.get().rstrip("%")) / 100

    def refresh_canvas(self):
        from PIL import Image, ImageTk

        if self.dataset is None or self.busy:
            return
        xview, yview = self.canvas.xview()[0], self.canvas.yview()[0]
        self.canvas.delete("all")
        self.images.clear()
        self.items.clear()
        width, height = self.background.size
        size = (round(width * self.scale), round(height * self.scale))
        self.bg_image = ImageTk.PhotoImage(self.background.resize(size, Image.Resampling.LANCZOS))
        self.canvas.create_image(0, 0, image=self.bg_image, anchor="nw")
        self.canvas.configure(scrollregion=(0, 0, *size))
        for key in self.positions:
            self.update_tile(key)
        self.canvas.xview_moveto(xview)
        self.canvas.yview_moveto(yview)
        self.highlight()

    def update_tile(self, key):
        from PIL import Image, ImageTk

        tile, (x0, y0, x1, y1) = self.tiles[key]
        size = (max(1, round(tile.width * self.scale)), max(1, round(tile.height * self.scale)))
        self.images[key] = ImageTk.PhotoImage(tile.resize(size, Image.Resampling.LANCZOS))
        position = (x0 * self.scale, (self.background.height - y1) * self.scale)
        if key in self.items:
            self.canvas.coords(self.items[key], *position)
            self.canvas.itemconfigure(self.items[key], image=self.images[key])
        else:
            self.items[key] = self.canvas.create_image(*position, image=self.images[key], anchor="nw")

    def highlight(self):
        self.canvas.delete("selection")
        if self.selected in self.tiles:
            x0, y0, x1, y1 = self.tiles[self.selected][1]
            height = self.background.height
            self.canvas.create_rectangle(x0 * self.scale, (height-y1) * self.scale,
                                         x1 * self.scale, (height-y0) * self.scale,
                                         outline="#f39b16", width=2, dash=(4, 3), tags="selection")

    def select_list(self, event=None):
        if self.busy or not self.listbox.curselection():
            return
        self.selected = self.keys[self.listbox.curselection()[0]]
        self.highlight()
        x0, y0, x1, y1 = self.tiles[self.selected][1]
        width, height = self.background.size
        self.canvas.xview_moveto(max(0, (x0+x1)/2/width - self.canvas.winfo_width()/2/(width*self.scale)))
        self.canvas.yview_moveto(max(0, 1-(y0+y1)/2/height - self.canvas.winfo_height()/2/(height*self.scale)))

    def mouse_position(self, event):
        return np.array([self.canvas.canvasx(event.x) / self.scale,
                         self.background.height - self.canvas.canvasy(event.y) / self.scale])

    def press(self, event):
        if self.busy or self.dataset is None:
            return
        position = self.mouse_position(event)
        keys = list(self.records)
        if self.selected in keys:
            keys.remove(self.selected)
            keys.append(self.selected)
        for key in reversed(keys):
            record = self.records[key]
            if any(box.padded(4).contains(*position) for box in record["boxes"]):
                self.selected = key
                self.listbox.selection_clear(0, "end")
                self.listbox.selection_set(self.keys.index(key))
                self.listbox.see(self.keys.index(key))
                points = self.lettering.axes.transData.transform(record["spec"].points)
                self.drag = (key, self.positions.copy(), project_fraction(points, position))
                self.canvas.grab_set()
                self.highlight()
                return

    def make_record(self, key, fraction):
        """Build glyph geometry at a canonical [0,1] fraction; reject end overflow."""
        spec = self.specs[key.rsplit(":", 1)[0]]
        points = self.lettering.axes.transData.transform(spec.points)
        length = np.linalg.norm(np.diff(points, axis=0), axis=1).sum()
        offset = spec.normal_offset
        if offset is None:
            offset = 0 if spec.vertical else 2.2
        renderer = self.figure.canvas.get_renderer()
        glyphs = self.lettering._glyphs(renderer, spec, points, fraction * length, offset)
        if not glyphs:
            raise ValueError(f"{spec.text} 距曲线端点太近，无法放下完整文字")
        return dict(spec=spec, fraction=fraction, glyphs=glyphs,
                    boxes=[g.get_window_extent(renderer) for g in glyphs])

    def motion(self, event):
        if self.busy or self.drag is None:
            return
        key, before, start_fraction = self.drag
        points = self.lettering.axes.transData.transform(self.records[key]["spec"].points)
        fraction = float(np.clip(before[key] + project_fraction(points, self.mouse_position(event))
                                 - start_fraction, 0, 1))
        try:
            record = self.make_record(key, fraction)
        except ValueError:
            # Find the closest fitting position without shortening the label.
            good, bad = self.positions[key], fraction
            for _ in range(12):
                middle = (good + bad) / 2
                try:
                    self.make_record(key, middle)
                    good = middle
                except ValueError:
                    bad = middle
            fraction = good
            record = self.make_record(key, fraction)
        self.positions[key] = fraction
        self.records[key] = record
        self.tiles[key] = glyph_tile(record["glyphs"], self.figure.canvas.get_renderer(), self.figure.dpi)
        self.update_tile(key)
        self.highlight()
        self.status.set(f"正在调整 {record['spec'].text}；松开鼠标确认。手动位置可覆盖自动避碰，请留意重叠。")

    def release(self, event):
        if self.drag is None:
            return
        self.motion(event)
        _, before, _ = self.drag
        self.drag = None
        self.canvas.grab_release()
        if before != self.positions:
            self.undo_stack.append(before)
            self.redo_stack.clear()
        self.status.set("标签位置已调整。可继续拖动、撤销，或保存排版并导出。")

    def apply_positions(self, positions):
        """Apply a validated full snapshot, raising ValueError for invalid labels."""
        validate_positions(positions, self.specs.values())
        records = {key: self.make_record(key, value) for key, value in positions.items()}
        self.positions = positions.copy()
        self.records = records
        self.tiles = {key: glyph_tile(r["glyphs"], self.figure.canvas.get_renderer(), self.figure.dpi)
                      for key, r in records.items()}
        self.update_list()
        self.refresh_canvas()

    def undo(self):
        if not self.busy and self.undo_stack:
            self.redo_stack.append(self.positions.copy())
            self.apply_positions(self.undo_stack.pop())

    def redo(self):
        if not self.busy and self.redo_stack:
            self.undo_stack.append(self.positions.copy())
            self.apply_positions(self.redo_stack.pop())

    def reset_selected(self):
        if self.busy or self.selected not in self.positions:
            return
        updated = self.positions.copy()
        if self.selected in self.initial_positions:
            updated[self.selected] = self.initial_positions[self.selected]
        else:
            updated.pop(self.selected)
        self.undo_stack.append(self.positions.copy())
        self.redo_stack.clear()
        self.apply_positions(updated)

    def reset_all(self):
        from tkinter import messagebox

        if self.busy or self.dataset is None:
            return
        if messagebox.askyesno("恢复自动排布", "恢复所有标签的自动位置？此操作可以撤销。", parent=self.root):
            self.undo_stack.append(self.positions.copy())
            self.redo_stack.clear()
            self.apply_positions(self.initial_positions)

    def wheel(self, event, horizontal=False):
        units = -int(event.delta / 120) if abs(event.delta) >= 120 else (-1 if event.delta > 0 else 1)
        (self.canvas.xview_scroll if horizontal else self.canvas.yview_scroll)(units * 3, "units")
        return "break"

    def save(self):
        """Ask for a JSON path and save the snapshot; return whether it succeeded."""
        from tkinter import filedialog, messagebox
        from .cli import PROJECT_ROOT

        if self.busy or self.dataset is None:
            return False
        path = filedialog.asksaveasfilename(title="保存标签排版", defaultextension=".json",
                                           filetypes=[("标签排版", "*.json")],
                                           initialdir=self.layout_path.parent if self.layout_path else PROJECT_ROOT / "output",
                                           initialfile=self.layout_path.name if self.layout_path else f"labels-{self.dataset.topo.year}.json",
                                           parent=self.root)
        if not path:
            return False
        try:
            save_layout(path, self.dataset, self.positions)
        except (OSError, ValueError) as exc:
            messagebox.showerror("保存失败", str(exc), parent=self.root)
            return False
        self.layout_path = Path(path)
        self.saved_positions = self.positions.copy()
        self.status.set(f"排版已保存：{path}")
        return True

    def open_layout(self):
        """Load a matching dataset's saved layout after resolving unsaved edits."""
        from tkinter import filedialog, messagebox

        if self.busy or self.dataset is None or not self.discard_changes():
            return
        path = filedialog.askopenfilename(title="读取标签排版", filetypes=[("标签排版", "*.json")], parent=self.root)
        if path:
            try:
                positions = load_layout(path, self.dataset)
                self.apply_positions(positions)
            except (OSError, ValueError) as exc:
                messagebox.showerror("无法读取排版", str(exc), parent=self.root)
                return
            self.saved_positions = positions.copy()
            self.layout_path = Path(path)
            self.undo_stack.clear()
            self.redo_stack.clear()
            self.status.set("已读取保存的标签位置。")

    def export(self):
        """Export PNG, PDF and the layout snapshot to a new independent directory."""
        from tkinter import filedialog
        from .cli import PROJECT_ROOT
        from .render import RenderOptions, render_almanac

        if self.busy or self.dataset is None:
            return
        directory = filedialog.askdirectory(title="选择导出目录（会新建独立子目录）",
                                            initialdir=PROJECT_ROOT / "output", parent=self.root)
        if not directory:
            return
        positions = self.positions.copy()
        dataset = self.dataset
        output = Path(directory) / ("labels-" + datetime.now().strftime("%Y%m%d-%H%M%S") + "-" + uuid4().hex[:6])

        def write():
            paths = render_almanac(dataset, output, RenderOptions(label_positions=positions))
            save_layout(paths["png"].parent / "labels.json", dataset, positions)
            return paths["png"].parent

        self.status.set("正在导出高清 PNG / PDF，标签位置将与排版文件一同保存……")
        self.launch_job("export", write)

    def close(self):
        from tkinter import messagebox

        if self.busy:
            messagebox.showinfo("正在处理", "请等待加载或导出完成后关闭窗口。", parent=self.root)
            return
        if self.discard_changes():
            if self.figure is not None:
                self.figure.clear()
            self.root.destroy()


def launch_label_editor(run_dir=None):
    """Open the native editor for an optional dataset directory; return 0 on close."""
    import tkinter as tk

    root = tk.Tk()
    LabelEditorWindow(root, run_dir)
    root.mainloop()
    return 0
