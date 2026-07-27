#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""RI prediction desktop app.

Features:
- Select an input CSV and output CSV
- Configure SSNP / SNP / SP checkpoint folders
- Preview the input data before prediction
- Preview the prediction result in a table
- View runtime logs and save a CSV with appended prediction columns
"""

from __future__ import annotations

import os

# PyInstaller bundles do not ship .py source files, but importing torch_geometric
# can trigger TorchScript compilation that requires source access. Disable JIT
# early so the bundled app starts reliably.
os.environ.setdefault("PYTORCH_JIT", "0")

# PyInstaller one-file bundles may load multiple OpenMP runtimes (e.g. one from
# PyTorch and one from NumPy/SciPy), which makes Intel's OpenMP abort on
# startup. Allow duplicate libraries so the GUI starts without crashing.
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import sys
import threading
import traceback
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

import pandas as pd


APP_TITLE = "RI Predictor"
PREVIEW_ROWS = 25
DEFAULT_BATCH_SIZE = 64
MAX_SMILES_LINES = 100


def app_base_dir() -> str:
    if getattr(sys, "frozen", False):
        return os.path.dirname(sys.executable)
    return os.path.dirname(os.path.abspath(__file__))


def resolve_model_dir(name: str) -> str:
    if getattr(sys, "frozen", False) and hasattr(sys, "_MEIPASS"):
        bundled = os.path.join(sys._MEIPASS, name)  # type: ignore[attr-defined]
        if os.path.isdir(bundled):
            return bundled

    candidate = os.path.join(app_base_dir(), name)
    if os.path.isdir(candidate):
        return candidate
    return name


def asset_path(name: str) -> str:
    if getattr(sys, "frozen", False) and hasattr(sys, "_MEIPASS"):
        bundled = os.path.join(sys._MEIPASS, name)  # type: ignore[attr-defined]
        if os.path.exists(bundled):
            return bundled
    candidate = os.path.join(app_base_dir(), name)
    if os.path.exists(candidate):
        return candidate
    return name


def set_window_icon(window: tk.Tk | tk.Toplevel) -> None:
    ico_path = asset_path("ri_icon.ico")
    png_path = asset_path("ri_icon.png")
    try:
        if os.path.exists(ico_path):
            window.iconbitmap(default=ico_path)
    except tk.TclError:
        pass

    try:
        if os.path.exists(png_path):
            photo = tk.PhotoImage(file=png_path)
            window.iconphoto(True, photo)
            window._ri_icon_ref = photo  # type: ignore[attr-defined]
    except tk.TclError:
        pass


class RiPredictorApp(tk.Tk):
    def __init__(self) -> None:
        super().__init__()
        self.title(APP_TITLE)
        self.geometry("1320x860")
        self.minsize(1180, 760)
        set_window_icon(self)

        self.input_path = tk.StringVar(value="")
        self.ssnp_dir = tk.StringVar(value=resolve_model_dir("SSNP_model"))
        self.snp_dir = tk.StringVar(value=resolve_model_dir("SNP_model"))
        self.sp_dir = tk.StringVar(value=resolve_model_dir("SP_model"))
        self.use_ssnp = tk.BooleanVar(value=True)
        self.use_snp = tk.BooleanVar(value=True)
        self.use_sp = tk.BooleanVar(value=True)
        self.status_text = tk.StringVar(value="Ready")
        self.summary_text = tk.StringVar(value="No file loaded")
        self.preview_mode_text = tk.StringVar(value="Input preview")
        self.preview_hint_text = tk.StringVar(value="Enter one SMILES or select a CSV, then click Predict.")
        self.model_status_text = tk.StringVar(value="Model status not checked yet.")

        self.preview_df: pd.DataFrame | None = None
        self.last_result_df: pd.DataFrame | None = None

        self._build_styles()
        self._build_layout()
        self._bind_events()

    def _build_styles(self) -> None:
        style = ttk.Style(self)
        try:
            style.theme_use("clam")
        except tk.TclError:
            pass

        self.configure(bg="#f4efe8")

        style.configure("App.TFrame", background="#f4efe8")
        style.configure("Panel.TFrame", background="#ffffff")
        style.configure("Header.TFrame", background="#1f2937")
        style.configure("Header.TLabel", background="#1f2937", foreground="#f9fafb", font=("Segoe UI", 18, "bold"))
        style.configure("HeaderSub.TLabel", background="#1f2937", foreground="#cbd5e1", font=("Segoe UI", 10))
        style.configure("PanelTitle.TLabel", background="#ffffff", foreground="#111827", font=("Segoe UI", 11, "bold"))
        style.configure("PanelHint.TLabel", background="#ffffff", foreground="#6b7280", font=("Segoe UI", 9))
        style.configure("TLabel", background="#f4efe8", foreground="#111827", font=("Segoe UI", 10))
        style.configure("TButton", font=("Segoe UI", 10))
        style.configure("Accent.TButton", font=("Segoe UI", 10, "bold"), padding=(14, 8))
        style.map("Accent.TButton", background=[("active", "#d97706"), ("!disabled", "#f59e0b")])
        style.configure("TCheckbutton", background="#ffffff", foreground="#111827", font=("Segoe UI", 10))
        style.configure("Status.TLabel", background="#e9dfd0", foreground="#3f2f1d", font=("Segoe UI", 10, "bold"))
        style.configure("Summary.TLabel", background="#ffffff", foreground="#334155", font=("Segoe UI", 10))
        style.configure("Treeview", font=("Segoe UI", 9), rowheight=28, background="#ffffff", fieldbackground="#ffffff")
        style.configure("Treeview.Heading", font=("Segoe UI", 9, "bold"))
        style.map("Treeview", background=[("selected", "#dbeafe")], foreground=[("selected", "#111827")])

    def _build_layout(self) -> None:
        root = ttk.Frame(self, style="App.TFrame", padding=16)
        root.pack(fill="both", expand=True)

        header = ttk.Frame(root, style="Header.TFrame", padding=(18, 16))
        header.pack(fill="x")
        ttk.Label(header, text="RI Predictor", style="Header.TLabel").pack(anchor="w")
        ttk.Label(
            header,
            text="Batch inference for SSNP, SNP, and SP models with preview and CSV export.",
            style="HeaderSub.TLabel",
        ).pack(anchor="w", pady=(4, 0))

        stats = ttk.Frame(root, style="Panel.TFrame", padding=(14, 12))
        stats.pack(fill="x", pady=(12, 0))
        self._build_stats_cards(stats)

        center = ttk.Frame(root, style="App.TFrame")
        center.pack(fill="both", expand=True, pady=(12, 0))

        left_shell = ttk.Frame(center, style="Panel.TFrame")
        left_shell.pack(side="left", fill="both", expand=False, padx=(0, 12))
        right = ttk.Frame(center, style="Panel.TFrame", padding=14)
        right.pack(side="left", fill="both", expand=True)

        left_shell.configure(width=440)
        left_shell.pack_propagate(False)

        left_canvas = tk.Canvas(left_shell, bg="#ffffff", highlightthickness=0)
        left_scroll = ttk.Scrollbar(left_shell, orient="vertical", command=left_canvas.yview)
        left_canvas.configure(yscrollcommand=left_scroll.set)
        left_canvas.pack(side="left", fill="both", expand=True)
        left_scroll.pack(side="right", fill="y")

        self.left_controls = ttk.Frame(left_canvas, style="Panel.TFrame", padding=14)
        left_window = left_canvas.create_window((0, 0), window=self.left_controls, anchor="nw")

        def _sync_left_scrollregion(_event=None) -> None:
            left_canvas.configure(scrollregion=left_canvas.bbox("all"))

        def _sync_left_width(event) -> None:
            left_canvas.itemconfigure(left_window, width=event.width)

        self.left_controls.bind("<Configure>", _sync_left_scrollregion)
        left_canvas.bind("<Configure>", _sync_left_width)

        self._build_controls(self.left_controls)
        self._build_preview(right)

        log_panel = ttk.Frame(root, style="Panel.TFrame", padding=14)
        log_panel.pack(fill="both", expand=False, pady=(12, 0))
        self._build_log(log_panel)

        bottom = ttk.Frame(root, style="App.TFrame")
        bottom.pack(fill="x", pady=(10, 0))
        self._build_bottom_bar(bottom)
        self.after(0, self.refresh_model_status)

    def _build_stats_cards(self, parent: ttk.Frame) -> None:
        card1 = ttk.Frame(parent, style="Panel.TFrame", padding=12)
        card2 = ttk.Frame(parent, style="Panel.TFrame", padding=12)
        card3 = ttk.Frame(parent, style="Panel.TFrame", padding=12)
        card1.pack(side="left", fill="x", expand=True, padx=(0, 8))
        card2.pack(side="left", fill="x", expand=True, padx=8)
        card3.pack(side="left", fill="x", expand=True, padx=(8, 0))

        self.file_summary_label = ttk.Label(card1, textvariable=self.summary_text, style="Summary.TLabel")
        ttk.Label(card1, text="Loaded File", style="PanelTitle.TLabel").pack(anchor="w")
        self.file_summary_label.pack(anchor="w", pady=(4, 0))

        ttk.Label(card2, text="Preview Mode", style="PanelTitle.TLabel").pack(anchor="w")
        ttk.Label(card2, textvariable=self.preview_mode_text, style="Summary.TLabel").pack(anchor="w", pady=(4, 0))

        ttk.Label(card3, text="Status", style="PanelTitle.TLabel").pack(anchor="w")
        ttk.Label(card3, textvariable=self.status_text, style="Summary.TLabel").pack(anchor="w", pady=(4, 0))

    def _build_controls(self, parent: ttk.Frame) -> None:
        ttk.Label(parent, text="Model Loading", style="PanelTitle.TLabel").pack(anchor="w")
        ttk.Label(
            parent,
            text="Models are loaded automatically from the program folder. You can still change the checkpoint folders below.",
            style="PanelHint.TLabel",
            wraplength=360,
        ).pack(anchor="w", pady=(2, 12))

        self._model_row(parent, "SSNP", self.use_ssnp, self.ssnp_dir)
        self._model_row(parent, "SNP", self.use_snp, self.snp_dir)
        self._model_row(parent, "SP", self.use_sp, self.sp_dir)

        sep1 = ttk.Separator(parent, orient="horizontal")
        sep1.pack(fill="x", pady=14)

        file_box = ttk.Frame(parent, style="Panel.TFrame")
        file_box.pack(fill="x", pady=(0, 12))
        ttk.Label(file_box, text="File Input", style="PanelTitle.TLabel").pack(anchor="w")
        ttk.Label(
            file_box,
            text="Select a .csv or .txt file. CSV files can use a SMILES column or a single SMILES column; TXT uses one SMILES per line.",
            style="PanelHint.TLabel",
            wraplength=360,
        ).pack(anchor="w", pady=(2, 8))
        file_row = ttk.Frame(file_box, style="Panel.TFrame")
        file_row.pack(fill="x")
        ttk.Entry(file_row, textvariable=self.input_path).pack(side="left", fill="x", expand=True)
        ttk.Button(file_row, text="Browse", command=self._choose_input).pack(side="left", padx=(8, 0))
        file_actions = ttk.Frame(file_box, style="Panel.TFrame")
        file_actions.pack(fill="x", pady=(8, 0))
        ttk.Button(file_actions, text="Predict", style="Accent.TButton", command=self.start_file_prediction).pack(side="left")

        sep2 = ttk.Separator(parent, orient="horizontal")
        sep2.pack(fill="x", pady=14)

        smiles_box = ttk.Frame(parent, style="Panel.TFrame")
        smiles_box.pack(fill="x")
        ttk.Label(smiles_box, text="SMILES Input", style="PanelTitle.TLabel").pack(anchor="w")
        ttk.Label(
            smiles_box,
            text="Enter up to 100 SMILES lines and click Predict.",
            style="PanelHint.TLabel",
            wraplength=360,
        ).pack(anchor="w", pady=(2, 8))
        self.smiles_text = tk.Text(
            smiles_box,
            height=8,
            wrap="none",
            font=("Consolas", 10),
            bg="#ffffff",
            fg="#111827",
            insertbackground="#111827",
            relief="solid",
            borderwidth=1,
        )
        self.smiles_text.pack(fill="x")
        smiles_actions = ttk.Frame(smiles_box, style="Panel.TFrame")
        smiles_actions.pack(fill="x", pady=(8, 0))
        ttk.Button(smiles_actions, text="Predict", style="Accent.TButton", command=self.start_smiles_prediction).pack(side="left")
        ttk.Button(smiles_actions, text="Clear", command=self.clear_smiles_input).pack(side="left", padx=(8, 0))

        ttk.Label(
            parent,
            textvariable=self.preview_hint_text,
            style="PanelHint.TLabel",
            wraplength=360,
        ).pack(anchor="w", pady=(12, 0))

        status_box = ttk.Frame(parent, style="Panel.TFrame")
        status_box.pack(fill="x", pady=(12, 0))
        ttk.Label(status_box, text="Model Status", style="PanelTitle.TLabel").pack(anchor="w")
        ttk.Label(
            status_box,
            textvariable=self.model_status_text,
            style="PanelHint.TLabel",
            wraplength=360,
        ).pack(anchor="w", pady=(4, 8))

    def _build_preview(self, parent: ttk.Frame) -> None:
        top = ttk.Frame(parent, style="Panel.TFrame")
        top.pack(fill="x")
        ttk.Label(top, text="Preview", style="PanelTitle.TLabel").pack(anchor="w")

        preview_toolbar = ttk.Frame(parent, style="Panel.TFrame")
        preview_toolbar.pack(fill="x", pady=(8, 8))
        ttk.Button(preview_toolbar, text="Refresh Input Preview", command=self.refresh_preview).pack(side="left")
        ttk.Button(preview_toolbar, text="Show Result Preview", command=self.show_result_preview).pack(side="left", padx=(8, 0))
        ttk.Button(preview_toolbar, text="Clear Preview", command=self.clear_preview).pack(side="left", padx=(8, 0))

        tree_wrap = ttk.Frame(parent, style="Panel.TFrame")
        tree_wrap.pack(fill="both", expand=True)

        self.preview_tree = ttk.Treeview(tree_wrap, columns=(), show="headings")
        x_scroll = ttk.Scrollbar(tree_wrap, orient="horizontal", command=self.preview_tree.xview)
        y_scroll = ttk.Scrollbar(tree_wrap, orient="vertical", command=self.preview_tree.yview)
        self.preview_tree.configure(xscrollcommand=x_scroll.set, yscrollcommand=y_scroll.set)
        self.preview_tree.grid(row=0, column=0, sticky="nsew")
        y_scroll.grid(row=0, column=1, sticky="ns")
        x_scroll.grid(row=1, column=0, sticky="ew")
        tree_wrap.rowconfigure(0, weight=1)
        tree_wrap.columnconfigure(0, weight=1)

        self.preview_tree.bind("<Double-1>", self._copy_selected_row)
        self._set_preview_df(pd.DataFrame())

    def _create_splash(self) -> tk.Toplevel:
        splash = tk.Toplevel(self)
        splash.overrideredirect(True)
        splash.configure(bg="#111827")
        set_window_icon(splash)

        width, height = 540, 320
        x = (self.winfo_screenwidth() // 2) - (width // 2)
        y = (self.winfo_screenheight() // 2) - (height // 2)
        splash.geometry(f"{width}x{height}+{x}+{y}")

        canvas = tk.Canvas(splash, width=width, height=height, bg="#111827", highlightthickness=0)
        canvas.pack(fill="both", expand=True)
        canvas.create_rectangle(18, 18, width - 18, height - 18, outline="#374151", width=2, fill="#111827")
        canvas.create_oval(42, 48, 102, 108, fill="#f59e0b", outline="")
        canvas.create_text(72, 78, text="RI", fill="#111827", font=("Segoe UI", 26, "bold"))
        canvas.create_text(132, 62, text="RI Predictor", fill="#f9fafb", anchor="w", font=("Segoe UI", 24, "bold"))
        canvas.create_text(
            132,
            102,
            text="SSNP / SNP / SP batch inference",
            fill="#cbd5e1",
            anchor="w",
            font=("Segoe UI", 11),
        )
        canvas.create_text(
            42,
            154,
            text="Loading models, descriptors, and preview components...",
            fill="#e5e7eb",
            anchor="w",
            font=("Segoe UI", 11),
        )
        bar_bg = canvas.create_rectangle(42, 188, width - 42, 204, fill="#374151", outline="")
        bar_fg = canvas.create_rectangle(42, 188, 42 + 160, 204, fill="#f59e0b", outline="")
        canvas.create_text(
            width // 2,
            242,
            text="Ready to predict RI values from SMILES CSV files.",
            fill="#9ca3af",
            font=("Segoe UI", 10),
        )

        self.update_idletasks()
        splash.update()

        def animate(step: int = 0) -> None:
            positions = [42, 96, 160, 228, 292, 352, 404]
            end = positions[step % len(positions)]
            canvas.coords(bar_fg, 42, 188, end, 204)
            splash.after(120, animate, step + 1)

        animate()
        splash.after(1600, splash.destroy)
        return splash

    def _build_log(self, parent: ttk.Frame) -> None:
        ttk.Label(parent, text="Log", style="PanelTitle.TLabel").pack(anchor="w")
        self.log = tk.Text(
            parent,
            height=10,
            wrap="word",
            font=("Consolas", 10),
            bg="#111827",
            fg="#e5e7eb",
            insertbackground="#e5e7eb",
            relief="flat",
        )
        self.log.pack(fill="both", expand=True, pady=(8, 0))
        self._write_log("Ready.")

    def _build_bottom_bar(self, parent: ttk.Frame) -> None:
        left = ttk.Frame(parent, style="App.TFrame")
        left.pack(side="left", fill="x", expand=True)
        ttk.Label(left, textvariable=self.status_text, style="Status.TLabel", padding=(12, 8)).pack(anchor="w", fill="x")

        self.progress = ttk.Progressbar(parent, mode="indeterminate")
        self.progress.pack(fill="x", pady=(8, 0))

    def _row(self, parent: ttk.Frame, label: str, var: tk.StringVar) -> None:
        frame = ttk.Frame(parent, style="Panel.TFrame")
        frame.pack(fill="x", pady=5)
        ttk.Label(frame, text=label, width=15, background="#ffffff").pack(side="left")
        ttk.Entry(frame, textvariable=var).pack(side="left", fill="x", expand=True)

    def _row_with_browse(self, parent: ttk.Frame, label: str, var: tk.StringVar, command) -> None:
        frame = ttk.Frame(parent, style="Panel.TFrame")
        frame.pack(fill="x", pady=5)
        ttk.Label(frame, text=label, width=15, background="#ffffff").pack(side="left")
        ttk.Entry(frame, textvariable=var).pack(side="left", fill="x", expand=True, padx=(0, 8))
        ttk.Button(frame, text="Browse", command=command).pack(side="right")

    def _model_row(self, parent: ttk.Frame, label: str, enabled_var: tk.BooleanVar, path_var: tk.StringVar) -> None:
        frame = ttk.Frame(parent, style="Panel.TFrame")
        frame.pack(fill="x", pady=5)
        ttk.Checkbutton(frame, text=label, variable=enabled_var).pack(side="left", padx=(0, 8))
        ttk.Entry(frame, textvariable=path_var).pack(side="left", fill="x", expand=True, padx=(0, 8))
        ttk.Button(frame, text="Select Folder", command=lambda: self._choose_dir(path_var)).pack(side="right")

    def _bind_events(self) -> None:
        self.bind("<Control-o>", lambda _evt: self._choose_input())
        self.bind("<F5>", lambda _evt: self.start_from_current_input())
        self._sync_mode_hint()

    def _choose_input(self) -> None:
        path = filedialog.askopenfilename(
            title="Select input file",
            filetypes=[
                ("CSV/TXT files", ("*.csv", "*.txt")),
                ("CSV files", "*.csv"),
                ("Text files", "*.txt"),
                ("All files", "*.*"),
            ],
        )
        if path:
            self.input_path.set(path)
            self.refresh_preview()

    def _choose_dir(self, var: tk.StringVar) -> None:
        path = filedialog.askdirectory(title="Select checkpoint folder")
        if path:
            var.set(path)

    def _infer_smiles_column(self, df: pd.DataFrame) -> str:
        if "SMILES" in df.columns:
            return "SMILES"
        for col in df.columns:
            if str(col).strip().lower() == "smiles":
                return col
        if len(df.columns) == 1:
            return df.columns[0]
        object_cols = [col for col in df.columns if df[col].dtype == object]
        if object_cols:
            return object_cols[0]
        return df.columns[0]

    def _load_file_input(self, path: str, preview_rows: int | None = None) -> tuple[pd.DataFrame, str]:
        ext = os.path.splitext(path)[1].lower()
        if ext == ".txt":
            with open(path, "r", encoding="utf-8") as f:
                smiles = [line.strip() for line in f if line.strip()]
            if not smiles:
                raise ValueError("The TXT file does not contain any SMILES lines.")
            if preview_rows is not None:
                smiles = smiles[:preview_rows]
            return pd.DataFrame({"SMILES": smiles}), "SMILES"

        df = pd.read_csv(path, nrows=preview_rows)
        smiles_col = self._infer_smiles_column(df)
        return df, smiles_col

    def _read_smiles_lines(self) -> list[str]:
        text = self.smiles_text.get("1.0", "end").strip()
        if not text:
            return []
        lines = [line.strip() for line in text.splitlines() if line.strip()]
        if len(lines) > MAX_SMILES_LINES:
            raise ValueError(f"Please enter no more than {MAX_SMILES_LINES} SMILES lines.")
        return lines

    def _unique_output_path(self, base_path: str) -> str:
        candidate = base_path
        if not os.path.exists(candidate):
            return candidate

        root, ext = os.path.splitext(base_path)
        index = 1
        while True:
            candidate = f"{root}_{index}{ext}"
            if not os.path.exists(candidate):
                return candidate
            index += 1

    def _write_log(self, message: str) -> None:
        self.log.insert("end", message.rstrip() + "\n")
        self.log.see("end")

    def _set_status(self, message: str) -> None:
        self.status_text.set(message)
        self.update_idletasks()

    def _set_preview_df(self, df: pd.DataFrame, mode: str | None = None) -> None:
        self.preview_df = df.copy()
        if mode is not None:
            self.preview_mode_text.set(mode)

        tree = self.preview_tree
        tree.delete(*tree.get_children())

        if df.empty:
            tree["columns"] = ()
            self._update_summary(df)
            return

        show_cols = self._select_preview_columns(df)
        tree["columns"] = show_cols
        for col in show_cols:
            tree.heading(col, text=col)
            width = self._estimate_column_width(df, col)
            tree.column(col, width=width, anchor="w", stretch=True)

        for idx, (_, row) in enumerate(df[show_cols].iterrows()):
            values = [self._format_cell(row[col]) for col in show_cols]
            tag = "even" if idx % 2 == 0 else "odd"
            tree.insert("", "end", values=values, tags=(tag,))

        tree.tag_configure("even", background="#ffffff")
        tree.tag_configure("odd", background="#f8fafc")

        self._update_summary(df)

    def _update_summary(self, df: pd.DataFrame) -> None:
        if df.empty:
            self.summary_text.set("No file loaded")
            return
        pred_cols = [c for c in df.columns if c.startswith("Pred_")]
        self.summary_text.set(f"{len(df)} rows, {len(df.columns)} columns, {len(pred_cols)} prediction columns")

    def _select_preview_columns(self, df: pd.DataFrame) -> list[str]:
        preferred = [
            "SMILES",
            "name",
            "inchikey",
            "RI_SSNP",
            "Pred_SSNP",
            "RI_SNP",
            "Pred_SNP",
            "RI_SP",
            "Pred_SP",
        ]
        cols = [c for c in preferred if c in df.columns]
        if len(cols) < 2:
            cols = list(df.columns[: min(8, len(df.columns))])
        return cols[:10]

    def _estimate_column_width(self, df: pd.DataFrame, column: str) -> int:
        sample = [column]
        if column in df.columns:
            sample.extend(df[column].head(8).map(self._format_cell).tolist())
        longest = max(len(str(item)) for item in sample)
        if column == "SMILES":
            return max(220, min(480, longest * 8))
        if column in {"name", "inchikey"}:
            return max(180, min(320, longest * 8))
        return max(120, min(240, longest * 8))

    def _sync_mode_hint(self) -> None:
        self.preview_hint_text.set("File input accepts CSV or TXT. SMILES input supports up to 100 lines.")

    def _collect_model_dirs(self) -> dict[str, str]:
        model_dirs: dict[str, str] = {}
        if self.use_ssnp.get():
            model_dirs["SSNP"] = self.ssnp_dir.get().strip() or resolve_model_dir("SSNP_model")
        if self.use_snp.get():
            model_dirs["SNP"] = self.snp_dir.get().strip() or resolve_model_dir("SNP_model")
        if self.use_sp.get():
            model_dirs["SP"] = self.sp_dir.get().strip() or resolve_model_dir("SP_model")
        return model_dirs

    def refresh_model_status(self) -> None:
        try:
            import ri_predictor as predictor

            lines = []
            for label, model_dir in {
                "SSNP": self.ssnp_dir.get().strip() or resolve_model_dir("SSNP_model"),
                "SNP": self.snp_dir.get().strip() or resolve_model_dir("SNP_model"),
                "SP": self.sp_dir.get().strip() or resolve_model_dir("SP_model"),
            }.items():
                checkpoints = predictor.discover_checkpoints(model_dir)
                display_dir = os.path.abspath(model_dir) if model_dir else "(empty)"
                lines.append(f"{label}: {len(checkpoints)} checkpoint(s) in {display_dir}")
            self.model_status_text.set(" | ".join(lines))
        except Exception as exc:
            self.model_status_text.set(f"Model status check failed: {exc}")

    @staticmethod
    def _format_cell(value) -> str:
        if pd.isna(value):
            return ""
        if isinstance(value, float):
            return f"{value:.4f}"
        return str(value)

    def _copy_selected_row(self, _event=None) -> None:
        selection = self.preview_tree.selection()
        if not selection:
            return
        values = self.preview_tree.item(selection[0], "values")
        text = "\t".join(values)
        self.clipboard_clear()
        self.clipboard_append(text)
        self._write_log("Copied selected preview row to clipboard.")

    def refresh_preview(self) -> None:
        path = self.input_path.get().strip()
        if not path:
            messagebox.showinfo("Preview", "Select an input file first.")
            return
        if not os.path.exists(path):
            messagebox.showerror("Preview", "The selected input file does not exist.")
            return

        try:
            df, _smiles_col = self._load_file_input(path, preview_rows=PREVIEW_ROWS)
            self._set_preview_df(df, mode="Input preview")
            self._write_log(f"Loaded preview from {path}")
            self._sync_mode_hint()
        except Exception as exc:
            messagebox.showerror("Preview error", str(exc))

    def show_result_preview(self) -> None:
        if self.last_result_df is None:
            messagebox.showinfo("Preview", "Run prediction first.")
            return
        self._set_preview_df(self.last_result_df.head(PREVIEW_ROWS), mode="Result preview")

    def clear_preview(self) -> None:
        self._set_preview_df(pd.DataFrame(), mode="Cleared")

    def clear_smiles_input(self) -> None:
        self.smiles_text.delete("1.0", "end")
        self._write_log("Cleared SMILES input.")

    def start_from_current_input(self) -> None:
        smiles_lines = self._read_smiles_lines() if self.smiles_text.get("1.0", "end").strip() else []
        file_path = self.input_path.get().strip()
        if smiles_lines and file_path:
            use_smiles = messagebox.askyesnocancel(
                "Choose input",
                "Both file input and SMILES input are filled.\n\nYes = use SMILES input\nNo = use file input\nCancel = stop",
            )
            if use_smiles is None:
                return
            if use_smiles:
                self.start_smiles_prediction()
            else:
                self.start_file_prediction()
            return
        if smiles_lines:
            self.start_smiles_prediction()
            return
        if file_path:
            self.start_file_prediction()
            return
        messagebox.showerror("Missing input", "Please enter file input or SMILES input first.")

    def start_file_prediction(self) -> None:
        input_path = self.input_path.get().strip()
        if not input_path:
            messagebox.showerror("Missing input", "Please select a CSV or TXT file first.")
            return
        if not os.path.exists(input_path):
            messagebox.showerror("Missing input", "The selected input file does not exist.")
            return

        model_dirs = self._collect_model_dirs()
        if not model_dirs:
            messagebox.showerror("Missing models", "Please enable at least one model.")
            return

        self.refresh_model_status()
        self.progress.start(12)
        self._set_status("Running file prediction...")
        self._write_log("Input mode: File")
        self._write_log(f"Input: {input_path}")
        self._write_log(f"Models: {', '.join(model_dirs.keys())}")
        self._write_log("-" * 72)

        worker = threading.Thread(
            target=self._run_file_prediction_worker,
            args=(input_path, model_dirs),
            daemon=True,
        )
        worker.start()

    def start_smiles_prediction(self) -> None:
        smiles_lines = self._read_smiles_lines()
        if not smiles_lines:
            messagebox.showerror("Missing input", "Please enter at least one SMILES line.")
            return

        model_dirs = self._collect_model_dirs()
        if not model_dirs:
            messagebox.showerror("Missing models", "Please enable at least one model.")
            return

        self.refresh_model_status()
        self.progress.start(12)
        self._set_status("Running SMILES prediction...")
        self._write_log(f"Input mode: SMILES ({len(smiles_lines)} line(s))")
        self._write_log(f"Models: {', '.join(model_dirs.keys())}")
        self._write_log("-" * 72)

        worker = threading.Thread(
            target=self._run_smiles_prediction_worker,
            args=(smiles_lines, model_dirs),
            daemon=True,
        )
        worker.start()

    def _run_file_prediction_worker(self, input_path: str, model_dirs: dict[str, str]) -> None:
        try:
            import ri_predictor as predictor

            def log_fn(message: str) -> None:
                self.after(0, lambda msg=message: self._write_log(msg))

            df, smiles_col = self._load_file_input(input_path)
            result = predictor.predict_dataframe(
                df,
                model_dirs=model_dirs,
                batch_size=DEFAULT_BATCH_SIZE,
                smiles_col=smiles_col,
                log_fn=log_fn,
            )

            base = os.path.splitext(input_path)[0]
            out_path = self._unique_output_path(f"{base}_predictions.csv")
            os.makedirs(os.path.dirname(os.path.abspath(out_path)) or ".", exist_ok=True)
            result.to_csv(out_path, index=False, encoding="utf-8-sig")
            self.last_result_df = result.copy()

            pred_cols = [c for c in result.columns if c.startswith("Pred_")]
            self.after(0, lambda: self._on_prediction_success(out_path, pred_cols, result, "File prediction completed."))
        except Exception as exc:  # pragma: no cover
            error_text = "".join(traceback.format_exception(type(exc), exc, exc.__traceback__))
            self.after(0, lambda: self._on_prediction_failure(error_text))

    def _run_smiles_prediction_worker(self, smiles_lines: list[str], model_dirs: dict[str, str]) -> None:
        try:
            import ri_predictor as predictor

            def log_fn(message: str) -> None:
                self.after(0, lambda msg=message: self._write_log(msg))

            df = pd.DataFrame({"SMILES": smiles_lines})
            result = predictor.predict_dataframe(
                df,
                model_dirs=model_dirs,
                batch_size=DEFAULT_BATCH_SIZE,
                smiles_col="SMILES",
                log_fn=log_fn,
            )

            out_path = self._unique_output_path(os.path.join(app_base_dir(), "smiles_predictions.csv"))
            os.makedirs(os.path.dirname(os.path.abspath(out_path)) or ".", exist_ok=True)
            result.to_csv(out_path, index=False, encoding="utf-8-sig")
            self.last_result_df = result.copy()

            pred_cols = [c for c in result.columns if c.startswith("Pred_")]
            self.after(0, lambda: self._on_prediction_success(out_path, pred_cols, result, "SMILES prediction completed."))
        except Exception as exc:  # pragma: no cover
            error_text = "".join(traceback.format_exception(type(exc), exc, exc.__traceback__))
            self.after(0, lambda: self._on_prediction_failure(error_text))

    def _on_prediction_success(self, out_path: str, pred_cols: list[str], result: pd.DataFrame, summary: str) -> None:
        self.progress.stop()
        self._set_status("Done")
        self._set_preview_df(result.head(PREVIEW_ROWS), mode="Result preview")
        self._write_log(summary)
        self._write_log(f"Prediction columns: {', '.join(pred_cols) if pred_cols else '(none)'}")
        self._write_log(f"Saved to: {out_path}")
        self._write_log("-" * 72)
        messagebox.showinfo("Completed", f"Predictions saved to:\n{out_path}")

    def _on_prediction_failure(self, error_text: str) -> None:
        self.progress.stop()
        self._set_status("Failed")
        self._write_log("Prediction failed.")
        self._write_log(error_text)
        messagebox.showerror("Prediction failed", "An error occurred during prediction. Check the log for details.")


def main() -> None:
    app = RiPredictorApp()
    app.withdraw()
    splash = app._create_splash()
    app.wait_window(splash)
    app.deiconify()
    app.mainloop()


if __name__ == "__main__":
    main()
