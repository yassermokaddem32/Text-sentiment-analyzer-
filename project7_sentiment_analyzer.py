"""
╔══════════════════════════════════════════════════════════════╗
║             PROJECT 7: Text Sentiment Analyzer               ║
║──────────────────────────────────────────────────────────────║
║  INSTALLATION:                                               ║
║    pip install transformers torch                            ║
║                                                              ║
║  RUN:                                                        ║
║    python project7_sentiment_analyzer.py                    ║
║                                                              ║
║  NOTE: Downloads distilbert model on first run (~250 MB).   ║
║  Subsequent runs use cached model — instant startup.        ║
╚══════════════════════════════════════════════════════════════╝
"""

import tkinter as tk
from tkinter import scrolledtext
import threading

SENTIMENT_COLORS = {
    "POSITIVE": "#22c55e",
    "NEGATIVE": "#ef4444",
    "NEUTRAL":  "#f59e0b",
}

SENTIMENT_EMOJI = {
    "POSITIVE": "😊",
    "NEGATIVE": "😞",
    "NEUTRAL":  "😐",
}

class SentimentApp:
    BG      = "#18181b"
    SURFACE = "#27272a"
    TEXT    = "#fafafa"
    MUTED   = "#71717a"
    ACCENT  = "#a78bfa"

    def __init__(self, root):
        self.root = root
        self.root.title("💬 Sentiment Analyzer")
        self.root.configure(bg=self.BG)
        self.root.geometry("560x620")
        self.pipeline = None
        self._build_ui()
        self._load_model()

    def _build_ui(self):
        # Header
        hdr = tk.Frame(self.root, bg=self.SURFACE)
        hdr.pack(fill="x")
        tk.Label(hdr, text="SENTIMENT ANALYZER",
                 font=("Helvetica", 16, "bold"),
                 fg=self.ACCENT, bg=self.SURFACE, pady=12).pack(side="left", padx=20)
        tk.Label(hdr, text="DistilBERT · HuggingFace",
                 font=("Helvetica", 9), fg=self.MUTED, bg=self.SURFACE).pack(side="left")

        # Input
        tk.Label(self.root, text="ENTER TEXT", font=("Helvetica", 9, "bold"),
                 fg=self.MUTED, bg=self.BG).pack(anchor="w", padx=20, pady=(16, 2))

        inp_frame = tk.Frame(self.root, bg=self.ACCENT, padx=1, pady=1)
        inp_frame.pack(fill="x", padx=20)

        self.text_input = scrolledtext.ScrolledText(
            inp_frame, font=("Helvetica", 12), bg=self.SURFACE, fg=self.TEXT,
            insertbackground=self.TEXT, bd=0, relief="flat", wrap="word",
            height=6
        )
        self.text_input.pack(padx=2, pady=2)

        # Quick examples
        ex_frame = tk.Frame(self.root, bg=self.BG)
        ex_frame.pack(fill="x", padx=20, pady=4)
        tk.Label(ex_frame, text="Examples:", font=("Helvetica", 9),
                 fg=self.MUTED, bg=self.BG).pack(side="left")
        for txt in ["I love this!", "This is terrible", "It was okay"]:
            tk.Button(ex_frame, text=txt, font=("Helvetica", 9),
                      bg="#3f3f46", fg=self.TEXT,
                      activebackground="#52525b", activeforeground=self.TEXT,
                      bd=0, padx=8, pady=3, cursor="hand2",
                      command=lambda t=txt: self._fill_example(t)).pack(side="left", padx=3)

        # Analyze button
        self.analyze_btn = tk.Button(
            self.root, text="🔍  ANALYZE SENTIMENT",
            font=("Helvetica", 12, "bold"),
            bg=self.ACCENT, fg="#18181b",
            activebackground="#8b5cf6", activeforeground="#18181b",
            bd=0, padx=32, pady=10, cursor="hand2",
            command=self._analyze, state="disabled"
        )
        self.analyze_btn.pack(pady=12)

        # Result card
        self.result_frame = tk.Frame(self.root, bg=self.SURFACE,
                                     highlightthickness=2,
                                     highlightbackground=self.MUTED)
        self.result_frame.pack(fill="x", padx=20, pady=4)

        # Emoji + label
        top_row = tk.Frame(self.result_frame, bg=self.SURFACE)
        top_row.pack(fill="x", padx=20, pady=(16, 4))

        self.emoji_var = tk.StringVar(value="❓")
        tk.Label(top_row, textvariable=self.emoji_var,
                 font=("Segoe UI Emoji", 36), bg=self.SURFACE).pack(side="left")

        label_col = tk.Frame(top_row, bg=self.SURFACE)
        label_col.pack(side="left", padx=16)
        self.sent_var = tk.StringVar(value="Awaiting analysis")
        self.sent_lbl = tk.Label(label_col, textvariable=self.sent_var,
                                  font=("Helvetica", 20, "bold"),
                                  fg=self.MUTED, bg=self.SURFACE)
        self.sent_lbl.pack(anchor="w")

        self.conf_var = tk.StringVar(value="")
        tk.Label(label_col, textvariable=self.conf_var,
                 font=("Helvetica", 11), fg=self.MUTED, bg=self.SURFACE).pack(anchor="w")

        # Confidence bar
        bar_row = tk.Frame(self.result_frame, bg=self.SURFACE)
        bar_row.pack(fill="x", padx=20, pady=(4, 16))
        tk.Label(bar_row, text="Confidence", font=("Helvetica", 9),
                 fg=self.MUTED, bg=self.SURFACE).pack(anchor="w")
        bar_bg = tk.Frame(bar_row, bg="#3f3f46", height=12)
        bar_bg.pack(fill="x", pady=4)
        self.conf_fill = tk.Frame(bar_bg, bg=self.MUTED, height=12, width=0)
        self.conf_fill.place(x=0, y=0)

        # History
        tk.Label(self.root, text="HISTORY", font=("Helvetica", 9, "bold"),
                 fg=self.MUTED, bg=self.BG).pack(anchor="w", padx=20, pady=(8, 2))
        hist_frame = tk.Frame(self.root, bg=self.SURFACE)
        hist_frame.pack(fill="both", expand=True, padx=20, pady=(0, 16))
        self.history_box = tk.Text(hist_frame, font=("Courier New", 9),
                                   bg=self.SURFACE, fg=self.MUTED,
                                   bd=0, relief="flat", state="disabled")
        self.history_box.pack(fill="both", expand=True, padx=8, pady=4)

        # Status
        self.status_var = tk.StringVar(value="Loading model…")
        tk.Label(self.root, textvariable=self.status_var,
                 font=("Helvetica", 9), fg=self.MUTED, bg=self.BG, pady=4).pack()

    def _fill_example(self, text: str):
        self.text_input.delete("1.0", "end")
        self.text_input.insert("1.0", text)

    def _load_model(self):
        def _load():
            from transformers import pipeline
            self.pipeline = pipeline(
                "sentiment-analysis",
                model="distilbert-base-uncased-finetuned-sst-2-english"
            )
            self.root.after(0, lambda: self.status_var.set("✓ Model ready"))
            self.root.after(0, lambda: self.analyze_btn.configure(state="normal"))
        threading.Thread(target=_load, daemon=True).start()

    def _analyze(self):
        text = self.text_input.get("1.0", "end").strip()
        if not text:
            return
        self.analyze_btn.configure(state="disabled")
        self.status_var.set("Analyzing…")
        threading.Thread(target=self._run, args=(text,), daemon=True).start()

    def _run(self, text: str):
        result = self.pipeline(text[:512])[0]
        label = result["label"]       # POSITIVE / NEGATIVE
        score = result["score"]

        # Simple neutral detection
        if 0.52 <= score <= 0.70:
            label = "NEUTRAL"

        self.root.after(0, self._show, label, score, text)

    def _show(self, label: str, score: float, text: str):
        color = SENTIMENT_COLORS.get(label, self.MUTED)
        self.emoji_var.set(SENTIMENT_EMOJI.get(label, "❓"))
        self.sent_var.set(label)
        self.sent_lbl.configure(fg=color)
        self.conf_var.set(f"Confidence: {score*100:.1f}%")
        self.result_frame.configure(highlightbackground=color)

        # bar
        self.conf_fill.configure(width=0)
        bar_w = self.result_frame.winfo_width() - 56
        self.conf_fill.configure(width=int(score * max(bar_w, 200)), bg=color)

        # history
        import datetime
        ts = datetime.datetime.now().strftime("%H:%M")
        snippet = text[:40] + ("…" if len(text) > 40 else "")
        line = f"[{ts}] {label:8s} {score*100:5.1f}%  {snippet}\n"
        self.history_box.configure(state="normal")
        self.history_box.insert("1.0", line)
        self.history_box.configure(state="disabled")

        self.status_var.set(f"✓ Done")
        self.analyze_btn.configure(state="normal")


if __name__ == "__main__":
    root = tk.Tk()
    SentimentApp(root)
    root.mainloop()
