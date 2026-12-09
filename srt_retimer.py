#!/usr/bin/env python3
"""
SRT Retimer
===========
Pick a video and an .srt file, find a subtitle line at the frame where it is
actually spoken, couple the two, and export a retimed .srt.

Install:   python -m pip install PySide6
           (optional, for "Transcribe here")
           python -m pip install "onnx-asr[cpu,hub]" av
Run:       python srt_retimer.py

Keys (when the search box does not have focus):
    Space            play / pause
    Left / Right     1 frame back / forward
    Shift+Left/Right 1 second back / forward
    Ctrl+Left/Right  10 seconds back / forward
"""
import bisect
import json
import os
import re
import sys
from dataclasses import dataclass
from difflib import SequenceMatcher
from pathlib import Path

# ---------------------------------------------------------------------------
# SRT handling and retiming math (no GUI dependencies)
# ---------------------------------------------------------------------------

TIME_RE = re.compile(
    r"(\d+):(\d{1,2}):(\d{1,2})[,.](\d{1,3})\s*-->\s*"
    r"(\d+):(\d{1,2}):(\d{1,2})[,.](\d{1,3})"
)


@dataclass
class Cue:
    start: int  # ms
    end: int    # ms
    text: str


def _to_ms(h, m, s, ms):
    return ((int(h) * 60 + int(m)) * 60 + int(s)) * 1000 + int(ms.ljust(3, "0"))


def fmt_srt(ms):
    ms = max(0, int(round(ms)))
    h, rem = divmod(ms, 3_600_000)
    m, rem = divmod(rem, 60_000)
    s, ms = divmod(rem, 1000)
    return f"{h:02}:{m:02}:{s:02},{ms:03}"


def fmt_clock(ms):
    ms = max(0, int(round(ms)))
    h, rem = divmod(ms, 3_600_000)
    m, rem = divmod(rem, 60_000)
    s, ms = divmod(rem, 1000)
    return f"{h}:{m:02}:{s:02}.{ms:03}"


def parse_srt(text):
    text = text.replace("\r\n", "\n").replace("\r", "\n").lstrip("\ufeff")
    cues = []
    for block in re.split(r"\n\s*\n", text.strip()):
        lines = block.split("\n")
        for i, line in enumerate(lines):
            m = TIME_RE.search(line)
            if m:
                g = m.groups()
                cues.append(Cue(_to_ms(*g[:4]), _to_ms(*g[4:]), "\n".join(lines[i + 1:]).strip()))
                break
    return cues


def read_srt(path):
    raw = Path(path).read_bytes()
    for enc in ("utf-8-sig", "cp1252", "latin-1"):
        try:
            return parse_srt(raw.decode(enc)), ("utf-8" if enc == "utf-8-sig" else enc)
        except UnicodeDecodeError:
            continue
    raise ValueError("Could not decode file")


def write_srt(path, cues, enc="utf-8"):
    out = []
    for n, c in enumerate(cues, 1):
        out.append(f"{n}\n{fmt_srt(c.start)} --> {fmt_srt(c.end)}\n{c.text}\n")
    Path(path).write_text("\n".join(out), encoding=enc, newline="\n")


def coupling_problem(anchors):
    """Return 'same-start', 'order', or None.

    same-start: one original time would have to map to two different video times.
    order: a later subtitle is mapped to an earlier or equal video time.
    Identical pairs are fine (two cues that agree on both times).
    """
    ordered = sorted(anchors)
    for a, b in zip(ordered, ordered[1:]):
        if a[0] == b[0]:
            if a[1] != b[1]:
                return "same-start"
            continue
        if b[1] <= a[1]:
            return "order"
    return None


def _collapse_anchors(anchors):
    """One point per original time, sorted by that time.

    Identical pairs merge. When the same original time is paired with several
    video times, preview keeps the earliest video time; export refuses the file
    (see coupling_problem). A zero-width segment would otherwise drop one of
    the points and invent a slope of 1.
    """
    collapsed = []
    for x, y in sorted(anchors):
        if collapsed and collapsed[-1][0] == x:
            continue
        collapsed.append((x, y))
    return collapsed


def build_mapper(anchors, mode="piecewise"):
    """
    anchors: list of (original_srt_ms, new_ms) pairs.
    mode:    "piecewise" - passes exactly through every pair; outside the first/last
                           pair the slope of the nearest segment is continued.
             "linear"    - one least-squares scale + offset for all pairs.
    Returns a function old_ms -> new_ms.
    """
    pts = _collapse_anchors(anchors)
    n = len(pts)
    if n == 0:
        return lambda t: t
    if n == 1:
        off = pts[0][1] - pts[0][0]
        return lambda t: t + off

    if mode == "linear":
        mx = sum(p[0] for p in pts) / n
        my = sum(p[1] for p in pts) / n
        sxx = sum((p[0] - mx) ** 2 for p in pts)
        if sxx == 0:
            return lambda t: t + (my - mx)
        a = sum((p[0] - mx) * (p[1] - my) for p in pts) / sxx
        b = my - a * mx
        return lambda t: a * t + b

    xs = [p[0] for p in pts]

    def f(t):
        if t <= xs[0]:
            i = 0
        elif t >= xs[-1]:
            i = n - 2
        else:
            i = bisect.bisect_right(xs, t) - 1
        (x0, y0), (x1, y1) = pts[i], pts[i + 1]
        if x1 == x0:
            return y0
        return y0 + (t - x0) * (y1 - y0) / (x1 - x0)

    return f


def retime_cues(cues, mapper):
    """Apply mapper to all cues. Cues that end up entirely before 0 are dropped."""
    out = []
    for c in cues:
        s, e = round(mapper(c.start)), round(mapper(c.end))
        if e <= 0:
            continue
        s = max(0, s)
        if e <= s:
            e = s + 1
        out.append(Cue(s, e, c.text))
    return out


# HTML (<i>…</i>) and ASS override tags ({\an8}, {\i1}). The backslash form
# {\\an8} is covered too. Used for on-screen text, search, and speech matching.
TAG_RE = re.compile(r"<[^>]+>|\{[^}]*\}")


def norm_text(text):
    text = TAG_RE.sub(" ", text).casefold()
    text = re.sub(r"[^\w\s]", "", text)
    return " ".join(text.split())


def same_file(a, b):
    """True when two paths name the same file, whether or not it exists yet."""
    if not a or not b:
        return False
    pa, pb = Path(a), Path(b)
    try:
        if pa.resolve() == pb.resolve():
            return True
    except OSError:
        if pa == pb:
            return True
    try:
        return os.path.samefile(pa, pb)
    except OSError:
        return False


def find_cue_index(cues, item):
    """Locate the cue a saved coupling refers to.

    Prefer the saved index when that cue still has the same start time and text.
    Otherwise match start time and text anywhere in the file, so a line that
    moved still reconnects. If the wording was edited in place (same index and
    start, old text gone), keep that index. A different line that merely shares
    the start time is not a match.
    """
    i = item.get("cue")
    text = item.get("text")
    start = item.get("srt_start")
    index_ok = isinstance(i, int) and 0 <= i < len(cues)
    if index_ok and cues[i].start == start and cues[i].text == text:
        return i
    for k, c in enumerate(cues):
        if c.start == start and c.text == text:
            return k
    if index_ok and cues[i].start == start:
        return i
    return None


def fuzzy_rank(cues, heard, min_ratio=0.6, min_len=5):
    """
    Compare what was heard with every cue. Returns [(cue_index, ratio, matched_chars)] for cues
    whose text is largely contained in `heard` (ratio = matched chars / cue length).
    """
    h = norm_text(heard)
    if not h:
        return []
    heard_words = set(h.split())
    out = []
    for i, c in enumerate(cues):
        n = norm_text(c.text)
        words = n.split()
        if len(n) < min_len or not words:
            continue
        if sum(w in heard_words for w in words) / len(words) < 0.4:  # cheap pre-filter
            continue
        blocks = SequenceMatcher(None, n, h, autojunk=False).get_matching_blocks()
        matched = sum(b.size for b in blocks if b.size >= 3)
        if matched / len(n) >= min_ratio:
            out.append((i, matched / len(n), matched))
    return out


def extract_audio(path, start_s, dur_s, sr=16000):
    """Decode [start_s, start_s + dur_s) of the first audio stream as mono float32 at `sr` Hz."""
    import av
    import numpy as np

    start_s = max(0.0, start_s)
    chunks, t_first, total = [], None, 0
    with av.open(path) as container:
        if not container.streams.audio:
            raise RuntimeError("This video has no audio stream.")
        stream = container.streams.audio[0]
        if start_s > 0:
            container.seek(int(start_s * 1_000_000))  # lands on or before start_s
        resampler = av.AudioResampler(format="flt", layout="mono", rate=sr)

        def collect(frames):
            nonlocal total
            if frames is None:
                return
            if not isinstance(frames, list):
                frames = [frames]
            for f in frames:
                arr = f.to_ndarray().reshape(-1)
                chunks.append(arr)
                total += len(arr)

        for frame in container.decode(stream):
            if t_first is None:
                t_first = float(frame.time) if frame.time is not None else start_s
            collect(resampler.resample(frame))
            if t_first + total / sr >= start_s + dur_s:
                break
        else:
            collect(resampler.resample(None))
    if not chunks:
        return np.zeros(0, dtype=np.float32)
    audio = np.concatenate(chunks).astype(np.float32)
    skip = max(0, int(round((start_s - t_first) * sr)))
    return audio[skip: skip + int(dur_s * sr)]


# ---- GUI ----

from PySide6.QtCore import QEvent, Qt, QThread, QUrl, Signal
from PySide6.QtGui import QAction, QKeySequence
from PySide6.QtMultimedia import QAudioOutput, QMediaMetaData, QMediaPlayer
from PySide6.QtMultimediaWidgets import QVideoWidget
from PySide6.QtWidgets import (
    QAbstractItemView, QApplication, QComboBox, QDoubleSpinBox, QFileDialog,
    QGroupBox, QHBoxLayout, QHeaderView, QLabel, QLineEdit, QListWidget,
    QMainWindow, QMessageBox, QPushButton, QSlider, QSpinBox, QStyle, QTableWidget,
    QTableWidgetItem, QVBoxLayout, QWidget,
)

SESSION_FILE = Path.home() / ".srt_retimer" / "last_session.json"
# Threads still inside ONNX when the window closes. Kept alive so Qt does not
# destroy a running QThread (terminate() is worse: it can crash in native code).
_DETACHED_WORKERS = []
COUPLING_PROBLEM_TEXT = {
    "same-start": "Two couplings use the same subtitle start time with different video times. "
                  "Remove one of them (a single retiming can map each original time only once).",
    "order": "Couplings must keep the same order in the SRT and in the video "
             "(a later subtitle cannot map to an earlier or equal video time). "
             "Remove the wrong coupling and try again.",
}


def oneline(text, limit=70):
    s = " ".join(TAG_RE.sub("", text).split())
    return s if len(s) <= limit else s[: limit - 1] + "…"


class SeekSlider(QSlider):
    """Slider that jumps straight to the clicked position, then continues as a normal drag."""

    def mousePressEvent(self, ev):
        if ev.button() == Qt.LeftButton and self.maximum() > 0:
            value = QStyle.sliderValueFromPosition(
                self.minimum(), self.maximum(), int(ev.position().x()), self.width())
            self.setValue(value)
            self.sliderMoved.emit(value)
        super().mousePressEvent(ev)


class TranscribeWorker(QThread):
    """Extracts audio, runs the ONNX speech model and ranks subtitle cues - off the GUI thread."""
    status = Signal(str)
    done = Signal(str, list)
    failed = Signal(str)

    def __init__(self, models, model_name, language, path, start_s, dur_s, cues):
        super().__init__()
        self.models, self.model_name, self.language = models, model_name, language
        self.path, self.start_s, self.dur_s, self.cues = path, start_s, dur_s, cues

    def run(self):
        try:
            self.status.emit("Extracting audio…")
            wav = extract_audio(self.path, self.start_s, self.dur_s)
            if len(wav) < 8000:
                raise RuntimeError("No audio found at this position (end of the video?).")
            model = self.models.get(self.model_name)
            if model is None:
                self.status.emit(f"Loading {self.model_name} (the first time this downloads the model)…")
                import onnx_asr
                # Force CPU: onnxruntime may otherwise pick DirectML/GPU, which fails on Whisper here
                try:
                    model = onnx_asr.load_model(self.model_name, providers=["CPUExecutionProvider"])
                except TypeError:  # very old onnx-asr without the providers argument
                    model = onnx_asr.load_model(self.model_name)
                self.models[self.model_name] = model
            self.status.emit("Transcribing…")
            kwargs = {"sample_rate": 16000}
            if self.language:
                kwargs["language"] = self.language
            text = str(model.recognize(wav, **kwargs)).strip()
            self.done.emit(text, fuzzy_rank(self.cues, text))
        except ImportError as e:
            self.failed.emit(f"Missing package ({e.name}). Install with:\n"
                             'python -m pip install "onnx-asr[cpu,hub]" av')
        except Exception as e:  # noqa: BLE001
            self.failed.emit(str(e))


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("SRT Retimer")
        self.setFocusPolicy(Qt.StrongFocus)

        self.cues = []
        self.srt_path = None
        self.srt_enc = "utf-8"
        self.video_path = None
        self.couplings = {}   # cue index -> video ms
        self.mapped = []      # [(start, end)] after current mapping
        self.hits = []        # cue indices matching the search
        self.hit_pos = -1
        self.asr_models = {}  # model name -> loaded onnx_asr model
        self.worker = None
        self.project_path = None      # explicit project file, if any
        self._restoring = False       # True while a project is being applied (no autosave)
        self._pending_seek = None     # position to jump to once the video has loaded
        self._keep_fps = False        # keep fps from a project instead of auto-detected one
        self.orphans = []             # saved couplings that could not be matched (kept on re-save)
        self.missing_video = self.missing_srt = None
        self._media_generation = 0    # bumped whenever the open video or SRT is replaced
        self._pending_seek_for = None  # video path the pending seek belongs to
        self._closing = False
        self._ignore_player_errors = False
        self._remembered_position = 0  # playback position to keep when the video is not loaded

        # --- player ---
        self.player = QMediaPlayer(self)
        self.audio = QAudioOutput(self)
        self.player.setAudioOutput(self.audio)
        self.video = QVideoWidget()
        self.video.setMinimumSize(640, 360)
        self.player.setVideoOutput(self.video)
        self.player.positionChanged.connect(self.on_position)
        self.player.durationChanged.connect(lambda d: self.slider.setRange(0, max(0, d)))
        self.player.metaDataChanged.connect(self.on_metadata)
        self.player.mediaStatusChanged.connect(self.on_media_status)
        self.player.playbackStateChanged.connect(self.on_playback_state)
        self.player.errorOccurred.connect(self.on_player_error)

        # --- left side: video + transport ---
        self.sub_label = QLabel("")
        self.sub_label.setAlignment(Qt.AlignCenter)
        self.sub_label.setWordWrap(True)
        self.sub_label.setMinimumHeight(70)
        self.sub_label.setTextFormat(Qt.PlainText)
        self.sub_label.setStyleSheet("font-size: 18px; padding: 6px;")

        self.slider = SeekSlider(Qt.Horizontal)
        self.slider.setFocusPolicy(Qt.NoFocus)
        self.slider.sliderMoved.connect(self.player.setPosition)
        self.slider.sliderReleased.connect(lambda: self.player.setPosition(self.slider.value()))
        self.time_label = QLabel("0:00:00.000")
        self.time_label.setMinimumWidth(90)

        self.fps = QDoubleSpinBox()
        self.fps.setRange(1, 240)
        self.fps.setDecimals(3)
        self.fps.setValue(25)
        self.fps.setPrefix("fps ")
        self.fps.setFocusPolicy(Qt.ClickFocus)

        self.play_btn = self.btn("Play", self.toggle_play)
        transport = QHBoxLayout()
        for text, slot in [("-10s", lambda: self.skip(-10000)), ("-1s", lambda: self.skip(-1000)),
                           ("◀ frame", lambda: self.step(-1))]:
            transport.addWidget(self.btn(text, slot))
        transport.addWidget(self.play_btn)
        for text, slot in [("frame ▶", lambda: self.step(1)), ("+1s", lambda: self.skip(1000)),
                           ("+10s", lambda: self.skip(10000))]:
            transport.addWidget(self.btn(text, slot))
        transport.addStretch()
        transport.addWidget(self.fps)

        seek_row = QHBoxLayout()
        seek_row.addWidget(self.slider, 1)
        seek_row.addWidget(self.time_label)

        files_row = QHBoxLayout()
        self.video_name = QLabel("No video")
        self.srt_name = QLabel("No SRT")
        files_row.addWidget(self.btn("Open video…", self.open_video))
        files_row.addWidget(self.video_name, 1)
        files_row.addWidget(self.btn("Open SRT…", self.open_srt))
        files_row.addWidget(self.srt_name, 1)

        left = QVBoxLayout()
        left.addLayout(files_row)
        left.addWidget(self.video, 1)
        left.addWidget(self.sub_label)
        left.addLayout(seek_row)
        left.addLayout(transport)

        # --- right side: search / couplings / export ---
        self.search = QLineEdit()
        self.search.setPlaceholderText("Text to find in the SRT…")
        self.search.textChanged.connect(self.run_search)
        self.search.returnPressed.connect(self.on_search_enter)
        self.hit_info = QLabel("0 hits")
        self.hits_list = QListWidget()
        self.hits_list.setFocusPolicy(Qt.NoFocus)
        self.hits_list.currentRowChanged.connect(self.on_hit_row)

        nav = QHBoxLayout()
        nav.addWidget(self.btn("◀ Previous", lambda: self.move_hit(-1)))
        nav.addWidget(self.btn("Next ▶", lambda: self.move_hit(1)))
        nav.addWidget(self.hit_info, 1)

        self.insert_btn = self.btn("Insert time (couple selected line ↔ current frame)", self.insert_time)

        # speech recognition row
        self.transcribe_btn = self.btn("🎤 Transcribe here", self.transcribe_here)
        self.listen_len = QSpinBox()
        self.listen_len.setRange(3, 28)  # Whisper handles at most 30 s
        self.listen_len.setValue(10)
        self.listen_len.setSuffix(" s")
        self.listen_len.setPrefix("listen ")
        self.listen_len.setFocusPolicy(Qt.ClickFocus)
        self.asr_model = QComboBox()
        self.asr_model.addItems(["whisper-base", "onnx-community/whisper-tiny", "onnx-community/whisper-small"])
        self.asr_model.setFocusPolicy(Qt.ClickFocus)
        self.lang = QComboBox()
        self.lang.setEditable(True)
        self.lang.addItems(["auto", "en", "nl", "de", "fr", "es", "it", "pt", "ru"])
        self.lang.setToolTip("Spoken language code (e.g. en, nl). 'auto' lets the model detect it.")
        self.lang.setFocusPolicy(Qt.ClickFocus)
        asr_row1 = QHBoxLayout()
        asr_row1.addWidget(self.transcribe_btn, 1)
        asr_row1.addWidget(self.listen_len)
        asr_row2 = QHBoxLayout()
        asr_row2.addWidget(self.asr_model, 1)
        asr_row2.addWidget(QLabel("lang"))
        asr_row2.addWidget(self.lang)
        self.heard_label = QLabel("")
        self.heard_label.setWordWrap(True)

        search_box = QGroupBox("1. Find the subtitle line")
        sl = QVBoxLayout(search_box)
        sl.addWidget(self.search)
        sl.addLayout(asr_row1)
        sl.addLayout(asr_row2)
        sl.addWidget(self.heard_label)
        sl.addLayout(nav)
        sl.addWidget(self.hits_list, 1)
        sl.addWidget(self.insert_btn)

        self.table = QTableWidget(0, 4)
        self.table.setHorizontalHeaderLabels(["Cue", "Original", "Video time", "Text"])
        self.table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.table.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.table.setSelectionMode(QAbstractItemView.SingleSelection)
        self.table.setFocusPolicy(Qt.NoFocus)
        self.table.horizontalHeader().setSectionResizeMode(3, QHeaderView.Stretch)
        self.table.verticalHeader().setVisible(False)
        self.table.cellDoubleClicked.connect(self.on_coupling_double_click)

        self.mode = QComboBox()
        self.mode.addItems(["Piecewise linear (exact through every coupling)",
                            "Linear fit (single scale + offset)"])
        self.mode.setFocusPolicy(Qt.ClickFocus)
        self.mode.currentIndexChanged.connect(self.on_mode_changed)

        self.export_btn = self.btn("Export retimed SRT…", self.export)
        self.export_btn.setEnabled(False)

        coup_box = QGroupBox("2. Couplings (double-click to jump)")
        cl = QVBoxLayout(coup_box)
        cl.addWidget(self.table, 1)
        cl.addWidget(self.btn("Remove selected", self.remove_coupling))
        cl.addWidget(self.mode)
        cl.addWidget(self.export_btn)

        right = QVBoxLayout()
        right.addWidget(search_box, 3)
        right.addWidget(coup_box, 2)

        root = QHBoxLayout()
        root.addLayout(left, 3)
        right_w = QWidget()
        right_w.setLayout(right)
        right_w.setMinimumWidth(400)
        root.addWidget(right_w, 1)
        central = QWidget()
        central.setLayout(root)
        self.setCentralWidget(central)
        self.statusBar().showMessage("Open a video and an SRT file to begin.")

        menu = self.menuBar().addMenu("&File")

        def add_action(text, slot, shortcut=None):
            a = QAction(text, self)
            if shortcut:
                a.setShortcut(QKeySequence(shortcut))
            a.triggered.connect(lambda _checked=False: slot())
            menu.addAction(a)

        add_action("Open video…", self.open_video)
        add_action("Open SRT…", self.open_srt)
        menu.addSeparator()
        add_action("Open project…", self.open_project, "Ctrl+O")
        add_action("Save project", self.save_project, "Ctrl+S")
        add_action("Save project as…", self.save_project_as, "Ctrl+Shift+S")
        menu.addSeparator()
        add_action("Export retimed SRT…", self.export, "Ctrl+E")

        for widget in (self.fps, self.listen_len, self.asr_model, self.lang, self.video, self.sub_label):
            widget.installEventFilter(self)
        # Arrow keys land on the inner line edit, not on the spin box or combo itself.
        for widget in (self.fps, self.listen_len, self.lang):
            edit = widget.lineEdit()
            if edit is not None:
                edit.installEventFilter(self)
        # These are part of the session, so a change is saved on its own and not only on close.
        self.fps.valueChanged.connect(lambda *_: self.autosave())
        self.listen_len.valueChanged.connect(lambda *_: self.autosave())
        self.asr_model.currentTextChanged.connect(lambda *_: self.autosave())
        self.lang.currentTextChanged.connect(lambda *_: self.autosave())

    # ---------------- helpers ----------------
    def eventFilter(self, obj, ev):
        # Playback keys stay with the video even after the fps box, language box, or
        # model list has been clicked. The search box is the one place they type.
        if ev.type() == QEvent.Type.KeyPress and obj is not self.search:
            if ev.key() in (Qt.Key_Space, Qt.Key_Left, Qt.Key_Right):
                self.keyPressEvent(ev)
                return True
        if ev.type() == QEvent.Type.MouseButtonPress and obj in (self.video, self.sub_label):
            self.setFocus()
        return super().eventFilter(obj, ev)

    def on_playback_state(self, _state):
        playing = self.player.playbackState() == QMediaPlayer.PlayingState
        self.play_btn.setText("Pause" if playing else "Play")

    def on_player_error(self, error, error_string=""):
        if self._ignore_player_errors or self._closing or not self.video_path:
            return
        if error == QMediaPlayer.Error.NoError:
            return
        self.statusBar().showMessage(error_string or self.player.errorString() or "The video could not be played.")

    def btn(self, text, slot):
        b = QPushButton(text)
        b.setFocusPolicy(Qt.NoFocus)
        b.clicked.connect(slot)
        return b

    # ---------------- files ----------------
    def open_video(self):
        path, _ = QFileDialog.getOpenFileName(
            self, "Open video", "", "Video files (*.mp4 *.mkv *.avi *.mov *.webm *.m4v *.wmv *.ts);;All files (*)")
        if path:
            self._keep_fps = False
            self._pending_seek = None
            self._pending_seek_for = None
            self.load_video(path)
            self.autosave()

    def load_video(self, path):
        self._media_generation += 1
        self.video_path = path
        self.missing_video = None
        self.video_name.setText(Path(path).name)
        self.player.setSource(QUrl.fromLocalFile(path))
        self.player.pause()  # shows the first frame
        self.on_playback_state(self.player.playbackState())

    def _unload_video(self):
        """Drop the loaded video without forgetting a path the caller still wants to keep."""
        self._pending_seek = None
        self._pending_seek_for = None
        self.video_path = None
        self._media_generation += 1
        self._ignore_player_errors = True
        self.player.stop()
        self.player.setSource(QUrl())
        self._ignore_player_errors = False
        self.video_name.setText("No video")
        self.on_playback_state(self.player.playbackState())
        self.slider.setValue(0)
        self.time_label.setText(fmt_clock(0))

    def open_srt(self):
        path, _ = QFileDialog.getOpenFileName(self, "Open SRT", "", "Subtitles (*.srt);;All files (*)")
        if path and self.load_srt(path, remap=self._should_remap_srt(path)):
            self.autosave()

    def _should_remap_srt(self, path):
        """Keep couplings when this is the file the session was waiting for, or the same file again."""
        if not self.couplings and not self.orphans:
            return False
        if same_file(path, self.srt_path) or same_file(path, self.missing_srt):
            return True
        # Restored session whose SRT was missing: choosing the file now should reconnect.
        return self.srt_path is None and bool(self.orphans)

    def load_srt(self, path, remap=False):
        try:
            cues, enc = read_srt(path)
        except Exception as e:  # noqa: BLE001
            QMessageBox.critical(self, "Error", f"Could not read SRT:\n{e}")
            return False
        # Snapshot before replacing cues: indices in the snapshot refer to the old list.
        items = self._coupling_items() if remap else None
        self._media_generation += 1
        self.cues, self.srt_enc = cues, enc
        self.srt_path = path
        self.missing_srt = None
        self.srt_name.setText(f"{Path(path).name} ({len(cues)} cues)")
        if items is None:
            self.couplings.clear()
            self.orphans = []
        else:
            self._apply_coupling_items(items)
        self.recompute()
        self.run_search()
        return True

    def on_media_status(self, status):
        if status == QMediaPlayer.MediaStatus.InvalidMedia:
            self._pending_seek = None
            self._pending_seek_for = None
            return
        if self._pending_seek is None or status not in (
                QMediaPlayer.MediaStatus.LoadedMedia, QMediaPlayer.MediaStatus.BufferedMedia):
            return
        # A seek remembered for a video that never finished loading must not jump the next file.
        if self._pending_seek_for not in (None, self.video_path):
            self._pending_seek = None
            self._pending_seek_for = None
            return
        self.player.setPosition(self._pending_seek)
        self._pending_seek = None
        self._pending_seek_for = None

    def on_mode_changed(self, *_):
        self.recompute()
        self.autosave()

    # ---------------- project save / load ----------------
    def _stored_position(self):
        """Position to write into a project. The player reads 0 until a restored seek lands,
        and also after the video file is missing, so those cases keep the saved position."""
        if self._pending_seek is not None and self._pending_seek_for in (None, self.video_path):
            return self._pending_seek
        if self.video_path:
            return self.player.position()
        return self._remembered_position

    def project_data(self):
        couplings = [{"cue": i, "srt_start": self.cues[i].start, "text": self.cues[i].text, "video_ms": v}
                     for i, v in sorted(self.couplings.items())]
        return {
            "version": 1,
            "video": self.video_path or self.missing_video,
            "srt": self.srt_path or self.missing_srt,
            "position_ms": self._stored_position(),
            "fps": self.fps.value(),
            "mode": self.mode.currentIndex(),
            "asr_model": self.asr_model.currentText(),
            "language": self.lang.currentText(),
            "listen_s": self.listen_len.value(),
            "couplings": couplings + self.orphans,
        }

    def _coupling_items(self):
        items = [{"cue": i, "srt_start": self.cues[i].start, "text": self.cues[i].text, "video_ms": v}
                 for i, v in self.couplings.items()]
        return items + list(self.orphans)

    def _apply_coupling_items(self, items):
        self.couplings = {}
        self.orphans = []
        if not isinstance(items, list):
            return
        for item in items:
            if not isinstance(item, dict):
                continue
            try:
                video_ms = int(item["video_ms"])
            except (KeyError, TypeError, ValueError):
                self.orphans.append(item)
                continue
            idx = find_cue_index(self.cues, item)
            if idx is None:
                self.orphans.append(item)
            else:
                self.couplings[idx] = video_ms

    def apply_project(self, d):
        problems = []
        self._restoring = True
        self._media_generation += 1
        try:
            self.cues, self.srt_path, self.couplings, self.orphans = [], None, {}, []
            self.missing_srt = self.missing_video = None
            srt, video = d.get("srt"), d.get("video")
            try:
                self._remembered_position = max(0, int(d.get("position_ms", 0) or 0))
            except (TypeError, ValueError):
                self._remembered_position = 0
            if srt:
                if Path(srt).is_file():
                    if not self.load_srt(srt):
                        self.missing_srt = srt
                        self.srt_name.setText(f"Missing: {Path(srt).name}")
                        problems.append(f"Could not read SRT: {srt}")
                else:
                    self.missing_srt = srt
                    self.srt_name.setText(f"Missing: {Path(srt).name}")
                    self.sub_label.setText("")
                    problems.append(f"SRT not found: {srt}")
            else:
                self.srt_name.setText("No SRT")
                self.sub_label.setText("")
            if video:
                if Path(video).is_file():
                    self._keep_fps = "fps" in d
                    self._pending_seek = self._remembered_position or None
                    self._pending_seek_for = video
                    self.load_video(video)
                else:
                    self._unload_video()
                    self.missing_video = video
                    self.video_name.setText(f"Missing: {Path(video).name}")
                    problems.append(f"Video not found: {video}")
            else:
                self._unload_video()
            try:
                if "fps" in d:
                    self.fps.setValue(float(d["fps"]))
            except (TypeError, ValueError):
                pass
            try:
                mode = int(d.get("mode", 0))
            except (TypeError, ValueError):
                mode = 0
            if not 0 <= mode < self.mode.count():
                mode = 0
            self.mode.setCurrentIndex(mode)
            self.asr_model.setCurrentText(str(d.get("asr_model", self.asr_model.currentText())))
            self.lang.setCurrentText(str(d.get("language", "auto")))
            try:
                self.listen_len.setValue(int(d.get("listen_s", 10)))
            except (TypeError, ValueError):
                pass
            self._apply_coupling_items(d.get("couplings", []))
        finally:
            self._restoring = False
        if self.orphans:
            problems.append(f"{len(self.orphans)} coupling(s) could not be matched to the SRT "
                            "(kept in the project, but not used)")
        kind = coupling_problem((self.cues[i].start, v) for i, v in self.couplings.items())
        if kind == "same-start":
            problems.append("two couplings share a subtitle start time but different video times")
        elif kind == "order":
            problems.append("couplings are not in the same order in the SRT and the video")
        self.recompute()
        self.run_search()
        return problems

    def _write_json(self, path, data):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(path.suffix + ".tmp")
        tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
        os.replace(tmp, path)

    def autosave(self):
        if self._restoring:
            return
        data = self.project_data()
        if not (data["video"] or data["srt"]):
            return
        try:
            self._write_json(SESSION_FILE, data)
        except OSError:
            pass

    def load_last_session(self):
        try:
            d = json.loads(SESSION_FILE.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return
        problems = self.apply_project(d)
        msg = "Restored last session."
        if problems:
            msg += "  " + "; ".join(problems)
        self.statusBar().showMessage(msg)

    def _set_title(self):
        self.setWindowTitle("SRT Retimer" + (f" — {self.project_path.name}" if self.project_path else ""))

    def save_project_as(self):
        start = str(self.project_path) if self.project_path else str(
            Path(self.srt_path).with_suffix(".srtproj")) if self.srt_path else "project.srtproj"
        path, _ = QFileDialog.getSaveFileName(self, "Save project", start, "SRT Retimer project (*.srtproj)")
        if path:
            if not path.lower().endswith(".srtproj"):
                path += ".srtproj"
            self.project_path = Path(path)
            self.save_project()

    def save_project(self):
        if self.project_path is None:
            return self.save_project_as()
        try:
            self._write_json(self.project_path, self.project_data())
        except OSError as e:
            QMessageBox.critical(self, "Error", f"Could not save project:\n{e}")
            return
        self._set_title()
        self.statusBar().showMessage(f"Project saved to {self.project_path}")

    def open_project(self):
        path, _ = QFileDialog.getOpenFileName(self, "Open project", "", "SRT Retimer project (*.srtproj);;All files (*)")
        if not path:
            return
        try:
            d = json.loads(Path(path).read_text(encoding="utf-8"))
        except (OSError, ValueError) as e:
            QMessageBox.critical(self, "Error", f"Could not read project:\n{e}")
            return
        problems = self.apply_project(d)
        self.project_path = Path(path)
        self._set_title()
        self.autosave()
        self.statusBar().showMessage(f"Opened {Path(path).name}" + ("  " + "; ".join(problems) if problems else ""))

    # ---------------- playback ----------------
    def toggle_play(self):
        if self.player.playbackState() == QMediaPlayer.PlayingState:
            self.player.pause()
        else:
            self.player.play()

    def skip(self, delta_ms):
        self.player.setPosition(max(0, min(self.player.duration(), self.player.position() + delta_ms)))

    def step(self, frames):
        self.player.pause()
        self.on_playback_state(self.player.playbackState())
        fps = self.fps.value()
        idx = round(self.player.position() * fps / 1000.0) + frames
        # +1 ms so we land just inside the frame rather than on a rounding edge
        self.player.setPosition(max(0, int(idx * 1000.0 / fps) + 1))

    def on_metadata(self):
        if self._keep_fps:
            return
        try:
            v = float(self.player.metaData().value(QMediaMetaData.Key.VideoFrameRate))
            if v > 0:
                self.fps.setValue(v)
        except (TypeError, ValueError):
            pass

    def on_position(self, pos):
        dur = self.player.duration()
        if dur > 0 and dur != self.slider.maximum():
            self.slider.setRange(0, dur)
        if not self.slider.isSliderDown():
            self.slider.setValue(pos)
        self.time_label.setText(fmt_clock(pos))
        self.show_subtitle(pos)

    def show_subtitle(self, pos):
        texts = [TAG_RE.sub("", self.cues[i].text) for i, (s, e) in enumerate(self.mapped) if s <= pos <= e]
        self.sub_label.setText("\n".join(texts))

    def keyPressEvent(self, ev):
        k, mod = ev.key(), ev.modifiers()
        if k == Qt.Key_Space:
            self.toggle_play()
        elif k in (Qt.Key_Left, Qt.Key_Right):
            sign = -1 if k == Qt.Key_Left else 1
            if mod & Qt.ControlModifier:
                self.skip(sign * 10000)
            elif mod & Qt.ShiftModifier:
                self.skip(sign * 1000)
            else:
                self.step(sign)
        else:
            super().keyPressEvent(ev)

    # ---------------- mapping ----------------
    def current_mapper(self):
        anchors = [(self.cues[i].start, v) for i, v in self.couplings.items()]
        return build_mapper(anchors, "linear" if self.mode.currentIndex() == 1 else "piecewise")

    def recompute(self):
        m = self.current_mapper()
        self.mapped = [(m(c.start), m(c.end)) for c in self.cues]
        self.refresh_table()
        self.export_btn.setEnabled(len(self.couplings) >= 2 and bool(self.cues))
        self.show_subtitle(self.player.position())

    def refresh_table(self):
        self.table.setRowCount(0)
        for idx in sorted(self.couplings):
            c = self.cues[idx]
            r = self.table.rowCount()
            self.table.insertRow(r)
            vals = [str(idx + 1), fmt_clock(c.start), fmt_clock(self.couplings[idx]), oneline(c.text, 40)]
            for col, v in enumerate(vals):
                it = QTableWidgetItem(v)
                it.setData(Qt.UserRole, idx)
                self.table.setItem(r, col, it)

    # ---------------- search ----------------
    def run_search(self, *_):
        q = self.search.text().strip().casefold()
        self.set_hits([i for i, c in enumerate(self.cues) if q and q in TAG_RE.sub("", c.text).casefold()])

    def set_hits(self, hits, preselect=None, extras=None):
        """Show a list of cue indices as hits. Without `preselect`, picks the one nearest the playhead."""
        self.hits = hits
        extras = extras or {}
        self.hits_list.blockSignals(True)
        self.hits_list.clear()
        for i in hits:
            tail = f"   [{extras[i]}]" if i in extras else ""
            self.hits_list.addItem(f"#{i + 1}  {fmt_clock(self.cues[i].start)}  {oneline(self.cues[i].text)}{tail}")
        self.hits_list.blockSignals(False)
        self.hit_pos = -1
        if hits:
            if preselect is None:
                pos = self.player.position()
                preselect = min(range(len(hits)), key=lambda k: abs(self.mapped[hits[k]][0] - pos))
            self.hit_pos = preselect
            self.hits_list.setCurrentRow(preselect)
        self.update_hit_info()

    # ---------------- speech recognition ----------------
    def transcribe_here(self):
        if not self.video_path or not self.cues:
            self.statusBar().showMessage("Open a video and an SRT first.")
            return
        if self.worker is not None and self.worker.isRunning():
            return
        # start 1 s before the playhead: you normally pause right where a line begins
        start = max(0.0, self.player.position() / 1000.0 - 1.0)
        lang = self.lang.currentText().strip().lower()
        worker = TranscribeWorker(
            self.asr_models, self.asr_model.currentText(), None if lang in ("", "auto") else lang,
            self.video_path, start, float(self.listen_len.value()), self.cues)
        # Results are only applied if this video and SRT are still the ones that were open.
        worker.generation = self._media_generation
        worker.source_video = self.video_path
        self.worker = worker
        worker.finished.connect(self._on_worker_finished)
        worker.finished.connect(worker.deleteLater)
        worker.status.connect(self.statusBar().showMessage)
        worker.done.connect(self.on_asr_done)
        worker.failed.connect(self.on_asr_failed)
        self.transcribe_btn.setEnabled(False)
        self.heard_label.setText("")
        worker.start()

    def _on_worker_finished(self):
        self._forget_worker(self.sender())

    def _forget_worker(self, worker):
        if self.worker is worker:
            self.worker = None

    def _asr_is_current(self, worker, check_video=False):
        if self._closing or worker is None:
            return False
        if getattr(worker, "generation", -1) != self._media_generation:
            return False
        if check_video and getattr(worker, "source_video", None) != self.video_path:
            return False
        return True

    def on_asr_done(self, text, results):
        worker = self.sender()
        if not self._asr_is_current(worker, check_video=True):
            self.transcribe_btn.setEnabled(True)
            if not self._closing:
                self.statusBar().showMessage("Transcription discarded because the open files changed.")
            return
        self.transcribe_btn.setEnabled(True)
        self.heard_label.setText(f"Heard: {text or '(nothing recognised)'}")
        if not results:
            self.set_hits([])
            self.statusBar().showMessage("No subtitle line resembles what was heard. "
                                         "Try a longer listen time or type a search manually.")
            return
        score = lambda r: r[1] * r[2]  # noqa: E731  (ratio * matched characters)
        best = max(results, key=score)
        keep = sorted(r for r in results if score(r) >= 0.4 * score(best))
        # the line you paused on is the first one of the best-matching cluster of consecutive cues
        cluster = [k for k, r in enumerate(keep) if abs(r[0] - best[0]) <= 10]
        self.set_hits([r[0] for r in keep], preselect=cluster[0],
                      extras={r[0]: f"{r[1]:.0%}" for r in keep})
        self.statusBar().showMessage(f"{len(keep)} matching line(s). Check the preselected one, "
                                     "then click Insert time.")

    def on_asr_failed(self, msg):
        worker = self.sender()
        self.transcribe_btn.setEnabled(True)
        if not self._asr_is_current(worker):
            return
        self.statusBar().showMessage("Transcription failed.")
        QMessageBox.warning(self, "Transcription failed", msg)

    def closeEvent(self, ev):
        self._closing = True
        self.autosave()
        worker = self.worker
        if worker is not None:
            for sig in (worker.status, worker.done, worker.failed):
                try:
                    sig.disconnect()
                except (RuntimeError, TypeError):
                    pass
            if worker.isRunning():
                try:
                    worker.finished.disconnect(worker.deleteLater)
                except (RuntimeError, TypeError):
                    pass
                # terminate() can crash while ONNX is inside native code.
                worker.wait(4000)
            if worker.isRunning():
                _DETACHED_WORKERS.append(worker)
        super().closeEvent(ev)

    def on_search_enter(self):
        self.run_search()
        self.search.clearFocus()
        self.setFocus()  # so Space / arrow keys control the video again

    def move_hit(self, d):
        if self.hits:
            self.hit_pos = (self.hit_pos + d) % len(self.hits)
            self.hits_list.setCurrentRow(self.hit_pos)
            self.update_hit_info()

    def on_hit_row(self, row):
        if row >= 0:
            self.hit_pos = row
            self.update_hit_info()

    def update_hit_info(self):
        if self.hits and self.hit_pos >= 0:
            self.hit_info.setText(f"Hit {self.hit_pos + 1}/{len(self.hits)}")
        else:
            self.hit_info.setText("0 hits")

    # ---------------- couplings ----------------
    def insert_time(self):
        if not self.hits or self.hit_pos < 0:
            self.statusBar().showMessage("Search for a subtitle line and select a hit first.")
            return
        if self.video_path is None:
            self.statusBar().showMessage("Open a video first.")
            return
        idx = self.hits[self.hit_pos]
        self.couplings[idx] = self.player.position()
        self.recompute()
        self.autosave()
        msg = (f"Coupled cue #{idx + 1} ({fmt_clock(self.cues[idx].start)}) "
               f"↔ video {fmt_clock(self.player.position())}")
        kind = coupling_problem((self.cues[i].start, v) for i, v in self.couplings.items())
        if kind == "same-start":
            msg += "  Export will refuse this until the other coupling with this start time is removed."
        elif kind == "order":
            msg += "  Export will refuse this until the couplings are back in order."
        self.statusBar().showMessage(msg)

    def remove_coupling(self):
        row = self.table.currentRow()
        if row >= 0:
            self.couplings.pop(self.table.item(row, 0).data(Qt.UserRole), None)
            self.recompute()
            self.autosave()

    def on_coupling_double_click(self, row, _col):
        idx = self.table.item(row, 0).data(Qt.UserRole)
        self.player.setPosition(self.couplings[idx])

    # ---------------- export ----------------
    def export(self):
        if len(self.couplings) < 2 or not self.cues or not self.srt_path:
            self.statusBar().showMessage("Add at least two couplings before exporting.")
            return
        kind = coupling_problem((self.cues[i].start, v) for i, v in self.couplings.items())
        if kind:
            QMessageBox.warning(self, "Inconsistent couplings", COUPLING_PROBLEM_TEXT[kind])
            return
        default = str(Path(self.srt_path).with_name(Path(self.srt_path).stem + "_retimed.srt"))
        path, _ = QFileDialog.getSaveFileName(self, "Save retimed SRT", default, "Subtitles (*.srt)")
        if not path:
            return
        if same_file(path, self.srt_path):
            QMessageBox.warning(self, "Original file left unchanged",
                                "Choose a different file name. The original SRT is never modified.")
            return
        new = retime_cues(self.cues, self.current_mapper())
        try:
            write_srt(path, new, self.srt_enc)
        except OSError as e:
            QMessageBox.critical(self, "Error", f"Could not write SRT:\n{e}")
            return
        dropped = len(self.cues) - len(new)
        msg = f"Saved {len(new)} cues to {Path(path).name}"
        if dropped:
            msg += f" ({dropped} cue(s) fell before 0:00 and were dropped)"
        self.statusBar().showMessage(msg)


def main():
    app = QApplication(sys.argv)
    w = MainWindow()
    w.resize(1300, 760)
    w.show()
    w.load_last_session()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
