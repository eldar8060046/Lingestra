"""The big 'main view' on the left: live camera <-> skeleton stage (playback / review of a clip).

Modes: 'live' (camera), 'capture' (camera + big overlay while teaching a sign), 'playback'
(skeleton animation of a library sign or phrase), 'review' (captured clip looping with
Keep / Retake / Discard). All text shown here may come from the user and is plain text.
"""
from dataclasses import dataclass, field

import numpy as np
from PySide6.QtCore import QElapsedTimer, QEvent, QSize, QTimer, Qt, Signal
from PySide6.QtGui import QIcon, QKeySequence, QPixmap, QShortcut
from PySide6.QtWidgets import (QButtonGroup, QComboBox, QFrame, QGridLayout, QHBoxLayout, QLabel,
                               QLineEdit, QProgressBar, QPushButton, QStackedWidget, QVBoxLayout, QWidget)

from . import theme
from .widgets import (CAMERA_MIN, CameraView, SkeletonCanvas, auto_direction, btn, mirror_button, plain_label, TickBox)

FPS = 25.0
GAP_FRAMES = 6            # hold on the last pose between words / loops
MAX_CHIPS = 8
SPEEDS = ((0.5, "Slow"), (1.0, "Normal"), (2.0, "Fast"))


# The stage is dark in BOTH themes, so state colours drawn on it come from the dark palette
# (the light theme's warning / success / danger text colours are for light surfaces).
_ON_STAGE = {"warning": "warning_text", "success": "success_text", "danger": "danger_text"}


def on_stage(color):
    """Colour for text drawn on the dark stage. color: 'warning' | 'success' | 'danger' (readable on the stage in
    either theme), any other colour token (used as is) or a raw colour string (passed through)."""
    if color in _ON_STAGE:
        return theme.tokens("dark")[_ON_STAGE[color]]
    if color in theme.TOKEN_NAMES:
        return theme.c(color)
    return color or theme.c("stage_text")


def field_height(edit, height, extra=""):
    """Make a line edit / combo box exactly `height` px tall. (The app stylesheet gives inputs a min-height that beats
    setMinimumHeight, so the height is set the same way: content + 2 px border + 14 px padding.) extra = more QSS."""
    theme.style(edit, "min-height:%dpx;%s" % (height - 16, extra))


def _bold(*buttons):
    """One weight for a row of buttons (the app stylesheet gives each kind its own)."""
    for b in buttons:
        theme.style(b, "font-weight:600;")


class _CurrentPageStack(QStackedWidget):
    """QStackedWidget whose size hints follow the page on show only: the tall playback page must not keep the live
    camera from shrinking to a small always-on-top window."""

    def __init__(self):
        super().__init__()
        self.currentChanged.connect(lambda _i: self.updateGeometry())

    def minimumSizeHint(self):
        w = self.currentWidget()
        return w.minimumSizeHint() if w is not None else super().minimumSizeHint()

    def sizeHint(self):
        w = self.currentWidget()
        return w.sizeHint() if w is not None else super().sizeHint()


class StageCamera(CameraView):
    """The camera picture; a centred 'waiting' state (self.placeholder) shows until the first picture arrives."""

    def __init__(self):
        super().__init__()
        self.placeholder = None
        self.idle = True
        self.on_idle_changed = None

    def update_view(self, frame_bgr, lm):
        super().update_view(frame_bgr, lm)
        idle = frame_bgr is None and lm is None
        if idle != self.idle:
            self.idle = idle
            if self.on_idle_changed:
                self.on_idle_changed()


@dataclass
class Segment:
    title: str
    frames: np.ndarray
    subtitle: str = ""


class MainStage(QWidget):
    back_to_live = Signal()
    take_changed = Signal(int)
    keep = Signal(str)
    retake = Signal()
    discard = Signal()
    capture_retry = Signal()
    capture_cancel = Signal()
    segment_changed = Signal(int, str)
    finished = Signal()
    mirror_toggled = Signal(bool)        # the user pressed a mirror button

    def __init__(self, parent=None):
        super().__init__(parent)
        self.mode = "live"
        self.segs: list[Segment] = []
        self.si = 0; self.pos = 0.0; self.speed = 1.0; self.playing = False
        self.mirror = True
        self._clock = QElapsedTimer()
        self._timer = QTimer(self); self._timer.setInterval(33); self._timer.timeout.connect(self._on_timer)
        lay = QVBoxLayout(self); lay.setContentsMargins(0, 0, 0, 0)
        self.stack = _CurrentPageStack(); lay.addWidget(self.stack)
        self._build_camera_page()
        self._build_skeleton_page()
        self.set_mirror(True)
        for key, fn in (("K", self._do_keep), ("T", self._do_retake), ("D", self._do_discard),
                        ("Alt+K", self._do_keep), ("Alt+T", self._do_retake), ("Alt+D", self._do_discard)):
            QShortcut(QKeySequence(key), self, activated=fn)

    # ------------------------------------------------------------------ mirror (display only)
    def set_mirror(self, on):
        """Flip everything shown here (camera + overlay, skeleton playback / review). Never touches data."""
        on = bool(on); self.mirror = on
        self.camera.set_mirror(on); self.canvas.set_mirror(on)
        for b in (self.mirror_btn, self.mirror_btn2):
            b.blockSignals(True); b.setChecked(on); b.blockSignals(False); b.refresh()
        self._update_note()

    def _user_mirror(self, on):
        self.set_mirror(on); self.mirror_toggled.emit(bool(on))

    # ------------------------------------------------------------------ construction
    def _build_camera_page(self):
        page = QWidget(); g = QGridLayout(page); g.setContentsMargins(0, 0, 0, 0)
        self.camera = StageCamera(); g.addWidget(self.camera, 0, 0)
        self.camera.on_idle_changed = self._sync_idle
        # centred waiting state: shown until the first camera picture arrives
        self.idle_state = QWidget(); iv = QVBoxLayout(self.idle_state); iv.setContentsMargins(0, 0, 0, 0); iv.setSpacing(16)
        self.idle_icon = QLabel(); self.idle_icon.setFixedSize(96, 96); self.idle_icon.setAlignment(Qt.AlignCenter)
        theme.style(self.idle_icon, "background:{stage_text@10}; border-radius:48px;")
        theme.bind(self.idle_icon, lambda w: w.setPixmap(theme.icon("camera", "stage_text", 48)))
        self.idle_text = plain_label("Your camera picture will appear here.", wrap=True,
                                     style="font-size:{fs_body_lg}px;color:{stage_text@75};")
        self.idle_text.setAlignment(Qt.AlignCenter)
        iv.addWidget(self.idle_icon, 0, Qt.AlignHCenter); iv.addWidget(self.idle_text)
        self.idle_state.setMaximumWidth(400); self.idle_state.setAttribute(Qt.WA_TransparentForMouseEvents)
        g.addWidget(self.idle_state, 0, 0, Qt.AlignCenter)
        self.camera.placeholder = self.idle_state
        # the mirror switch floats in the corner, inset from the stage edge (8 px grid)
        corner = self._corner = QWidget(); cl = QHBoxLayout(corner); cl.setContentsMargins(0, 16, 16, 0)
        self.mirror_btn = mirror_button(); self.mirror_btn.toggled.connect(self._user_mirror)
        cl.addWidget(self.mirror_btn)
        g.addWidget(corner, 0, 0, Qt.AlignTop | Qt.AlignRight)
        g.setRowMinimumHeight(0, 0)
        self.overlay = QFrame(); self.overlay.setObjectName("overlay")
        ol = QVBoxLayout(self.overlay); ol.setContentsMargins(40, 24, 40, 24); ol.setSpacing(12)
        self.ov_big = plain_label("")
        self.ov_big.setAlignment(Qt.AlignCenter)
        self.ov_sub = plain_label("", wrap=True)
        self.ov_sub.setAlignment(Qt.AlignCenter)
        row = QHBoxLayout(); row.setSpacing(8)
        self.ov_retry = btn("Try again", "primary", theme.CONTROL["lg"]); self.ov_cancel = btn("Cancel", "", theme.CONTROL["lg"])
        for b in (self.ov_retry, self.ov_cancel):
            b.setMinimumWidth(120); row.addWidget(b)
        _bold(self.ov_retry, self.ov_cancel)
        self.ov_retry.clicked.connect(self.capture_retry); self.ov_cancel.clicked.connect(self.capture_cancel)
        ol.addWidget(self.ov_big); ol.addWidget(self.ov_sub); ol.addLayout(row)
        g.addWidget(self.overlay, 0, 0, Qt.AlignCenter)
        self.overlay.setMaximumWidth(640)
        self._ov_color, self._ov_compact = "stage_text", False
        self._ov_scale = 1.0                     # < 1 when the camera is smaller than 480 x 360 (see _fit_camera_overlays)
        self.camera.installEventFilter(self)
        self._style_overlay()
        theme.bind(self.overlay, lambda w: self._style_overlay())
        self.overlay.hide()
        self.stack.addWidget(page); self.camera_page = page
        self._sync_idle()

    def _sync_idle(self):
        ov = self.overlay.isVisibleTo(self.camera_page)
        self.idle_state.setVisible(self.camera.idle and not ov)
        self.mirror_btn.setVisible(not (ov and self.mirror_btn._compact))   # a small camera: the overlay card needs the room

    def _style_overlay(self):
        """(Re)apply the capture overlay look: a dark scrim card on the stage, text in the stage colours."""
        compact = self._ov_compact
        k = self._ov_scale
        theme.style(self.overlay, "QFrame#overlay{background:{stage_bg@%d};border:1px solid {stage_text@16};"
                                  "border-radius:{radius_lg}px;} QLabel{background:transparent;}" % (82 if compact else 90))
        theme.style(self.ov_big, "font-size:%dpx;font-weight:bold;color:%s;background:transparent;"
                    % (max(14, round((40 if compact else 110) * k)), on_stage(self._ov_color)))
        theme.style(self.ov_sub, "font-size:%dpx;color:{stage_text};background:transparent;"
                    % max(11, round((20 if compact else 26) * k)))

    def eventFilter(self, o, ev):
        if o is self.camera and ev.type() == QEvent.Resize:
            self._fit_camera_overlays()
        return False

    def _fit_camera_overlays(self):
        """Everything drawn over the camera (the capture overlay, the Mirror badge) scales down with a small camera
        window, so the text stays readable and nothing is cut off (the full size from 480 x 360 up)."""
        sz = self.camera.size()
        k = max(0.5, min(1.0, sz.width() / 480.0, sz.height() / 360.0))
        k = round(k * 20) / 20.0                                   # steps of 5 %: no restyle on every pixel
        self.mirror_btn.set_compact(k < 0.8); self._sync_idle()
        self._corner.layout().setContentsMargins(0, round(16 * max(k, .5)), round(16 * max(k, .5)), 0)
        if k == self._ov_scale:
            return
        self._ov_scale = k
        ol = self.overlay.layout()
        ol.setContentsMargins(round(40 * k), round(24 * k), round(40 * k), round(24 * k)); ol.setSpacing(round(12 * k))
        for b in (self.ov_retry, self.ov_cancel):
            b.setMinimumWidth(round(120 * k))
        self._style_overlay(); self._sync_overlay_heights()

    def _sync_overlay_heights(self):
        h = theme.CONTROL["md"] if self._ov_compact else theme.CONTROL["lg"]
        self.ov_cancel.setMinimumHeight(max(30, round(h * max(self._ov_scale, .75))))
        self.ov_retry.setMinimumHeight(max(30, round(theme.CONTROL["lg"] * max(self._ov_scale, .75))))

    def _build_skeleton_page(self):
        page = QWidget(); v = QVBoxLayout(page); v.setContentsMargins(0, 0, 0, 0); v.setSpacing(theme.SPACE[1])
        self.title = plain_label("", wrap=True, style="font-size:32px;font-weight:bold;color:{text};")
        self.title.setMinimumHeight(44)
        self.subtitle = plain_label("", wrap=True, style="font-size:{fs_title}px;color:{text_muted};")
        self.chips_row = QHBoxLayout(); self.chips_row.setSpacing(theme.SPACE[1]); self._chips = []
        self.canvas = SkeletonCanvas(); self.canvas.setMinimumSize(*CAMERA_MIN)
        self.progress = QProgressBar(); self.progress.setRange(0, 1000); self.progress.setTextVisible(False)
        self.progress.setFixedHeight(8)
        v.addWidget(self.title); v.addWidget(self.subtitle); v.addLayout(self.chips_row)
        v.addWidget(self.canvas, 1); v.addWidget(self.progress)

        # playback controls: one row of 40 px controls (play, speeds, repeat, take) and one with mirror + back
        md = theme.CONTROL["md"]
        self.controls = QWidget(); cv = QVBoxLayout(self.controls); cv.setContentsMargins(0, 0, 0, 0); cv.setSpacing(theme.SPACE[1])
        c = QHBoxLayout(); c.setSpacing(theme.SPACE[1]); cv.addLayout(c)
        c2 = QHBoxLayout(); c2.setSpacing(theme.SPACE[1]); cv.addLayout(c2)
        self.play_btn = btn("Pause", "", md); self.play_btn.setMinimumWidth(96)
        self.play_btn.clicked.connect(self.toggle_play)
        c.addWidget(self.play_btn)
        self.speed_group = QButtonGroup(self); self.speed_btns = {}
        for sp, name in SPEEDS:
            b = btn(name, "seg", md); b.setCheckable(True); b.setChecked(sp == 1.0)
            b.setToolTip({0.5: "Half speed", 1.0: "Normal speed", 2.0: "Double speed"}[sp])
            self.speed_group.addButton(b); self.speed_btns[sp] = b; c.addWidget(b)
            b.clicked.connect(lambda _=False, s=sp: self.set_speed(s))
        self.loop_box = TickBox("Repeat"); self.loop_box.setChecked(True); c.addWidget(self.loop_box)
        self.take_box = QComboBox(); field_height(self.take_box, md); self.take_box.setVisible(False)
        self.take_box.currentIndexChanged.connect(self._on_take); c.addWidget(self.take_box)
        c.addStretch(1)
        self.mirror_btn2 = self._playback_mirror_button()
        self.mirror_btn2.toggled.connect(self._user_mirror); c2.addWidget(self.mirror_btn2); c2.addStretch(1)
        self.back_btn = btn("Back to camera", "primary", md, tip="Esc"); self.back_btn.setMinimumWidth(190)
        self.back_btn.clicked.connect(self.go_live); c2.addWidget(self.back_btn)
        v.addWidget(self.controls)

        # review bar (captured clip): name field + Keep (primary) / Try again (default) / Delete (danger outline),
        # all the same height, width and weight
        lg = theme.CONTROL["lg"]
        self.review = QWidget(); r = QHBoxLayout(self.review); r.setContentsMargins(0, 0, 0, 0); r.setSpacing(theme.SPACE[1])
        self.name_edit = QLineEdit(); self.name_edit.setPlaceholderText("Type the word for this sign")
        self.name_edit.setMaxLength(80)
        field_height(self.name_edit, lg, "font-size:{fs_title}px;")
        self.name_edit.textChanged.connect(lambda t: auto_direction(self.name_edit, t))
        self.name_edit.returnPressed.connect(self._do_keep)
        self.b_keep = btn("Keep", "primary", lg, tip="K - keep this recording")
        self.b_retake = btn("Try again", "", lg, tip="T - record it again")
        self.b_discard = btn("Delete", "danger", lg, tip="D - throw this recording away")
        for b in (self.b_keep, self.b_retake, self.b_discard):
            b.setMinimumWidth(112)
        _bold(self.b_keep, self.b_retake, self.b_discard)
        self.b_keep.clicked.connect(self._do_keep); self.b_retake.clicked.connect(self._do_retake)
        self.b_discard.clicked.connect(self._do_discard)
        r.addWidget(self.name_edit, 1)
        for b in (self.b_keep, self.b_retake, self.b_discard):
            r.addWidget(b)
        v.addWidget(self.review)
        self.review_msg = plain_label("", wrap=True, style="color:{danger_text};font-size:{fs_body_lg}px;")
        v.addWidget(self.review_msg)
        self.note = plain_label("", wrap=True, style="color:{text_muted};font-size:{fs_body}px;")
        v.addWidget(self.note)
        self.review.hide(); self.review_msg.hide()
        self.stack.addWidget(page); self.skeleton_page = page

    @staticmethod
    def _playback_mirror_button():
        """The mirror switch under the playback view: a themed toggle (selected = the accent) in the control row."""
        b = mirror_button()
        theme.style(b, "QPushButton{background:{surface};color:{text};border:1px solid {border_strong};"
                       "border-radius:{radius_md}px;padding:4px 16px;font-size:{fs_body}px;font-weight:600;}"
                       "QPushButton:hover{background:{surface_hover};}"
                       "QPushButton:checked{background:{primary_tint};color:{primary_text};border:1px solid {primary};}"
                       "QPushButton:checked:hover{background:{primary_tint};}")
        b.setMinimumHeight(theme.CONTROL["md"])
        base = b.refresh

        def refresh(*_):
            base()
            b.setIcon(QIcon(theme.icon("mirror", "primary_text" if b.isChecked() else "text", 28)))
        b.refresh = refresh
        b.toggled.connect(refresh); refresh()
        return b

    def _update_note(self):
        self.note.setText("Your camera is still listening in the background."
                          + ("  Shown like a mirror - copy it just as you see it." if self.mirror else ""))

    # ------------------------------------------------------------------ live / capture
    def go_live(self):
        was = self.mode
        self._stop_clock()
        self.mode = "live"; self.segs = []
        self.overlay.hide(); self._sync_idle()
        self.stack.setCurrentWidget(self.camera_page)
        if was != "live":
            self.back_to_live.emit()

    def show_capture(self):
        """Camera + overlay while the signer is being recorded."""
        self._stop_clock()
        self.mode = "capture"
        self.stack.setCurrentWidget(self.camera_page)
        self.set_overlay("", "Starting...")

    def set_overlay(self, big, sub, color="stage_text", retry=False, compact=False):
        """compact = small banner at the top so the signer can still see themselves while recording.
        color: 'warning' | 'success' | 'danger' | a colour token | a raw colour (see on_stage)."""
        self._ov_color, self._ov_compact = color, bool(compact)
        self.ov_big.setText(big); self.ov_big.setVisible(bool(big))
        self.ov_sub.setText(sub)
        self.ov_retry.setVisible(retry)
        self._sync_overlay_heights()
        self._style_overlay()
        self.camera_page.layout().setAlignment(self.overlay, (Qt.AlignTop | Qt.AlignHCenter) if compact else Qt.AlignCenter)
        self.overlay.show(); self._sync_idle()

    @property
    def camera_visible(self):
        return self.stack.currentWidget() is self.camera_page

    # ------------------------------------------------------------------ playback
    def play(self, segments, loop=True, takes=1, take=0, autoplay=True):
        """Show the skeleton stage and play the segments back-to-back."""
        self.segs = list(segments)
        if not self.segs:
            return
        self.mode = "playback"
        self.overlay.hide(); self._sync_idle(); self.review.hide(); self.review_msg.hide()
        self.controls.show(); self.note.show(); self._update_note()
        self.loop_box.setChecked(loop)
        self.take_box.blockSignals(True); self.take_box.clear()
        for i in range(takes):
            self.take_box.addItem(f"Example {i + 1} of {takes}")
        self.take_box.setCurrentIndex(min(take, max(takes - 1, 0)))
        self.take_box.blockSignals(False); self.take_box.setVisible(takes > 1)
        self._build_chips()
        self.si, self.pos = 0, 0.0
        self._load_segment()
        self.stack.setCurrentWidget(self.skeleton_page)
        self.set_playing(autoplay)

    def replace_take(self, segment, take):
        """Swap the frames of a single-sign view (take selector) without leaving the stage."""
        self.segs = [segment]; self.si, self.pos = 0, 0.0
        self._load_segment(); self.set_playing(True)

    @staticmethod
    def _chip_qss(on):
        """Word chip under the title: the current word = the accent, the others = quiet and outlined."""
        return ("padding:4px 12px;border-radius:14px;border:1px solid {primary};background:{primary};"
                "color:{on_primary};font-weight:600;" if on else
                "padding:4px 12px;border-radius:14px;border:1px solid {border};background:{surface_hover};"
                "color:{text_muted};")

    def _build_chips(self):
        while self.chips_row.count():                       # chips and the trailing stretch
            self.chips_row.takeAt(0)
        for c in self._chips:
            c.setParent(None); c.deleteLater()
        self._chips = []
        if 1 < len(self.segs) <= MAX_CHIPS:
            for s in self.segs:
                lb = plain_label(s.title); lb.setProperty("on", False)
                self.chips_row.addWidget(lb); self._chips.append(lb)
            self.chips_row.addStretch(1)

    def _load_segment(self):
        seg = self.segs[self.si]
        self.canvas.set_frames(seg.frames); self.canvas.set_index(0)
        self.title.setText(seg.title); auto_direction(self.title, seg.title)
        theme.style(self.title, "font-size:%dpx;font-weight:bold;color:{text};" % (32 if len(seg.title) < 36 else 21))
        sub = seg.subtitle
        if len(self.segs) > 1:
            sub = f"Sign {self.si + 1} of {len(self.segs)}" + (f"  -  {seg.subtitle}" if seg.subtitle else "")
        self.subtitle.setText(sub); self.subtitle.setVisible(bool(sub))
        for i, c in enumerate(self._chips):
            theme.style(c, self._chip_qss(i == self.si))
        self._update_progress()

    def set_playing(self, on):
        self.playing = bool(on)
        self.play_btn.setText("Pause" if self.playing else "Play")
        if self.playing and self.segs:
            self._clock.start(); self._timer.start()
        else:
            self._stop_clock()

    def _stop_clock(self):
        self._timer.stop(); self.playing = False
        self.play_btn.setText("Play")

    def toggle_play(self):
        if self.playing:
            self.set_playing(False)
        else:
            if self.segs and self.pos >= len(self.segs[self.si].frames) - 1 and self._at_end:
                self.si, self.pos = 0, 0.0; self._load_segment()
            self._at_end = False
            self.set_playing(True)

    _at_end = False

    def set_speed(self, s):
        self.speed = float(s)
        if s in self.speed_btns:
            self.speed_btns[s].setChecked(True)

    def _on_take(self, i):
        if i >= 0 and self.mode == "playback":
            self.take_changed.emit(i)

    def _on_timer(self):
        dt = self._clock.restart() / 1000.0
        self.advance(min(dt, 0.25))

    def advance(self, dt):
        """Advance the animation clock by dt seconds (called by the timer; tests call it directly)."""
        if not self.segs or not self.playing:
            return
        self.pos += dt * FPS * self.speed
        loop = self.loop_box.isChecked()
        while True:
            n = len(self.segs[self.si].frames)
            last = self.si == len(self.segs) - 1
            total = n + (GAP_FRAMES if (not last or loop) else 0)
            if self.pos < total:
                break
            self.pos -= total
            if not last:
                self.si += 1; self._load_segment()
                self.segment_changed.emit(self.si, self.segs[self.si].title)
            elif loop:
                self.si = 0; self._load_segment()
                self.segment_changed.emit(self.si, self.segs[self.si].title)
            else:
                self.pos = n - 1; self._at_end = True
                self.canvas.set_index(n - 1); self._update_progress(1.0)
                self.set_playing(False); self.finished.emit()
                return
        self.canvas.set_index(int(self.pos)); self._update_progress()

    def _update_progress(self, forced=None):
        lens = [len(s.frames) for s in self.segs] or [1]
        done = sum(lens[:self.si]) + min(self.pos, lens[self.si])
        frac = forced if forced is not None else done / max(sum(lens), 1)
        self.progress.setValue(int(frac * 1000))

    # ------------------------------------------------------------------ review of a captured clip
    def show_review(self, frames, title, name="", need_name=True, subtitle=""):
        self.segs = [Segment(title, frames, subtitle)]; self.mode = "review"
        self.overlay.hide(); self._sync_idle(); self.controls.hide(); self.note.hide()
        self.review.show(); self.name_edit.setVisible(need_name)
        self.take_box.setVisible(False)
        self.review_msg.clear(); self.review_msg.hide()
        self.loop_box.setChecked(True); self._build_chips()
        self.si, self.pos = 0, 0.0; self._load_segment()
        self.name_edit.setText(name)
        self.stack.setCurrentWidget(self.skeleton_page)
        self.set_playing(True)
        if need_name and not name:
            self.name_edit.setFocus()
        else:
            self.b_keep.setFocus()          # plain K / T / D shortcuts work when no text field has focus

    def set_review_message(self, text):
        self.review_msg.setText(text); self.review_msg.setVisible(bool(text))

    def _do_keep(self):
        if self.mode == "review":
            self.keep.emit(self.name_edit.text().strip())

    def _do_retake(self):
        if self.mode == "review":
            self.retake.emit()

    def _do_discard(self):
        if self.mode == "review":
            self.discard.emit()

    @property
    def current_title(self):
        return self.title.text()
