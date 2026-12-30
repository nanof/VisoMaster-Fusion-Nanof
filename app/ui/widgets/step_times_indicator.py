import html

from PySide6 import QtCore, QtWidgets

from app.processors.step_times import step_times


class StepTimesIndicator(QtWidgets.QLabel):
    """The milliseconds of each step of a frame, slowest first, when asked for."""

    LINES = 14
    SMALLEST_MS = 0.05
    EVERY_MS = 500
    MARGIN = 8

    def __init__(
        self, parent: QtWidgets.QWidget, below: QtWidgets.QWidget | None = None
    ) -> None:
        """``below``: another text of the same corner, which keeps its place."""
        super().__init__(parent)
        self._below = below
        self.setObjectName("stepTimesIndicator")
        self.setAttribute(QtCore.Qt.WidgetAttribute.WA_TransparentForMouseEvents)
        self.setTextFormat(QtCore.Qt.TextFormat.RichText)
        self.setStyleSheet(
            "#stepTimesIndicator { background: rgba(0, 0, 0, 140); color: white;"
            " border-radius: 4px; padding: 2px 6px; font-size: 8pt; }"
        )
        self.hide()
        self._timer = QtCore.QTimer(self)
        self._timer.setInterval(self.EVERY_MS)
        self._timer.timeout.connect(self.refresh)

    def set_shown(self, shown: bool) -> None:
        step_times.set_enabled(shown)
        if shown:
            self._timer.start()
            self.refresh()
        else:
            self._timer.stop()
            self.hide()

    def current_text(self) -> str:
        fps, times = step_times.read()
        if not times:
            return "Time per step: play or record the video"
        title = f"{sum(times.values()):.0f} ms per frame ({fps:.1f} fps)"
        if not step_times.playing():
            title += ", last playback"
        slowest = sorted(times.items(), key=lambda item: -item[1])
        shown = [item for item in slowest if item[1] >= self.SMALLEST_MS]
        shown, rest = shown[: self.LINES], shown[self.LINES :]
        if rest:
            shown.append(("Smaller steps", sum(ms for _, ms in rest)))
        rows = "".join(
            f"<tr><td align='right'>{ms:.1f}&nbsp;&nbsp;</td>"
            f"<td>{html.escape(name)}</td></tr>"
            for name, ms in shown
        )
        return f"<b>{title}</b><table cellspacing='0'>{rows}</table>"

    def refresh(self) -> None:
        self.setText(self.current_text())
        self.show()
        self.place()

    def place(self) -> None:
        """Top right of the picture."""
        self.adjustSize()
        top = self.MARGIN
        if self._below is not None and not self._below.isHidden():
            top = self._below.geometry().bottom() + 1 + self.MARGIN
        left = self.parentWidget().width() - self.width() - self.MARGIN
        self.move(max(self.MARGIN, left), top)
        self.raise_()
