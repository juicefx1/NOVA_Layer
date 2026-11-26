"""Show frames by their source frame number (e.g. 1001 or a file's 0180).

NOVA stores frames as 0-based indices into the media. Artists and Nuke think in the
file's own frame numbers, so the UI shows ``index + offset`` while every stored value,
signal and controller call keeps the index. Only display and typed input change.
"""
from __future__ import annotations

from PySide6.QtWidgets import QSpinBox, QWidget


class FrameSpinBox(QSpinBox):
    """A QSpinBox whose ``value()`` is the frame index but which shows index + offset."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._offset = 0

    @property
    def offset(self) -> int:
        return self._offset

    def set_offset(self, offset: int) -> None:
        self._offset = int(offset)
        # Re-render the text for the unchanged index value.
        self.lineEdit().setText(self.textFromValue(self.value()))

    def textFromValue(self, value: int) -> str:  # noqa: N802 - Qt override
        return str(int(value) + self._offset)

    def valueFromText(self, text: str) -> int:  # noqa: N802 - Qt override
        try:
            return int(text.strip()) - self._offset
        except ValueError:
            return self.value()

    def validate(self, text: str, pos: int):  # type: ignore[no-untyped-def]  # noqa: ANN201
        from PySide6.QtGui import QValidator

        stripped = text.strip()
        if stripped in {"", "-"}:
            return QValidator.State.Intermediate, text, pos
        try:
            index = int(stripped) - self._offset
        except ValueError:
            return QValidator.State.Invalid, text, pos
        if self.minimum() <= index <= self.maximum():
            return QValidator.State.Acceptable, text, pos
        return QValidator.State.Intermediate, text, pos
