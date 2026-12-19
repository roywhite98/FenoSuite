"""Desktop language settings and in-place translation of UI labels."""
from __future__ import annotations

from PyQt6.QtCore import QLibraryInfo, QSettings, QSignalBlocker, QTranslator
from PyQt6.QtWidgets import (
    QAbstractButton, QAbstractSpinBox, QApplication, QComboBox, QGroupBox,
    QLabel, QLineEdit, QPlainTextEdit, QTabWidget, QTableWidget, QTreeWidget, QWidget,
)

from .english import EN

LANGUAGES = {"en": "English", "zh": "中文"}
SETTING = "ui/language"


def language() -> str:
    app = QApplication.instance()
    return (app.property("uiLanguage") if app else None) or "en"


def set_language(code: str, *, remember: bool = True) -> None:
    """Use Qt's own translations for standard buttons and built-in dialogs."""
    app = QApplication.instance()
    if code not in LANGUAGES:
        code = "en"
    if remember:
        QSettings().setValue(SETTING, code)
    if app.property("uiLanguage") == code:
        return
    app.setProperty("uiLanguage", code)
    translator = getattr(app, "_qt_translator", None)
    if translator is not None:
        app.removeTranslator(translator)
        translator.deleteLater()
        app._qt_translator = None
    if code == "zh":
        translator = QTranslator(app)
        directory = QLibraryInfo.path(QLibraryInfo.LibraryPath.TranslationsPath)
        if translator.load("qtbase_zh_CN", directory):
            app.installTranslator(translator)
            app._qt_translator = translator


def tr(source: str, *args) -> str:
    """Translate a UI template before interpolating user-supplied values."""
    if not source:
        return ""
    text = source
    if language() == "en":
        if source in EN:
            text = EN[source]
        elif source.endswith(":"):
            text = EN.get(source[:-1], source[:-1]) + ":"
        elif source.startswith(("▶  ", "▼  ")):
            text = source[:3] + EN.get(source[3:], source[3:])
        elif " (*" in source:
            caption, suffix = source.split(" (*", 1)
            text = EN.get(caption, caption) + " (*" + suffix
    return text.format(*args) if args else text


def set_text(label: QLabel, source: str, *args) -> None:
    """Keep the template of a live status label for the next language change."""
    rendered = tr(source, *args)
    label._ui_message = (source, args, rendered)
    label.setText(rendered)


def _static(widget, name, current, setter):
    """Remember the source, never infer Chinese from non-unique English labels."""
    key = "i18n_" + name
    source = widget.property(key)
    if source is None:
        if not current or (current.rstrip(":") not in EN and not current.startswith(("▶  ", "▼  "))):
            return
        widget.setProperty(key, current)
        source = current
    if source.startswith(("▶  ", "▼  ")):
        source = current[:3] + source[3:]
    setter(tr(source))


def translate_ui(root: QWidget) -> None:
    """Translate fixed captions only. Input values, paths and model rows are data."""
    for w in [root, *root.findChildren(QWidget)]:
        if w.isWindow() and w is root:
            _static(w, "title", w.windowTitle(), w.setWindowTitle)
        _static(w, "tip", w.toolTip(), w.setToolTip)
        if isinstance(w, QLabel):
            message = getattr(w, "_ui_message", None)
            if message and w.text() == message[2]:
                set_text(w, message[0], *message[1])
            elif not message:
                _static(w, "label", w.text(), w.setText)
        elif isinstance(w, QAbstractButton):
            _static(w, "button", w.text(), w.setText)
            _static(w, "accessibleName", w.accessibleName(), w.setAccessibleName)
        elif isinstance(w, QGroupBox):
            _static(w, "group", w.title(), w.setTitle)
        elif isinstance(w, (QLineEdit, QPlainTextEdit)):
            _static(w, "hint", w.placeholderText(), w.setPlaceholderText)
        elif isinstance(w, QAbstractSpinBox):
            _static(w, "special", w.specialValueText(), w.setSpecialValueText)
        elif isinstance(w, QTabWidget):
            for i in range(w.count()):
                _static(w, f"tab{i}", w.tabText(i), lambda s: w.setTabText(i, s))
                _static(w, f"tabTip{i}", w.tabToolTip(i), lambda s: w.setTabToolTip(i, s))
        elif isinstance(w, QComboBox) and not w.property("dataItems"):
            with QSignalBlocker(w):
                for i in range(w.count()):
                    _static(w, f"choice{i}", w.itemText(i), lambda s: w.setItemText(i, s))
        elif isinstance(w, QTableWidget):
            for i in range(w.columnCount()):
                item = w.horizontalHeaderItem(i)
                if item is not None:
                    _static(w, f"header{i}", item.text(), item.setText)
        elif isinstance(w, QTreeWidget):
            header = w.headerItem()
            for i in range(w.columnCount()):
                _static(w, f"header{i}", header.text(i), lambda s: header.setText(i, s))
