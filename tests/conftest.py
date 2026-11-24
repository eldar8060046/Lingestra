"""Test setup: compile the optional multi-core kernel synchronously (so every test sees the same code path) and
leave the cores free for the rest of the machine. Also isolates the UI theme: QSettings goes to a temp directory and
the theme mode is forced to 'light', so neither the developer's saved choice nor the OS dark mode can change an
outcome. Tests that need the dark theme set the mode explicitly (theme.manager.set_mode('dark', persist=False))."""
import gc
import os

import pytest

os.environ.setdefault("LINGESTRA_SYNC_WARM", "1")


@pytest.fixture(autouse=True, scope="session")
def _isolated_qsettings_and_light_theme(tmp_path_factory):
    try:
        from PySide6.QtCore import QSettings, QStandardPaths
        from lingestra.app import theme
    except Exception:                                   # headless tools without Qt: nothing to isolate
        yield
        return
    path = str(tmp_path_factory.mktemp("qsettings"))
    for fmt in (QSettings.NativeFormat, QSettings.IniFormat):
        QSettings.setPath(fmt, QSettings.UserScope, path)
    m = theme.manager
    m._loaded = True                                    # never read the real saved mode
    m.set_mode("light", persist=False)
    yield
    default = QStandardPaths.writableLocation(QStandardPaths.GenericConfigLocation)
    for fmt in (QSettings.NativeFormat, QSettings.IniFormat):
        QSettings.setPath(fmt, QSettings.UserScope, default)


@pytest.fixture(autouse=True)
def _theme_starts_light():
    """Every test begins in the light theme, whatever the previous test left behind."""
    try:
        from lingestra.app import theme
    except Exception:
        yield
        return
    m = theme.manager
    if m.mode != "light" or m._hook is not None:
        m._hook = None
        m._loaded = True
        m.set_mode("light", persist=False)
    yield


@pytest.fixture(autouse=True, scope="session")
def _dispose_top_level_widgets_before_exit():
    """Windows / dialogs that tests leave behind are closed and deleted while the QApplication still exists, so the
    interpreter never tears Qt objects down in an arbitrary order at exit (that ended in a segfault, exit code 139)."""
    yield
    try:
        from PySide6.QtCore import QEvent
        from PySide6.QtWidgets import QApplication
    except Exception:
        return
    app = QApplication.instance()
    if app is None:
        return
    for _ in range(3):
        for w in QApplication.topLevelWidgets():
            try:
                w.close(); w.deleteLater()
            except RuntimeError:
                pass
        app.processEvents(); QApplication.sendPostedEvents(None, QEvent.DeferredDelete)


@pytest.fixture(autouse=True)
def _dispose_widgets_made_by_the_test():
    """Windows / dialogs / floating helpers a test leaves behind are closed and deleted when it ends. Without this,
    closed MainWindows live on until the (rare, slow) full garbage collection, every app-wide restyle then polishes all
    of them and a single-process run of the whole suite slows down to a crawl. Only parentless top-level widgets that did
    NOT exist before the test are disposed, so a window owned by a module-level object or a higher-scope fixture stays."""
    try:
        from PySide6.QtCore import QEvent
        from PySide6.QtWidgets import QApplication
    except Exception:
        yield
        return
    app = QApplication.instance()
    before = list(QApplication.topLevelWidgets()) if app is not None else []
    keep = {id(w) for w in before}
    yield
    app = QApplication.instance()
    if app is None:
        return
    for _ in range(2):
        for w in QApplication.topLevelWidgets():
            if id(w) in keep:
                continue
            try:
                if w.parent() is not None:
                    continue                            # dies with its parent
                w.close(); w.deleteLater()
            except RuntimeError:
                pass
        app.processEvents(); QApplication.sendPostedEvents(None, QEvent.DeferredDelete)
    del before
    gc.collect()
