"""Pytest configuration ensuring Qt plugins bind to PySide6 (matching MoleditPy)."""

import os

# Must run before pytest-qt's pytest_configure hook inspects PYTEST_QT_API / QT_API,
# otherwise an external PYTEST_QT_API=pyqt6 environment loads PyQt6 first and causes
# matplotlib's qt_compat to build PyQt6 widgets inside PySide6 dialogs.
os.environ["PYTEST_QT_API"] = "pyside6"
os.environ["QT_API"] = "pyside6"
