"""2D scatter plot window for IGMH analysis: delta-g vs. sign(lambda2)*rho."""

from __future__ import annotations

import csv
import os

# Import PySide6 before matplotlib's Qt backend so qt_compat binds to PySide6
# rather than PyQt6 when both bindings are installed.
from PySide6.QtCore import Signal
from PySide6.QtWidgets import (
    QDialog,
    QDoubleSpinBox,
    QFileDialog,
    QHBoxLayout,
    QLabel,
    QMessageBox,
    QPushButton,
    QVBoxLayout,
)

# isort: split
from matplotlib.backends.backend_qtagg import (
    FigureCanvasQTAgg as FigureCanvas,
)
from matplotlib.backends.backend_qtagg import (
    NavigationToolbar2QT as NavigationToolbar,
)
from matplotlib.figure import Figure
from matplotlib.font_manager import fontManager

from . import PLUGIN_VERSION, igmh, settings

_CJK_FONTS = (
    "Yu Gothic",
    "Meiryo",
    "MS Gothic",
    "Hiragino Sans",
    "Noto Sans CJK JP",
    "IPAexGothic",
    "Microsoft YaHei",
    "Malgun Gothic",
    "PingFang SC",
)


def title_fonts(text):
    """Font families for *text*: only names beyond Latin need more than the default."""
    if all(ord(sign) < 0x2E80 for sign in text):
        return ["sans-serif"]
    known = {font.name for font in fontManager.ttflist}
    return ["sans-serif", *(name for name in _CJK_FONTS if name in known)]


class ScatterWindow(QDialog):
    """Interactive 2D delta-g vs. sign(lambda2)*rho scatter plot."""

    settings_changed = Signal(dict)

    def __init__(self, options, parent=None):
        super().__init__(parent)
        self.setWindowTitle("IGMH 2D Scatter Plot (δg vs. sign(λ₂)ρ)")
        self.resize(680, 520)
        self.options = settings.sanitize(options)
        self.grid = None
        self.source_name = ""

        layout = QVBoxLayout(self)

        controls = QHBoxLayout()
        controls.addWidget(QLabel("sign(λ₂)ρ:"))
        self.x_min = QDoubleSpinBox()
        self.x_min.setRange(-0.5, 0.5)
        self.x_min.setDecimals(3)
        self.x_min.setSingleStep(0.01)
        self.x_min.setValue(self.options["scatter_x_min"])
        controls.addWidget(self.x_min)
        controls.addWidget(QLabel("to"))
        self.x_max = QDoubleSpinBox()
        self.x_max.setRange(-0.5, 0.5)
        self.x_max.setDecimals(3)
        self.x_max.setSingleStep(0.01)
        self.x_max.setValue(self.options["scatter_x_max"])
        controls.addWidget(self.x_max)

        controls.addSpacing(10)
        controls.addWidget(QLabel("δg max:"))
        self.y_max = QDoubleSpinBox()
        self.y_max.setRange(0.01, 2.0)
        self.y_max.setDecimals(3)
        self.y_max.setSingleStep(0.02)
        self.y_max.setValue(self.options["scatter_y_max"])
        controls.addWidget(self.y_max)

        controls.addStretch(1)
        self.save_button = QPushButton("Save Image...")
        self.save_button.setAutoDefault(False)
        self.save_button.clicked.connect(self.save_image)
        controls.addWidget(self.save_button)
        self.csv_button = QPushButton("Export CSV...")
        self.csv_button.setAutoDefault(False)
        self.csv_button.clicked.connect(self.export_csv)
        controls.addWidget(self.csv_button)
        layout.addLayout(controls)

        self.figure = Figure(figsize=(6.2, 4.4), dpi=100)
        self.canvas = FigureCanvas(self.figure)
        self.toolbar = NavigationToolbar(self.canvas, self)
        layout.addWidget(self.toolbar)
        layout.addWidget(self.canvas, 1)

        for spin in (self.x_min, self.x_max, self.y_max):
            spin.setKeyboardTracking(False)  # no half-typed numbers
            spin.valueChanged.connect(self._on_range_changed)

    def _on_range_changed(self):
        x0, x1 = self.x_min.value(), self.x_max.value()
        if x0 >= x1:  # move the other end, so that the boxes show what is drawn
            step = self.x_min.singleStep()
            if self.sender() is self.x_max:
                x0 = max(x1 - step, self.x_min.minimum())
                x1 = max(x1, x0 + step)
            else:
                x1 = min(x0 + step, self.x_max.maximum())
                x0 = min(x0, x1 - step)
            for spin, value in ((self.x_min, x0), (self.x_max, x1)):
                spin.blockSignals(True)
                spin.setValue(value)
                spin.blockSignals(False)
            x0, x1 = self.x_min.value(), self.x_max.value()
        patch = {
            "scatter_x_min": x0,
            "scatter_x_max": x1,
            "scatter_y_max": self.y_max.value(),
        }
        self.options.update(patch)
        self.settings_changed.emit(patch)
        self.redraw()

    def set_data(self, grid, options, source_name=""):
        self.grid = grid
        self.options = settings.sanitize(options)
        self.source_name = source_name
        for spin, key in (
            (self.x_min, "scatter_x_min"),
            (self.x_max, "scatter_x_max"),
            (self.y_max, "scatter_y_max"),
        ):
            spin.blockSignals(True)
            spin.setValue(self.options[key])
            spin.blockSignals(False)
        self.redraw()

    def redraw(self):
        self.figure.clear()
        ax = self.figure.add_subplot(111)
        if self.grid is None:
            ax.text(0.5, 0.5, "No IGMH grid calculated.", ha="center", va="center")
            self.canvas.draw_idle()
            return
        qty = self.options["quantity"]
        x_lo = self.options["scatter_x_min"]
        x_hi = self.options["scatter_x_max"]
        y_hi = self.options["scatter_y_max"]
        x, y = igmh.scatter_data(self.grid, qty, (x_lo, x_hi), y_hi)
        sc = ax.scatter(
            x,
            y,
            c=x,
            cmap=settings.colormap(self.options["colormap"]),
            vmin=self.options["color_min"],
            vmax=self.options["color_max"],
            s=3,
            linewidths=0,
            rasterized=True,
        )
        ax.axhline(
            self.options["isovalue"],
            color="#333333",
            linestyle="--",
            linewidth=0.9,
            label=f"isovalue = {self.options['isovalue']:.4f}",
        )
        ax.axvline(0.0, color="#888888", linestyle=":", linewidth=0.8)
        ax.set_xlim(x_lo, x_hi)
        ax.set_ylim(0.0, y_hi)
        ax.set_xlabel(r"$\mathrm{sign}(\lambda_2)\rho$ (a.u.)")
        ax.set_ylabel(f"{settings.QUANTITIES.get(qty, qty)} (a.u.)")
        title = "IGMH Scatter Plot"
        if self.source_name:
            title += f" — {os.path.basename(self.source_name)}"
        ax.set_title(title, fontfamily=title_fonts(title), parse_math=False)
        ax.legend(loc="upper right", frameon=True, fontsize=8)
        self.figure.colorbar(sc, ax=ax, label=r"$\mathrm{sign}(\lambda_2)\rho$ (a.u.)")
        self.figure.tight_layout()
        self.canvas.draw_idle()

    def save_image(self):
        grid = self.grid
        if grid is None:
            return
        path, _ = QFileDialog.getSaveFileName(
            self,
            "Save IGMH Scatter Plot",
            "igmh_scatter.png",
            "PNG Image (*.png);;PDF Document (*.pdf);;SVG Image (*.svg)",
        )
        if not path or self.grid is not grid:
            return
        try:
            self.figure.savefig(path, dpi=self.options["scatter_dpi"])
        except (OSError, ValueError) as exc:
            QMessageBox.critical(self, "IGMH Analyzer", f"Could not save image:\n{exc}")

    def export_csv(self):
        grid = self.grid
        if grid is None:
            return
        path, _ = QFileDialog.getSaveFileName(
            self,
            "Export IGMH Scatter Data",
            "igmh_scatter.csv",
            "CSV Files (*.csv);;All Files (*)",
        )
        if not path or self.grid is not grid:
            return
        qty = self.options["quantity"]
        x_lo, x_hi = self.options["scatter_x_min"], self.options["scatter_x_max"]
        y_hi = self.options["scatter_y_max"]
        x, y = igmh.scatter_data(grid, qty, (x_lo, x_hi), y_hi)
        try:
            with open(path, "w", encoding="utf-8", newline="") as handle:
                handle.write(f"# IGMH Analyzer v{PLUGIN_VERSION}\n")
                if self.source_name:
                    handle.write(f"# Source: {os.path.basename(self.source_name)}\n")
                handle.write(
                    f"# {len(x)} of {grid.n_points} grid points, cut at the limits of "
                    f"the plot: sign_lambda2_rho {x_lo:g} to {x_hi:g}, "
                    f"{qty} above 0 up to {y_hi:g} a.u.\n"
                )
                writer = csv.writer(handle, lineterminator="\n")
                writer.writerow(["sign_lambda2_rho", qty])
                for xv, yv in zip(x, y):
                    writer.writerow([f"{xv:.8f}", f"{yv:.8f}"])
        except OSError as exc:
            QMessageBox.critical(self, "IGMH Analyzer", f"Could not export CSV:\n{exc}")
