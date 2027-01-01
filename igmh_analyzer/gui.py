"""Main window and 3D viewer integration for the IGMH Analyzer plugin."""

from __future__ import annotations

import csv
import hashlib
import logging
import math
import os
import threading

import numpy as np
from PySide6.QtCore import Qt, QThread, QTimer, Signal
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDialog,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QMenu,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
)

from . import PLUGIN_VERSION, _same_file, igmh, promolecular, settings
from .results import (
    CUBE_NOTE,
    has_orbitals,
    is_result_file,
    load_results,
    read_cube_pair,
    save_results,
)
from .results_button import ResultsButton
from .scatter_window import ScatterWindow
from .soft_shading import SoftShadingCheck
from .wavefunction import BOHR_TO_ANGSTROM, WfnError, read_wfn
from .workers import retire

_LOG = logging.getLogger(__name__)
_RESULTS = "IGMH Analyzer"
_OVERLAY = "igmh_surface"
#: PyVista shares one bar between equal titles: the IGMH and NCI Analyzers differ in the
#: space at the end. The line break keeps the title above the numbers.
_BAR_TITLE = "sign_lambda2_rho\n"
#: At the bottom right of the 3D view, alike in all analyzers.
COLOR_BAR = {
    "title": _BAR_TITLE,
    "vertical": False,
    "width": 0.45,
    "height": 0.08,
    "position_x": 0.5,
    "position_y": 0.03,
}
_SURFACE_KEYS = frozenset(
    {
        "quantity",
        "show_surface",
        "isovalue",
        "color_min",
        "color_max",
        "colormap",
        "opacity",
        "smooth",
    }
)
#: Stored in a project, together with the fragments.
_PROJECT_KEYS = (
    "grid_spacing",
    "grid_margin",
    "quantity",
    "show_surface",
    "isovalue",
    "color_min",
    "color_max",
    "colormap",
    "opacity",
    "smooth",
)
_SAME_ATOM = 0.01  # Angstrom


def _remove_overlay(plotter):
    """Remove the surface and its color bar, which PyVista leaves where it was placed."""
    plotter.remove_actor(_OVERLAY, render=False)
    try:
        plotter.remove_scalar_bar(_BAR_TITLE, render=False)
    except (AttributeError, KeyError, IndexError, StopIteration):
        _LOG.debug("No color bar to remove")


def discard(window):
    """Shut down a closed window before releasing it."""
    window._stop_worker()
    window.close_scatter()
    window.timer.stop()
    window.clear_overlay()
    window.deleteLater()


def file_digest(path):
    """SHA-256 of the content of the file, or None if it cannot be read."""
    try:
        with open(path, "rb") as handle:
            return hashlib.sha256(handle.read()).hexdigest()
    except OSError:
        return None


def build_molecule(wfn):
    """Build an RDKit 3D molecule from *wfn* with distance-based bonds."""
    from rdkit import Chem
    from rdkit.Chem import rdDetermineBonds

    mol = Chem.RWMol()
    table = Chem.GetPeriodicTable()
    charges = getattr(wfn, "charges", None)
    atomic_nums = []
    for i, symbol in enumerate(wfn.symbols):
        if (
            charges is not None
            and i < len(charges)
            and (not math.isfinite(float(charges[i])) or float(charges[i]) <= 0.0)
        ):
            atomic_num = 0
        elif symbol in ("D", "T"):
            atomic_num = 1
        else:
            try:
                atomic_num = table.GetAtomicNumber(symbol)
            except RuntimeError:
                atomic_num = 0
        atomic_nums.append(atomic_num)
        atom = Chem.Atom(atomic_num)
        atom.SetNoImplicit(True)
        if atomic_num == 1 and symbol == "D":
            atom.SetIsotope(2)
        elif atomic_num == 1 and symbol == "T":
            atom.SetIsotope(3)
        mol.AddAtom(atom)
    coords_ang = wfn.coords * BOHR_TO_ANGSTROM
    conf = Chem.Conformer(len(wfn.symbols))
    for i, pos in enumerate(coords_ang):
        conf.SetAtomPosition(i, pos.tolist())
    mol.AddConformer(conf, assignId=True)
    if all(z > 0 for z in atomic_nums):
        result = mol.GetMol()
        try:
            rdDetermineBonds.DetermineConnectivity(result)
        except (ValueError, RuntimeError):
            pass
    else:
        # Determine connectivity on real atoms only so ghost centers (Z = 0)
        # neither receive bonds nor steal valence slots from nearby real atoms.
        real_indices = [i for i, z in enumerate(atomic_nums) if z > 0]
        if len(real_indices) >= 2:
            real_rw = Chem.RWMol()
            for idx in real_indices:
                a = Chem.Atom(atomic_nums[idx])
                a.SetNoImplicit(True)
                real_rw.AddAtom(a)
            real_conf = Chem.Conformer(len(real_indices))
            for pos_i, orig_i in enumerate(real_indices):
                real_conf.SetAtomPosition(pos_i, coords_ang[orig_i].tolist())
            real_rw.AddConformer(real_conf, assignId=True)
            real_mol = real_rw.GetMol()
            try:
                rdDetermineBonds.DetermineConnectivity(real_mol)
            except (ValueError, RuntimeError):
                pass
            for bond in real_mol.GetBonds():
                u = real_indices[bond.GetBeginAtomIdx()]
                v = real_indices[bond.GetEndAtomIdx()]
                mol.AddBond(u, v, bond.GetBondType())
        result = mol.GetMol()
    result.UpdatePropertyCache(strict=False)
    Chem.FastFindRings(result)
    return result


def share_molecule(context, mol):
    """Make *mol*, whose bonds come from the distances alone, the host's molecule.

    MoleditPy then offers no 3D optimization and takes the properties from the atoms,
    as for an XYZ file read without bond orders.
    """
    mol.SetIntProp("_xyz_skip_checks", 1)
    host = context.get_main_window()
    if host is not None:
        host.is_xyz_derived = True
    context.current_molecule = mol


def same_elements(first, second):
    """Whether two RDKit molecules have the same elements in the same order."""
    if first is None or second is None:
        return False
    return [a.GetAtomicNum() for a in first.GetAtoms()] == [
        a.GetAtomicNum() for a in second.GetAtoms()
    ]


def same_geometry(first, second):
    """Whether two RDKit molecules have the same elements at the same positions."""
    if not same_elements(first, second):
        return False
    if first.GetNumConformers() == 0 or second.GetNumConformers() == 0:
        return False
    c1 = np.array(first.GetConformer().GetPositions())
    c2 = np.array(second.GetConformer().GetPositions())
    return bool(np.allclose(c1, c2, atol=_SAME_ATOM))


class _GridWorker(QThread):
    progressed = Signal(str, float)
    finished_grid = Signal(object)
    failed = Signal(str)

    def __init__(self, wfn, fragments, spacing, margin, parent=None):
        super().__init__(parent)
        self.wfn = wfn
        self.fragments = fragments
        self.spacing = spacing
        self.margin = margin
        # Pure-Python Event so detached ThreadPoolExecutor workers never call
        # a C++ QObject method after this QThread is deleted on cancellation.
        self._cancel_event = threading.Event()

    def requestInterruption(self):
        self._cancel_event.set()
        super().requestInterruption()

    def cancel(self):
        self.requestInterruption()

    def run(self):
        cancel_check = self._cancel_event.is_set
        try:
            grid = igmh.compute_grid(
                self.wfn,
                self.fragments,
                spacing=self.spacing,
                margin=self.margin,
                progress=lambda msg, frac: (
                    None if cancel_check() else self.progressed.emit(msg, frac)
                ),
                cancelled=cancel_check,
            )
        except MemoryError:
            if not cancel_check():
                self.failed.emit(
                    "Out of memory evaluating the IGMH grid; "
                    "increase the spacing or reduce the margin."
                )
            return
        except (RuntimeError, ValueError, OSError) as exc:
            if not cancel_check():
                self.failed.emit(str(exc))
            return
        if not cancel_check() and grid is not None:
            self.finished_grid.emit(grid)


class IgmhDialog(QDialog):
    """Main dialog of the IGMH Analyzer plugin."""

    def __init__(self, context, parent=None):
        super().__init__(parent)
        self.context = context
        self.setWindowTitle("IGMH Analyzer")
        self.setWindowFlags(self.windowFlags() | Qt.WindowType.Window)
        self.resize(500, 680)

        self.settings = settings.load_settings()
        self.wfn = None
        self.path = ""
        self.results_for = None  # the file that the host had open with these results
        self._digest = None  # of the file content that self.wfn was read from
        self.grid = None
        self._grid_status = ""
        self._electron_note = ""
        self._molecule = None
        self._ready_status = ""
        self._actor = None  # the surface as drawn last
        self._moved = False  # the atoms are not at the geometry of the file
        self._host_file = None  # the current file of the host at the last look
        self._other = None  # a wavefunction file the host opened after this one
        self._worker = None
        self._scatter = None
        self.opening = False

        self.timer = QTimer(self)
        self.timer.setInterval(250)
        self.timer.timeout.connect(self.follow_host)

        self._build_ui()

    def _build_ui(self):
        layout = QVBoxLayout(self)

        top = QHBoxLayout()
        self.open_button = QPushButton("Open WFN/WFX File...")
        self.open_button.setAutoDefault(False)
        self.open_button.clicked.connect(self.choose_file)
        top.addWidget(self.open_button)
        self.file_label = QLabel("No file opened.")
        self.file_label.setWordWrap(True)
        top.addWidget(self.file_label, 1)
        layout.addLayout(top)

        frag_box = QGroupBox("Fragments (1-based atom indices, ';' between fragments)")
        frag_layout = QVBoxLayout(frag_box)
        frag_row = QHBoxLayout()
        self.frag_edit = QLineEdit()
        self.frag_edit.setPlaceholderText("e.g. 1-3; 4-6")
        self.frag_edit.textChanged.connect(self._update_fragment_summary)
        self.frag_edit.textChanged.connect(self._on_fragments_changed)
        self.frag_edit.textEdited.connect(self._mark_modified)
        frag_row.addWidget(self.frag_edit, 1)
        self.auto_frag_button = QPushButton("Auto-detect")
        self.auto_frag_button.setAutoDefault(False)
        self.auto_frag_button.setEnabled(False)
        self.auto_frag_button.clicked.connect(self._on_auto_detect)
        frag_row.addWidget(self.auto_frag_button)
        frag_layout.addLayout(frag_row)
        self.frag_summary = QLabel("Open a file to auto-detect fragments.")
        self.frag_summary.setWordWrap(True)
        frag_layout.addWidget(self.frag_summary)
        layout.addWidget(frag_box)

        grid_box = QGroupBox("3D Grid Calculation")
        grid_form = QFormLayout(grid_box)
        self.spacing_spin = QDoubleSpinBox()
        self.spacing_spin.setRange(0.05, 0.50)
        self.spacing_spin.setDecimals(2)
        self.spacing_spin.setSingleStep(0.02)
        self.spacing_spin.setValue(self.settings["grid_spacing"])
        self.spacing_spin.valueChanged.connect(self._on_grid_box_changed)
        grid_form.addRow("Spacing (bohr):", self.spacing_spin)

        self.margin_spin = QDoubleSpinBox()
        self.margin_spin.setRange(0.5, 10.0)
        self.margin_spin.setDecimals(1)
        self.margin_spin.setSingleStep(0.5)
        self.margin_spin.setValue(self.settings["grid_margin"])
        self.margin_spin.valueChanged.connect(self._on_grid_box_changed)
        grid_form.addRow("Margin (bohr):", self.margin_spin)

        calc_row = QHBoxLayout()
        self.calc_button = QPushButton("Calculate IGMH Grid")
        self.calc_button.setAutoDefault(False)
        self.calc_button.setEnabled(False)
        self.calc_button.clicked.connect(self.start_calculation)
        calc_row.addWidget(self.calc_button)
        self.cancel_button = QPushButton("Cancel")
        self.cancel_button.setAutoDefault(False)
        self.cancel_button.setEnabled(False)
        self.cancel_button.clicked.connect(self._cancel_calculation)
        calc_row.addWidget(self.cancel_button)
        grid_form.addRow(calc_row)
        layout.addWidget(grid_box)

        self.progress = QProgressBar()
        self.progress.setRange(0, 100)
        self.progress.setVisible(False)
        layout.addWidget(self.progress)

        surf_box = QGroupBox("Isosurface & Appearance")
        surf_form = QFormLayout(surf_box)

        self.qty_choice = QComboBox()
        for key, label in settings.QUANTITIES.items():
            self.qty_choice.addItem(label, key)
        self.qty_choice.setCurrentIndex(
            max(0, self.qty_choice.findData(self.settings["quantity"]))
        )
        self.qty_choice.currentIndexChanged.connect(
            lambda _: self.change_settings({"quantity": self.qty_choice.currentData()})
        )
        surf_form.addRow("Quantity:", self.qty_choice)

        self.show_check = QCheckBox("Show δg isosurface in 3D view")
        self.show_check.setChecked(self.settings["show_surface"])
        self.show_check.toggled.connect(
            lambda on: self.change_settings({"show_surface": on})
        )
        self.bar_check = QCheckBox("Show color bar")
        self.bar_check.setChecked(True)
        self.bar_check.setToolTip(
            "Not saved: on again when the window is opened again."
        )
        self.bar_check.toggled.connect(lambda _on: self.draw())
        show_row = QHBoxLayout()
        show_row.addWidget(self.show_check)
        show_row.addWidget(self.bar_check)
        show_row.addStretch(1)
        surf_form.addRow(show_row)

        self.iso_spin = QDoubleSpinBox()
        self.iso_spin.setRange(0.0005, 0.50)
        self.iso_spin.setDecimals(4)
        self.iso_spin.setSingleStep(0.001)
        self.iso_spin.setValue(self.settings["isovalue"])
        self.iso_spin.valueChanged.connect(
            lambda v: self.change_settings({"isovalue": v})
        )
        surf_form.addRow("δg isovalue (a.u.):", self.iso_spin)

        color_range = QHBoxLayout()
        self.cmin_spin = QDoubleSpinBox()
        self.cmin_spin.setRange(-0.50, 0.50)
        self.cmin_spin.setDecimals(3)
        self.cmin_spin.setSingleStep(0.01)
        self.cmin_spin.setValue(self.settings["color_min"])
        self.cmax_spin = QDoubleSpinBox()
        self.cmax_spin.setRange(-0.50, 0.50)
        self.cmax_spin.setDecimals(3)
        self.cmax_spin.setSingleStep(0.01)
        self.cmax_spin.setValue(self.settings["color_max"])
        self.cmin_spin.valueChanged.connect(self._on_color_range)
        self.cmax_spin.valueChanged.connect(self._on_color_range)
        color_range.addWidget(self.cmin_spin)
        color_range.addWidget(QLabel("to"))
        color_range.addWidget(self.cmax_spin)
        surf_form.addRow("Color range (a.u.):", color_range)

        self.cmap_choice = QComboBox()
        for key, label in settings.COLORMAPS.items():
            self.cmap_choice.addItem(label, key)
        self.cmap_choice.setCurrentIndex(
            max(0, self.cmap_choice.findData(self.settings["colormap"]))
        )
        self.cmap_choice.currentIndexChanged.connect(
            lambda _: self.change_settings({"colormap": self.cmap_choice.currentData()})
        )
        surf_form.addRow("Color map:", self.cmap_choice)

        self.opacity_spin = QDoubleSpinBox()
        self.opacity_spin.setRange(0.05, 1.0)
        self.opacity_spin.setDecimals(2)
        self.opacity_spin.setSingleStep(0.05)
        self.opacity_spin.setValue(self.settings["opacity"])
        self.opacity_spin.valueChanged.connect(
            lambda v: self.change_settings({"opacity": v})
        )
        surf_form.addRow("Opacity:", self.opacity_spin)

        self.soft_check = SoftShadingCheck(self.context, (_OVERLAY,))
        surf_form.addRow(self.soft_check.row)

        self.smooth_check = QCheckBox("Smooth isosurface")
        self.smooth_check.setChecked(self.settings["smooth"])
        self.smooth_check.toggled.connect(
            lambda on: self.change_settings({"smooth": on})
        )
        surf_form.addRow(self.smooth_check)

        layout.addWidget(surf_box)

        self.table = QTableWidget(0, 4)
        self.table.setHorizontalHeaderLabels(
            ["Atom", "Fragment", "δg_inter", "Contribution (%)"]
        )
        self.table.horizontalHeader().setSectionResizeMode(
            QHeaderView.ResizeMode.Stretch
        )
        self.table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self.table.setToolTip(
            "Atomic delta-g_inter contributions via symmetric inter-fragment "
            "atom-pair weights (Lu & Chen 2022), normalized at each grid point "
            "to sum to the integrated delta-g_inter (exact 50/50 split between "
            "any two fragments)."
        )
        layout.addWidget(self.table, 1)

        bottom = QHBoxLayout()
        self.scatter_button = QPushButton("2D Scatter Plot...")
        self.scatter_button.setAutoDefault(False)
        self.scatter_button.setEnabled(False)
        self.scatter_button.clicked.connect(self.open_scatter)
        bottom.addWidget(self.scatter_button)
        self.export_button = QPushButton("Export Atom Table CSV...")
        self.export_button.setAutoDefault(False)
        self.export_button.setEnabled(False)
        self.export_button.clicked.connect(self.export_table_csv)
        bottom.addWidget(self.export_button)
        self.cube_button = QPushButton("Export Cube...")
        self.cube_button.setAutoDefault(False)
        self.cube_button.setEnabled(False)
        cube_menu = QMenu(self.cube_button)
        cube_menu.addAction("Quantity of the Surface (δg)...", self.export_cube)
        cube_menu.addAction(
            "sign(λ₂)ρ (Surface Color)...",
            lambda: self.export_cube("sign_lambda2_rho"),
        )
        self.cube_button.setMenu(cube_menu)
        bottom.addWidget(self.cube_button)
        self.results_button = ResultsButton(
            self,
            "IGMH Analyzer",
            "igmh",
            self.load_file,
            self._say,
            ("δg", "sign(λ₂)ρ"),
        )
        bottom.addWidget(self.results_button)
        bottom.addStretch(1)
        layout.addLayout(bottom)

        self.status = QLabel("Open a .wfn or .wfx file to start.")
        self.status.setWordWrap(True)
        layout.addWidget(self.status)

    def _mark_modified(self, *_args):
        """Tell the host that the project would now be saved differently."""
        if self.wfn is not None and self.state_for_project():
            self.context.mark_project_modified()

    def _on_grid_box_changed(self, *_args):
        self._invalidate_results()
        self._mark_modified()

    def _on_fragments_changed(self, text):
        """Drop the results, unless *text* still means the same fragments."""
        if self.grid is None:
            return
        try:
            groups = igmh.parse_fragments(text, len(self.wfn.symbols))
        except ValueError:
            groups = None
        if groups != self.grid.fragments:
            self._invalidate_results()

    def _on_auto_detect(self):
        before = self.frag_edit.text()
        self.detect_fragments()
        if self.frag_edit.text() != before:
            self._mark_modified()

    def _invalidate_results(self, *_args):
        if self.grid is None:
            return
        self.grid = None
        self._grid_status = ""
        self.table.setRowCount(0)
        self.scatter_button.setEnabled(False)
        self.export_button.setEnabled(False)
        self.cube_button.setEnabled(False)
        self.close_scatter()
        self.clear_overlay()
        self._ready_status = "Fragments or grid settings changed; recalculate."
        self.status.setText(self._ready_status)

    def _on_color_range(self):
        cmin, cmax = self.cmin_spin.value(), self.cmax_spin.value()
        if cmin < cmax:
            self.change_settings({"color_min": cmin, "color_max": cmax})
        else:
            self.status.setText("Color range minimum must be less than maximum.")

    def _update_fragment_summary(self):
        if self.wfn is None:
            self.frag_summary.setText("Open a file to auto-detect fragments.")
            return
        try:
            groups = igmh.parse_fragments(self.frag_edit.text(), len(self.wfn.symbols))
        except ValueError as exc:
            self.frag_summary.setText(f"Invalid fragments: {exc}")
            return
        sizes = ", ".join(f"F{i + 1}: {len(g)} atoms" for i, g in enumerate(groups))
        covered_set = {idx for g in groups for idx in g}
        uncovered_real = sum(
            1
            for idx in range(len(self.wfn.symbols))
            if idx not in covered_set
            and promolecular.atomic_number(self.wfn.symbols[idx], self.wfn.charges[idx])
            > 0
        )
        uncovered_ghost = (len(self.wfn.symbols) - len(covered_set)) - uncovered_real
        notes = []
        if len(groups) == 1:
            notes.append("Single fragment: delta-g_inter is zero by definition.")
        metals = igmh.lone_metals(self.wfn, groups)
        if metals:
            names = ", ".join(f"{self.wfn.symbols[i]}{i + 1}" for i in metals)
            notes.append(
                f"{names}: taken as ion(s), each a fragment of its own. For a covalent "
                "bond, add the metal to the fragment it is bonded to."
            )
        if uncovered_real > 0:
            notes.append(
                f"{uncovered_real} atom(s) in no fragment: "
                "they contribute nothing and delta-g_intra is only the "
                "remainder max(delta-g_total - delta-g_inter, 0)."
            )
        if uncovered_ghost > 0:
            notes.append(f"{uncovered_ghost} ghost center(s) omitted.")
        note = (" " + " ".join(notes)) if notes else ""
        self.frag_summary.setText(f"{len(groups)} fragment(s) ({sizes}).{note}")

    def detect_fragments(self):
        if self.wfn is None:
            return
        groups = igmh.auto_fragments(self.wfn)
        self.frag_edit.setText(igmh.format_fragments(groups))

    def change_settings(self, patch):
        old = self.settings
        self.settings = settings.sanitize({**self.settings, **patch})
        changed = {k for k, v in self.settings.items() if v != old[k]}
        if not changed:
            return
        settings.save_changes(patch)
        if changed.intersection(_PROJECT_KEYS):
            self._mark_modified()
        if self.grid is not None:
            if _SURFACE_KEYS.intersection(changed):
                self.draw()
            if (
                self._scatter is not None
                and self._scatter.isVisible()
                and self.sender() is not self._scatter
            ):
                self._scatter.set_data(self.grid, self.settings, self.path)

    def choose_file(self):
        path, _ = QFileDialog.getOpenFileName(
            self,
            "Open Wavefunction File",
            os.path.dirname(self.path) if self.path else "",
            "Wavefunction Files (*.wfn *.wfx);;All Files (*)",
        )
        if path:
            self.load_file(path)

    def _prepare_host_for_new_file(self):
        host = self.context.get_main_window()
        if host is None:
            return True
        if not host.state_manager.check_unsaved_changes():
            return False
        self.close_scatter()
        self.clear_overlay()
        self.opening = True
        try:
            host.edit_actions_manager.clear_all(skip_check=True)
        finally:
            self.opening = False
        return True

    def _say(self, text):
        self.status.setText(text)

    def is_busy(self):
        return self._worker is not None

    def results_writer(self):
        """A function that saves the present result to a path, or None."""
        wfn, grid = self.wfn, self.grid
        if wfn is None or grid is None:
            return None
        options = {key: self.settings[key] for key in _PROJECT_KEYS}
        if has_orbitals(wfn):
            options["grid_spacing"] = grid.spacing
            options["grid_margin"] = self.margin_spin.value()
        data = {"settings": options}

        def write(path):
            save_results(path, _RESULTS, igmh.to_results(wfn, grid, data))
            if self.wfn is wfn and _same_file(path, self.path):
                self._digest = file_digest(path)

        return write

    def load_cubes(self, paths):
        """Show the δg and sign(λ₂)ρ cubes *paths*; WfnError if they do not fit."""
        delta_g, sign = read_cube_pair(paths, "δg")
        names = " ".join(os.path.basename(path) for path in paths)
        quantity = igmh.cube_quantity(f"{names} {delta_g.comment}")
        self.load_file(paths[0], saved=igmh.cube_results(delta_g, sign, quantity))

    def load_file(
        self, path, expected=None, fragments_text=None, reread=False, saved=None
    ):
        """Read *path* and show its molecule in a new document.

        It is a wavefunction or a result file, unless *saved* has its content.

        The document stays if *expected*, its molecule, is given, or if *reread*
        and the file still holds the molecule that is shown.
        """
        digest = file_digest(path)
        kind = "results" if is_result_file(path) else "wavefunction"
        try:
            if saved is None and is_result_file(path):
                saved = load_results(path, _RESULTS)
            wfn = read_wfn(path) if saved is None else saved.wfn
            if saved is None or has_orbitals(wfn):
                igmh.validate_wavefunction(wfn)
            grid = None if saved is None else igmh.from_results(saved)
        except (OSError, WfnError, MemoryError) as exc:
            QMessageBox.critical(
                self, "IGMH Analyzer", f"Could not read {kind}:\n{exc}"
            )
            return False
        if grid is not None:
            fragments_text = igmh.format_fragments(grid.fragments)
        reread = reread or grid is not None
        molecule = build_molecule(wfn)
        if reread:
            if same_geometry(molecule, self.context.current_molecule):
                expected = self.context.current_molecule
            if fragments_text is None and same_geometry(molecule, self._molecule):
                fragments_text = self.frag_edit.text()
        if expected is not None and not same_geometry(molecule, expected):
            self.status.setText(
                f"{os.path.basename(path)} does not match the project molecule."
            )
            return False
        if expected is None and not self._prepare_host_for_new_file():
            return False
        self._stop_worker()
        self._moved, self._other, self._host_file = False, None, None
        self.close_scatter()
        self.clear_overlay()
        self.wfn = wfn
        self.path = path
        self._digest = digest
        self.grid = None
        self.results_for = None
        self.table.setRowCount(0)
        orbitals = has_orbitals(wfn)
        for widget in (
            self.calc_button,
            self.auto_frag_button,
            self.frag_edit,
            self.spacing_spin,
            self.margin_spin,
            self.qty_choice,
        ):
            widget.setEnabled(orbitals)  # cube files hold one quantity
        self.scatter_button.setEnabled(False)
        self.export_button.setEnabled(False)
        self.cube_button.setEnabled(False)
        missing = wfn.missing_cores() if orbitals else []
        ecp_note = ""
        if missing:
            names = ", ".join(f"{wfn.symbols[i]}{i + 1}" for i in missing)
            ecp_note = (
                f" Warning: core density is missing (ECP) for {names}; "
                "delta-g and sign(lambda2)rho use the valence density only."
            )
        note = igmh.missing_electrons_note(wfn)
        self._electron_note = f" Warning: {note}" if note else ""
        self.file_label.setText(
            f"{os.path.basename(path)} ({len(wfn.symbols)} atoms, "
            + (f"{wfn.all_electrons:g} electrons)" if orbitals else "cube files)")
            + (" [ECP: core density missing]" if missing else "")
        )
        self.file_label.setToolTip(path)
        if isinstance(fragments_text, str) and fragments_text.strip():
            self.frag_edit.setText(fragments_text)
        else:
            self.detect_fragments()
        self._update_fragment_summary()
        self.show_molecule(expected)
        if expected is None or reread:  # a project has its own history
            self._start_history(new_document=expected is None)
        self._grid_status = ""
        self._ready_status = (
            "Verify fragments and press Calculate IGMH Grid."
            + ecp_note
            + self._electron_note
        )
        self.status.setText(self._ready_status)
        if grid is not None:
            self._show_saved(saved, grid)
        return True

    def _show_saved(self, saved, grid):
        """Show the *grid* of a result or cube file with the settings saved with it."""
        self._take_options(saved.options())
        # The host may still show the wavefunction file; the results belong to it.
        self.results_for = self._host_file = self.context.get_current_file()
        if has_orbitals(self.wfn):
            self._take_grid(grid, f", calculated with v{saved.version}")
        else:
            self._electron_note = CUBE_NOTE
            self._take_grid(grid, " (cube files)")

    def _start_history(self, new_document):
        """Make the molecule the first undo state, so that Undo does not empty the host.

        In a document that was there before, only if the user has no steps to undo.
        """
        host = self.context.get_main_window()
        if host is None:
            return
        actions = host.edit_actions_manager
        unsaved = False
        if not new_document:
            if len(actions.undo_stack) > 1 or actions.redo_stack:
                return
            unsaved = host.state_manager.has_unsaved_changes
        actions.reset_history()
        host.set_has_unsaved_changes(unsaved)
        host.state_manager.update_window_title()

    def show_molecule(self, present=None):
        from rdkit import Chem

        self._molecule = build_molecule(self.wfn)
        shown = present
        if shown is None:
            shown = Chem.Mol(self._molecule)
            share_molecule(self.context, shown)
        else:
            self.context.draw_molecule_3d(shown)
        self.timer.start()
        self.context.enter_3d_viewer_mode()
        self.context.reset_3d_camera()

    def is_shown(self):
        current = self.context.current_molecule
        return (
            self.wfn is not None
            and current is not None
            and same_geometry(self._molecule, current)
        )

    def follow_host(self):
        if self.wfn is None:
            self.timer.stop()
            return
        if not same_elements(self._molecule, self.context.current_molecule):
            self._stop_worker()
            self.clear_overlay()
            self.close_scatter()
            self.wfn = None
            self.path = ""
            self.grid = None
            self._molecule = None
            self.file_label.setText("No file opened.")
            self.file_label.setToolTip("")
            self.frag_summary.setText("Open a file to auto-detect fragments.")
            self.table.setRowCount(0)
            self.calc_button.setEnabled(False)
            self.auto_frag_button.setEnabled(False)
            self.scatter_button.setEnabled(False)
            self.export_button.setEnabled(False)
            self.cube_button.setEnabled(False)
            self.timer.stop()
            self.status.setText("Another molecule is shown; IGMH results cleared.")
            return
        moved = not self.is_shown()
        other = self._other_wavefunction()
        if (moved, other) != (self._moved, self._other):
            self._moved, self._other = moved, other
            self.draw()
        elif self._actor is not None and self.context.plotter is not None:
            # Only the own actor counts: other analyzers redraw theirs as well.
            if self.context.plotter.actors.get(_OVERLAY) is not self._actor:
                self.draw()

    def _other_wavefunction(self):
        """Another wavefunction file that the host has open by now, or None.

        It stays the other one when the document is then saved as a project.
        """
        path = self.context.get_current_file()
        if path == self._host_file:
            return self._other
        self._host_file = path
        if (
            not isinstance(path, str)
            or os.path.splitext(path)[1].lower() not in (".wfn", ".wfx")
            or not os.path.isfile(path)
        ):
            return self._other
        same = os.path.normcase(os.path.abspath(path)) == os.path.normcase(
            os.path.abspath(self.path)
        )
        return None if same else path

    def _hidden_reason(self):
        """Why the result does not belong to the molecule shown, or ""."""
        name = os.path.basename(self.path)
        if self._other:
            other = os.path.basename(self._other)
            return (
                f"MoleditPy now shows {other}; this window still holds {name}, so its"
                " surface is hidden. Choose IGMH Analyzer in the menu to load"
                f" {other}."
            )
        if self._moved:
            return (
                f"The atoms are not where {name} has them, so its IGMH surface is"
                " hidden. Undo brings it back."
            )
        return ""

    def _reload_changed_file(self):
        """Read the file again if it was rewritten; False if it must be checked first."""
        if file_digest(self.path) in (None, self._digest):
            return True
        if is_result_file(self.path):
            return self.load_file(self.path)
        try:
            wfn = igmh.validate_wavefunction(read_wfn(self.path))
        except (OSError, WfnError) as exc:
            QMessageBox.critical(
                self,
                "IGMH Analyzer",
                f"The file was rewritten and cannot be read any more:\n{exc}",
            )
            return False
        if same_geometry(build_molecule(wfn), self._molecule):
            return self.load_file(self.path, reread=True)
        if self.load_file(self.path):
            self._ready_status = (
                "The file was rewritten with another geometry and was read again. "
                "Verify fragments and press Calculate IGMH Grid." + self._electron_note
            )
            self.status.setText(self._ready_status)
        else:
            self.status.setText(
                "The file was rewritten with another geometry and was not read again; "
                "nothing was calculated. What is shown belongs to the former content."
            )
        return False

    def start_calculation(self):
        if self.wfn is None or self._worker is not None:
            return
        if self._hidden_reason():
            self.status.setText(self._hidden_reason())
            return
        if not self._reload_changed_file():
            return
        try:
            fragments = igmh.parse_fragments(
                self.frag_edit.text(), len(self.wfn.symbols)
            )
        except ValueError as exc:
            QMessageBox.warning(self, "IGMH Analyzer", f"Invalid fragments:\n{exc}")
            return
        spacing = self.spacing_spin.value()
        margin = self.margin_spin.value()
        old = self.settings
        self.settings = settings.sanitize(
            {**self.settings, "grid_spacing": spacing, "grid_margin": margin}
        )
        changed = {k: v for k, v in self.settings.items() if v != old[k]}
        if changed:
            settings.save_changes(changed)

        self.open_button.setEnabled(False)
        self.calc_button.setEnabled(False)
        self.frag_edit.setEnabled(False)
        self.auto_frag_button.setEnabled(False)
        self.spacing_spin.setEnabled(False)
        self.margin_spin.setEnabled(False)
        self.cancel_button.setEnabled(True)
        self.progress.setValue(0)
        self.progress.setVisible(True)
        self.status.setText("Calculating IGMH grid...")

        worker = _GridWorker(self.wfn, fragments, spacing, margin, parent=self)
        worker.progressed.connect(self._on_progress)
        worker.finished_grid.connect(self._on_finished)
        worker.failed.connect(self._on_failed)
        worker.finished.connect(self._on_worker_done)
        self._worker = worker
        worker.start()

    def _cancel_calculation(self):
        if self._worker is not None:
            self._stop_worker()
            self.status.setText("Calculation cancelled.")

    def _on_progress(self, text, frac):
        if self.sender() is not None and self.sender() is not self._worker:
            return
        self.status.setText(text)
        self.progress.setValue(round(100 * max(0.0, min(1.0, frac))))

    def _populate_table(self):
        if self.grid is None or self.wfn is None or self.grid.atom_dg_inter is None:
            self.table.setRowCount(0)
            return
        frag_of = {}
        for f_idx, grp in enumerate(self.grid.fragments):
            for atom_idx in grp:
                frag_of[atom_idx] = f"F{f_idx + 1}"
        pct = self.grid.atom_dg_percent
        self.table.setRowCount(len(self.wfn.symbols))
        for i, sym in enumerate(self.wfn.symbols):
            vals = [
                f"{sym}{i + 1}",
                frag_of.get(i, "-"),
                f"{self.grid.atom_dg_inter[i]:.5f}",
                f"{pct[i]:.2f}",
            ]
            for col, text in enumerate(vals):
                self.table.setItem(i, col, QTableWidgetItem(text))

    def _settings_match_worker(self):
        worker = self._worker
        if worker is None or self.wfn is None:
            return False
        if self.spacing_spin.value() != worker.spacing:
            return False
        if self.margin_spin.value() != worker.margin:
            return False
        try:
            fragments = igmh.parse_fragments(
                self.frag_edit.text(), len(self.wfn.symbols)
            )
        except ValueError:
            return False
        return fragments == [list(g) for g in worker.fragments]

    def _on_finished(self, grid):
        if self.sender() is not None and self.sender() is not self._worker:
            return
        if not self._settings_match_worker():
            self.grid = None
            self.table.setRowCount(0)
            self.scatter_button.setEnabled(False)
            self.export_button.setEnabled(False)
            self.cube_button.setEnabled(False)
            self.close_scatter()
            self.clear_overlay()
            self.status.setText(
                "Fragments or grid settings changed during calculation; recalculate."
            )
            return
        self._take_grid(grid)
        self.context.mark_project_modified()

    def _take_grid(self, grid, tag=""):
        self.grid = grid
        self._populate_table()
        self.scatter_button.setEnabled(True)
        self.export_button.setEnabled(grid.atom_dg_inter is not None)
        self.cube_button.setEnabled(True)
        nx, ny, nz = grid.shape
        self._grid_status = (
            f"Done{tag}: {nx} × {ny} × {nz} grid ({grid.n_points:,} points, "
            f"{len(grid.fragments)} fragment(s)).{self._electron_note}"
        )
        self.draw()
        if self._scatter is not None and self._scatter.isVisible():
            self._scatter.set_data(self.grid, self.settings, self.path)

    def _on_failed(self, message):
        if self.sender() is not None and self.sender() is not self._worker:
            return
        self.status.setText(f"Calculation failed: {message}")
        QMessageBox.critical(self, "IGMH Analyzer", f"Calculation failed:\n{message}")

    def _on_worker_done(self):
        worker = self._worker
        if self.sender() is not None and self.sender() is not worker:
            return
        self._worker = None
        if worker is not None:
            worker.deleteLater()
        self.progress.setVisible(False)
        self.open_button.setEnabled(True)
        self.calc_button.setEnabled(has_orbitals(self.wfn))
        self.frag_edit.setEnabled(True)
        self.auto_frag_button.setEnabled(self.wfn is not None)
        self.spacing_spin.setEnabled(True)
        self.margin_spin.setEnabled(True)
        self.cancel_button.setEnabled(False)

    def _stop_worker(self):
        worker = self._worker
        if worker is not None:
            self._worker = None
            retire(
                worker,
                (
                    worker.progressed,
                    worker.finished_grid,
                    worker.failed,
                    worker.finished,
                ),
            )
            self.progress.setVisible(False)
            self.open_button.setEnabled(True)
            self.calc_button.setEnabled(has_orbitals(self.wfn))
            self.frag_edit.setEnabled(True)
            self.auto_frag_button.setEnabled(self.wfn is not None)
            self.spacing_spin.setEnabled(True)
            self.margin_spin.setEnabled(True)
            self.cancel_button.setEnabled(False)

    def clear_overlay(self):
        self._actor = None
        plotter = self.context.plotter
        if plotter is not None:
            try:
                _remove_overlay(plotter)
                plotter.render()
            except RuntimeError:
                pass

    def draw(self):
        plotter = self.context.plotter
        hidden = self._hidden_reason()
        text = hidden or self._grid_status or self._ready_status
        if plotter is None:
            self.status.setText(text)
            return
        _remove_overlay(plotter)
        self._actor = None
        if not hidden and self.grid is not None and self.settings["show_surface"]:
            try:
                text += self._draw_surface(plotter)
            except (ValueError, RuntimeError, MemoryError, ArithmeticError) as exc:
                _LOG.warning("IGMH Analyzer: drawing the surface failed", exc_info=True)
                text += (
                    f" The surface could not be drawn: {str(exc) or type(exc).__name__}"
                )
        plotter.render()
        self.status.setText(text)

    def _draw_surface(self, plotter):
        """Add the isosurface; return what the status line has to say about it."""
        quantity, isovalue = self.settings["quantity"], self.settings["isovalue"]
        mesh = igmh.isosurface_mesh(
            self.grid,
            quantity=quantity,
            isovalue=isovalue,
            smooth=self.settings["smooth"],
        )
        if mesh is None:
            top = float(igmh.field_array(self.grid, quantity).max())
            return (
                f" No δg surface at the isovalue {isovalue:.4f} a.u.; the largest "
                f"value on the grid is {top:.4g} a.u."
            )
        plotter.add_mesh(
            mesh,
            name=_OVERLAY,
            scalars="sign_lambda2_rho",
            cmap=settings.colormap(self.settings["colormap"]),
            clim=[self.settings["color_min"], self.settings["color_max"]],
            opacity=self.settings["opacity"],
            show_scalar_bar=self.bar_check.isChecked(),
            scalar_bar_args=COLOR_BAR,
            reset_camera=False,
            render=False,
        )
        self._actor = plotter.actors.get(_OVERLAY)
        self.soft_check.apply()
        return ""

    def open_scatter(self):
        if self.grid is None:
            return
        if self._scatter is None:
            self._scatter = ScatterWindow(self.settings, self)
            self._scatter.settings_changed.connect(self.change_settings)
        self._scatter.set_data(self.grid, self.settings, self.path)
        self._scatter.show()
        self._scatter.raise_()
        self._scatter.activateWindow()

    def close_scatter(self):
        if self._scatter is not None:
            self._scatter.grid = None
            self._scatter.figure.clear()
            self._scatter.close()

    def export_table_csv(self):
        grid, wfn = self.grid, self.wfn
        if grid is None or wfn is None:
            return
        path, _ = QFileDialog.getSaveFileName(
            self,
            "Export Atomic δg_inter Contributions",
            "igmh_atoms.csv",
            "CSV Files (*.csv);;All Files (*)",
        )
        if not path or self.grid is not grid or self.wfn is not wfn:
            return
        try:
            with open(path, "w", encoding="utf-8", newline="") as handle:
                handle.write(f"# IGMH Analyzer v{PLUGIN_VERSION}\n")
                if self.path:
                    handle.write(f"# Source: {os.path.basename(self.path)}\n")
                writer = csv.writer(handle, lineterminator="\n")
                writer.writerow(["Atom", "Fragment", "dg_inter", "Contribution_%"])
                for r in range(self.table.rowCount()):
                    writer.writerow(
                        [
                            (item.text() if item is not None else "")
                            for item in (self.table.item(r, c) for c in range(4))
                        ]
                    )
        except OSError as exc:
            QMessageBox.critical(self, "IGMH Analyzer", f"Could not export CSV:\n{exc}")

    def export_cube(self, qty=None):
        """Export *qty*, or the quantity of the surface."""
        grid, wfn = self.grid, self.wfn
        if grid is None or wfn is None:
            return
        qty = qty or self.settings["quantity"]
        path, _ = QFileDialog.getSaveFileName(
            self,
            "Export Gaussian Cube File",
            f"igmh_{qty}.cube",
            "Gaussian Cube Files (*.cube *.cub);;All Files (*)",
        )
        if not path or self.grid is not grid or self.wfn is not wfn:
            return
        try:
            igmh.write_cube(path, wfn, grid, qty)
        except (OSError, ValueError) as exc:
            QMessageBox.critical(
                self, "IGMH Analyzer", f"Could not export cube file:\n{exc}"
            )
            return
        self.status.setText(f"Exported {qty} cube to {os.path.basename(path)}.")

    def state_for_project(self):
        if not self.isVisible() or not self.path or self._other or not self.is_shown():
            return {}
        if not has_orbitals(self.wfn):  # two cube files do not fit into an entry
            return {}
        # self.settings only learns the grid when a calculation starts.
        shown = {
            **self.settings,
            "grid_spacing": self.spacing_spin.value(),
            "grid_margin": self.margin_spin.value(),
        }
        return {
            "wfn": self.path,
            "fragments": self.frag_edit.text(),
            "options": {k: shown[k] for k in _PROJECT_KEYS},
        }

    def restore(self, path, fragments=None, options=None):
        expected = self.context.current_molecule
        if expected is None:
            self.status.setText(
                f"No project molecule is open; {os.path.basename(path)} was not restored."
            )
            return False
        if not self.load_file(path, expected=expected, fragments_text=fragments):
            return False
        if isinstance(options, dict):
            self._take_options(options)
            if self.grid is not None:
                self.draw()
        return True

    def _take_options(self, options):
        """Use the settings of a project or result file, but not as new defaults."""
        if options:
            self.settings = settings.sanitize({**self.settings, **options})
            widgets = (
                self.spacing_spin,
                self.margin_spin,
                self.iso_spin,
                self.cmin_spin,
                self.cmax_spin,
                self.opacity_spin,
                self.smooth_check,
                self.show_check,
                self.qty_choice,
                self.cmap_choice,
            )
            for widget in widgets:
                widget.blockSignals(True)
            try:
                self.spacing_spin.setValue(self.settings["grid_spacing"])
                self.margin_spin.setValue(self.settings["grid_margin"])
                self.iso_spin.setValue(self.settings["isovalue"])
                self.cmin_spin.setValue(self.settings["color_min"])
                self.cmax_spin.setValue(self.settings["color_max"])
                self.opacity_spin.setValue(self.settings["opacity"])
                self.smooth_check.setChecked(self.settings["smooth"])
                self.show_check.setChecked(self.settings["show_surface"])
                self.qty_choice.setCurrentIndex(
                    max(0, self.qty_choice.findData(self.settings["quantity"]))
                )
                self.cmap_choice.setCurrentIndex(
                    max(0, self.cmap_choice.findData(self.settings["colormap"]))
                )
            finally:
                for widget in widgets:
                    widget.blockSignals(False)

    def _cleanup(self):
        self._stop_worker()
        self.close_scatter()
        self.timer.stop()
        self.soft_check.reset()
        self.clear_overlay()
        self.grid = None  # up to 800 MB
        self.wfn = None
        self.path = ""
        self._molecule = None
        self.table.setRowCount(0)
        for button in (
            self.calc_button,
            self.auto_frag_button,
            self.scatter_button,
            self.export_button,
            self.cube_button,
        ):
            button.setEnabled(False)

    def reject(self):
        self._cleanup()
        super().reject()

    def closeEvent(self, event):
        self._cleanup()
        super().closeEvent(event)
