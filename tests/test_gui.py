"""Headless GUI and host-integration tests for the IGMH Analyzer plugin."""

import json
import os
from unittest.mock import MagicMock

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

QtWidgets = pytest.importorskip("PySide6.QtWidgets")
pytest.importorskip("rdkit")
pv = pytest.importorskip("pyvista")

import numpy as np
from rdkit import Chem

import igmh_analyzer as plugin
from igmh_analyzer import settings as settings_mod

FOLDER = os.path.join(os.path.dirname(__file__), "sample_outputs")


@pytest.fixture(autouse=True)
def _isolate_settings(tmp_path, monkeypatch):
    monkeypatch.setattr(settings_mod, "SETTINGS_FILE", str(tmp_path / "settings.json"))


@pytest.fixture(scope="session")
def qapp():
    app = QtWidgets.QApplication.instance()
    if app is None:
        app = QtWidgets.QApplication([])
    return app


class FakePlotter:
    def __init__(self):
        self.actors = {}

    def add_mesh(self, mesh, name, **kwargs):
        assert mesh.n_points > 0
        self.actors[name] = mesh
        if kwargs.get("show_scalar_bar"):
            self._sb_id = getattr(self, "_sb_id", 0) + 1
            self.actors[f"vtkScalarBarActor(Addr={self._sb_id})"] = MagicMock()
        return MagicMock()

    def remove_actor(self, name, render=True):
        self.actors.pop(name, None)
        for key in [k for k in self.actors if k.startswith("vtkScalarBarActor(")]:
            self.actors.pop(key, None)

    def render(self):
        pass


class FakeContext:
    def __init__(self):
        self.plotter = FakePlotter()
        self._current_molecule = None
        self.draw_calls = 0
        self.windows, self.menus, self.resets = {}, {}, []
        self.project, self.messages, self.modified = None, [], 0

    @property
    def current_molecule(self):
        return self._current_molecule

    @current_molecule.setter
    def current_molecule(self, mol):
        self._current_molecule = mol
        if mol is not None:
            self.draw_molecule_3d(mol)

    def register_document_reset_handler(self, callback):
        self.resets.append(callback)

    def register_save_handler(self, callback):
        self.save = callback

    def register_load_handler(self, callback):
        self.load = callback

    def get_current_file(self):
        return self.project

    def show_status_message(self, message, timeout=3000):
        self.messages.append(message)

    def mark_project_modified(self):
        self.modified += 1

    def add_menu_action(self, path, callback):
        self.menus[path] = callback

    def get_window(self, key):
        return self.windows.get(key)

    def register_window(self, key, window):
        self.windows[key] = window

    def get_main_window(self):
        return None

    def draw_molecule_3d(self, mol):
        self.draw_calls += 1
        self.plotter.actors.clear()
        self.plotter.actors["atoms"] = pv.Actor()

    def enter_3d_viewer_mode(self):
        pass

    def reset_3d_camera(self):
        pass


@pytest.fixture
def context(qapp):
    ctx = FakeContext()
    plugin.initialize(ctx)
    yield ctx
    for reset in ctx.resets:
        reset()


def test_open_fragments_calculate_and_roundtrip(context, qapp):
    context.menus["Analysis/Wavefunction/IGMH Analyzer..."]()
    window = context.windows[plugin.WINDOW_ID]
    assert window.load_file(os.path.join(FOLDER, "water_dimer.wfn"))
    assert context.draw_calls == 1
    assert ";" in window.frag_edit.text()

    window.spacing_spin.setValue(0.30)
    window.margin_spin.setValue(1.5)
    window.start_calculation()
    assert window._worker is not None
    assert window._worker.wait(30000)
    qapp.processEvents()

    assert window.grid is not None
    assert "igmh_surface" in context.plotter.actors
    assert window.table.rowCount() == 6
    assert window.cube_button.isEnabled()

    window.open_scatter()
    assert window._scatter is not None and window._scatter.isVisible()

    state = context.save()
    assert state["wfn"].endswith("water_dimer.wfn")
    assert ";" in state["fragments"]

    context.current_molecule = Chem.MolFromSmiles("C")
    window.follow_host()
    assert window.grid is None and window.table.rowCount() == 0
    assert not window.cube_button.isEnabled()
    window.close()


def test_only_a_missing_surface_is_drawn_again(context, qapp, monkeypatch):
    """The new actors of another analyzer are no redraw by the host."""
    window = _calculated(context, qapp)
    drawn = []
    draw = window.draw
    monkeypatch.setattr(window, "draw", lambda: (drawn.append(1), draw()))
    for k in range(3):  # another analyzer that always draws anew
        context.plotter.actors["fukui_surface"] = pv.Actor()
        context.plotter.actors[f"qtaim_{k}"] = pv.Actor()
        window.follow_host()
    assert drawn == []

    context.draw_molecule_3d(context.current_molecule)  # empties the plotter
    window.follow_host()
    window.follow_host()
    assert drawn == [1] and "igmh_surface" in context.plotter.actors

    for patch in ({"isovalue": 0.5}, {"isovalue": 0.005, "show_surface": False}):
        window.change_settings(patch)  # nothing to draw
        drawn.clear()
        window.follow_host()
        assert drawn == []
    window.close()


def test_stale_worker_signals_ignored_after_stop(context, qapp):
    context.menus["Analysis/Wavefunction/IGMH Analyzer..."]()
    window = context.windows[plugin.WINDOW_ID]
    assert window.load_file(os.path.join(FOLDER, "water_dimer.wfn"))

    window.spacing_spin.setValue(0.50)
    window.margin_spin.setValue(1.0)
    window.start_calculation()
    old_worker = window._worker
    assert old_worker is not None
    window._stop_worker()
    assert window._worker is None

    # Emitting signals from the stopped worker must have no effect
    old_worker.finished_grid.emit(MagicMock())
    old_worker.progressed.emit("stale", 0.5)
    old_worker.failed.emit("stale error")
    qapp.processEvents()
    assert window.grid is None
    window.close()


def test_restore_preserves_color_range_and_colormap(context, qapp):
    context.menus["Analysis/Wavefunction/IGMH Analyzer..."]()
    window = context.windows[plugin.WINDOW_ID]
    wfn_path = os.path.join(FOLDER, "water_dimer.wfn")
    assert window.load_file(wfn_path)

    # Set an initial narrow negative range where new cmin (-0.05) < old cmax (-0.02)
    window.cmin_spin.setValue(-0.10)
    window.cmax_spin.setValue(-0.02)

    window.restore(
        wfn_path,
        fragments="1-3; 4-6",
        options={
            "color_min": -0.05,
            "color_max": 0.05,
            "colormap": "viridis",
            "show_surface": False,
        },
    )
    assert window.cmin_spin.value() == pytest.approx(-0.05)
    assert window.cmax_spin.value() == pytest.approx(0.05)
    assert window.settings["color_min"] == pytest.approx(-0.05)
    assert window.settings["color_max"] == pytest.approx(0.05)
    assert window.cmap_choice.currentData() == "viridis"
    assert window.settings["colormap"] == "viridis"
    assert not window.show_check.isChecked()
    assert window.settings["show_surface"] is False
    window.close()


def test_color_range_invalid_and_scatter_no_3d_redraw(context, qapp, monkeypatch):
    context.menus["Analysis/Wavefunction/IGMH Analyzer..."]()
    window = context.windows[plugin.WINDOW_ID]
    assert window.load_file(os.path.join(FOLDER, "water_dimer.wfn"))
    window.spacing_spin.setValue(0.50)
    window.margin_spin.setValue(1.0)
    window.start_calculation()
    assert window._worker is not None and window._worker.wait(30000)
    qapp.processEvents()

    # Invalid color range (cmin >= cmax) must not corrupt settings
    old_min, old_max = window.settings["color_min"], window.settings["color_max"]
    window.cmin_spin.setValue(old_max)
    assert window.settings["color_min"] == old_min
    assert window.settings["color_max"] == old_max
    assert "less than" in window.status.text().lower()

    # Changing scatter axis limits must not trigger a 3D draw()
    window.open_scatter()
    draw_spy = MagicMock(wraps=window.draw)
    monkeypatch.setattr(window, "draw", draw_spy)
    window._scatter.x_min.setValue(-0.04)
    qapp.processEvents()
    assert draw_spy.call_count == 0
    window.close()


def test_gui_recalculation_and_exports(context, qapp, tmp_path, monkeypatch):
    context.menus["Analysis/Wavefunction/IGMH Analyzer..."]()
    window = context.windows[plugin.WINDOW_ID]
    assert window.load_file(os.path.join(FOLDER, "water_dimer.wfn"))

    window.spacing_spin.setValue(0.50)
    window.margin_spin.setValue(1.0)

    # First run computes the grid
    window.start_calculation()
    assert window._worker is not None and window._worker.wait(30000)
    qapp.processEvents()
    assert window.status.text().startswith("Done:")

    # No disk cache: a second run recomputes with a fresh worker
    window.start_calculation()
    assert window._worker is not None
    assert window._worker.wait(30000)
    qapp.processEvents()
    assert window.status.text().startswith("Done:")

    # Changing fragments invalidates the previous grid and its exports
    window.frag_edit.setText("4-6; 1-3")
    assert window.grid is None
    assert window.table.rowCount() == 0
    assert not window.cube_button.isEnabled()
    window.start_calculation()
    assert window._worker is not None and window._worker.wait(30000)
    qapp.processEvents()
    assert window.grid is not None

    # Export cube
    cube_out = tmp_path / "out.cube"
    monkeypatch.setattr(
        QtWidgets.QFileDialog,
        "getSaveFileName",
        lambda *_args, **_kwargs: (str(cube_out), ""),
    )
    window.export_cube()
    assert cube_out.is_file() and cube_out.stat().st_size > 0

    # Export atom table CSV
    csv_out = tmp_path / "atoms.csv"
    monkeypatch.setattr(
        QtWidgets.QFileDialog,
        "getSaveFileName",
        lambda *_args, **_kwargs: (str(csv_out), ""),
    )
    window.export_table_csv()
    assert csv_out.is_file() and "dg_inter" in csv_out.read_text(encoding="utf-8")

    # Scatter export CSV and image (including unsupported extension caught cleanly)
    window.open_scatter()
    scatter_csv = tmp_path / "scatter.csv"
    monkeypatch.setattr(
        QtWidgets.QFileDialog,
        "getSaveFileName",
        lambda *_args, **_kwargs: (str(scatter_csv), ""),
    )
    window._scatter.export_csv()
    assert scatter_csv.is_file()

    bad_img = tmp_path / "scatter.unsupportedext"
    crit = MagicMock()
    monkeypatch.setattr(QtWidgets.QMessageBox, "critical", crit)
    monkeypatch.setattr(
        QtWidgets.QFileDialog,
        "getSaveFileName",
        lambda *_args, **_kwargs: (str(bad_img), ""),
    )
    window._scatter.save_image()
    assert crit.call_count == 1
    window.close()


def test_mid_calculation_change_discards_result(context, qapp):
    context.menus["Analysis/Wavefunction/IGMH Analyzer..."]()
    window = context.windows[plugin.WINDOW_ID]
    assert window.load_file(os.path.join(FOLDER, "water_dimer.wfn"))
    window.spacing_spin.setValue(0.50)
    window.margin_spin.setValue(1.0)

    window.start_calculation()
    assert window._worker is not None
    # Inputs are locked while the worker runs
    assert not window.frag_edit.isEnabled()
    assert not window.auto_frag_button.isEnabled()
    assert not window.spacing_spin.isEnabled()
    assert not window.margin_spin.isEnabled()
    # A programmatic change mid-calculation must not let the
    # old-settings grid be installed as current
    window.spacing_spin.setValue(0.40)
    assert window._worker.wait(30000)
    qapp.processEvents()
    assert window.grid is None
    assert window.table.rowCount() == 0
    assert not window.cube_button.isEnabled()
    assert not window.export_button.isEnabled()
    assert "recalculate" in window.status.text()
    # Inputs are usable again afterwards
    assert window.frag_edit.isEnabled()
    assert window.spacing_spin.isEnabled()
    assert window.margin_spin.isEnabled()

    # Spacing and margin changes invalidate a finished grid
    window.start_calculation()
    assert window._worker is not None and window._worker.wait(30000)
    qapp.processEvents()
    assert window.grid is not None
    window.margin_spin.setValue(1.5)
    assert window.grid is None
    assert not window.cube_button.isEnabled()

    window.start_calculation()
    assert window._worker is not None and window._worker.wait(30000)
    qapp.processEvents()
    assert window.grid is not None
    window.spacing_spin.setValue(0.50)
    assert window.grid is None
    assert not window.export_button.isEnabled()
    window.close()


def test_restore_failure_preserves_state_without_mutating_settings(
    context, qapp, monkeypatch
):
    context.menus["Analysis/Wavefunction/IGMH Analyzer..."]()
    window = context.windows[plugin.WINDOW_ID]
    assert window.load_file(os.path.join(FOLDER, "water_dimer.wfn"))
    window.spacing_spin.setValue(0.50)
    window.margin_spin.setValue(1.0)
    window.start_calculation()
    assert window._worker is not None and window._worker.wait(30000)
    qapp.processEvents()
    saved_grid = window.grid
    assert saved_grid is not None and window.cube_button.isEnabled()

    monkeypatch.setattr(QtWidgets.QMessageBox, "critical", MagicMock())
    # Missing file: validate before mutating settings, spinboxes, or current grid
    ok = window.restore(
        os.path.join(FOLDER, "does_not_exist.wfn"),
        fragments="1-3; 4-6",
        options={"grid_spacing": 0.20, "grid_margin": 3.0, "show_surface": False},
    )
    assert ok is False
    assert window.spacing_spin.value() == pytest.approx(0.50)
    assert window.margin_spin.value() == pytest.approx(1.0)
    assert window.show_check.isChecked() is True
    assert window.settings["show_surface"] is True
    assert window.grid is saved_grid
    assert window.cube_button.isEnabled()

    # Geometry mismatch: also must not mutate settings or widgets
    ok2 = window.restore(
        os.path.join(FOLDER, "benzene.wfn"),
        fragments="1-6; 7-12",
        options={"grid_spacing": 0.20, "show_surface": False},
    )
    assert ok2 is False
    assert window.spacing_spin.value() == pytest.approx(0.50)
    assert window.show_check.isChecked() is True
    assert window.grid is saved_grid
    window.close()


def test_partial_fragment_note_and_worker_memory_error(context, qapp, monkeypatch):
    from igmh_analyzer import gui as gui_mod

    context.menus["Analysis/Wavefunction/IGMH Analyzer..."]()
    window = context.windows[plugin.WINDOW_ID]
    assert window.load_file(os.path.join(FOLDER, "water_dimer.wfn"))
    o_indices = [i + 1 for i, s in enumerate(window.wfn.symbols) if s == "O"]
    window.frag_edit.setText(f"{o_indices[0]}; {o_indices[1]}")
    assert "in no fragment" in window.frag_summary.text()
    assert "remainder" in window.frag_summary.text()

    def boom(*_args, **_kwargs):
        raise MemoryError("simulated")

    monkeypatch.setattr(gui_mod.igmh, "compute_grid", boom)
    messages = []
    worker = gui_mod._GridWorker(window.wfn, [[0], [1]], 0.5, 1.0)
    worker.failed.connect(messages.append)
    worker.run()
    assert messages and "Out of memory" in messages[0]
    window.close()


def test_dialog_escape_reject_clears_overlay_and_stops_timer(context, qapp):
    context.menus["Analysis/Wavefunction/IGMH Analyzer..."]()
    window = context.windows[plugin.WINDOW_ID]
    assert window.load_file(os.path.join(FOLDER, "water_dimer.wfn"))
    window.spacing_spin.setValue(0.50)
    window.margin_spin.setValue(1.0)
    window.start_calculation()
    assert window._worker is not None and window._worker.wait(30000)
    qapp.processEvents()
    assert "igmh_surface" in context.plotter.actors
    assert window.timer.isActive()

    window.open_scatter()
    assert window._scatter is not None and len(window._scatter.figure.axes) > 0

    window.reject()
    assert not window.isVisible()
    assert not window.timer.isActive()
    assert "igmh_surface" not in context.plotter.actors
    assert window._scatter.grid is None
    assert len(window._scatter.figure.axes) == 0

    # Also verify close() hides the dialog cleanly
    window.show()
    assert window.isVisible()
    window.close()
    assert not window.isVisible()


def test_open_window_recovers_after_cpp_deleted(context, qapp):
    class DeletedWindow:
        def isVisible(self):
            raise RuntimeError("Internal C++ object already deleted.")

    context.windows[plugin.WINDOW_ID] = DeletedWindow()
    window = plugin._open_window(context)
    assert window is not None
    assert window.isVisible()
    window.close()

    # Also handle RuntimeError raised by discard(old) when old is hidden
    class BrokenHiddenWindow:
        def isVisible(self):
            return False

        def _stop_worker(self):
            raise RuntimeError("Internal C++ object already deleted.")

    context.windows[plugin.WINDOW_ID] = BrokenHiddenWindow()
    window2 = plugin._open_window(context)
    assert window2 is not None and window2.isVisible()
    window2.close()


def test_stale_frag_summary_edf_electrons_and_single_frag_partial_warning(
    context, qapp
):
    context.menus["Analysis/Wavefunction/IGMH Analyzer..."]()
    window = context.windows[plugin.WINDOW_ID]
    assert window.load_file(os.path.join(FOLDER, "water_dimer.wfn"))

    # Single fragment with partial coverage must warn about BOTH
    window.frag_edit.setText("1-2")
    summary = window.frag_summary.text()
    assert "Single fragment" in summary
    assert "4 atom(s) in no fragment" in summary

    # Load 2-atom HI (auto-detects identical text '1-2'): summary MUST refresh
    # and file_label must display all_electrons (54, including EDF cores)
    assert window.load_file(os.path.join(FOLDER, "gaussian_hi_lanl2dz.wfx"))
    assert window.frag_edit.text() == "1-2"
    assert "in no fragment" not in window.frag_summary.text()
    assert "54 electrons" in window.file_label.text()
    window.close()


def test_follow_host_clears_path_and_file_label(context, qapp):
    context.menus["Analysis/Wavefunction/IGMH Analyzer..."]()
    window = context.windows[plugin.WINDOW_ID]
    assert window.load_file(os.path.join(FOLDER, "water_dimer.wfn"))
    assert window.path.endswith("water_dimer.wfn")
    assert "water_dimer.wfn" in window.file_label.text()

    context.current_molecule = Chem.MolFromSmiles("C")
    window.follow_host()
    assert window.path == ""
    assert window.file_label.text() == "No file opened."
    assert window.file_label.toolTip() == ""
    assert "Open a file" in window.frag_summary.text()
    window.close()


def test_build_molecule_deuterium_and_tritium():
    from igmh_analyzer import gui as gui_mod

    class IsotopesWfn:
        symbols = ("O", "D", "T")
        coords = np.array([[0.0, 0.0, 0.0], [1.8, 0.0, 0.0], [-0.4, 1.7, 0.0]])

    mol = gui_mod.build_molecule(IsotopesWfn())
    assert [a.GetAtomicNum() for a in mol.GetAtoms()] == [8, 1, 1]
    assert [a.GetIsotope() for a in mol.GetAtoms()] == [0, 2, 3]


def test_restore_with_no_project_molecule_does_not_clear_host(
    context, qapp, monkeypatch
):
    context.menus["Analysis/Wavefunction/IGMH Analyzer..."]()
    window = context.windows[plugin.WINDOW_ID]
    assert context.current_molecule is None

    prep_spy = MagicMock(return_value=True)
    monkeypatch.setattr(window, "_prepare_host_for_new_file", prep_spy)
    ok = window.restore(
        os.path.join(FOLDER, "water_dimer.wfn"),
        fragments="1-3; 4-6",
    )
    assert ok is False
    assert prep_spy.call_count == 0
    assert window.wfn is None
    assert "No project molecule" in window.status.text()
    window.close()


def test_state_for_project_empty_when_closed_and_clear_overlay_tolerates_runtime_error(
    context, qapp
):
    context.menus["Analysis/Wavefunction/IGMH Analyzer..."]()
    window = context.windows[plugin.WINDOW_ID]
    assert window.load_file(os.path.join(FOLDER, "water_dimer.wfn"))
    assert window.isVisible()
    assert context.save().get("wfn", "").endswith("water_dimer.wfn")

    window.close()
    assert not window.isVisible()
    assert context.save() == {}

    class TornDownPlotter:
        def remove_actor(self, *_args, **_kwargs):
            raise RuntimeError("Plotter already torn down.")

        def render(self):
            raise RuntimeError("Plotter already torn down.")

    context.plotter = TornDownPlotter()
    window.clear_overlay()


def test_host_knows_that_bond_orders_are_unknown(context, monkeypatch):
    """Bonds come from the distances: the host must not offer to optimize them."""
    context.menus["Analysis/Wavefunction/IGMH Analyzer..."]()
    window = context.windows[plugin.WINDOW_ID]
    host = MagicMock(is_xyz_derived=False)
    monkeypatch.setattr(context, "get_main_window", lambda: host)
    window.load_file(os.path.join(FOLDER, "benzene.wfn"))
    assert host.is_xyz_derived is True
    mol = context.current_molecule
    assert mol.GetIntProp("_xyz_skip_checks") == 1
    assert sum(atom.GetTotalNumHs() for atom in mol.GetAtoms()) == 0
    assert mol.GetRingInfo().NumRings() == 1


def test_build_molecule_ghost_atoms_unbonded():
    from igmh_analyzer import gui as gui_mod
    from igmh_analyzer.wavefunction import BOHR_TO_ANGSTROM

    # Element-labeled zero-charge ghost O placed at covalent distance (0.96 A)
    # must get Z = 0 and zero bonds.
    class GhostWfn:
        symbols = ("O", "H", "O", "Bq")
        charges = np.array([8.0, 1.0, 0.0, 0.0])
        coords = (
            np.array(
                [
                    [0.0, 0.0, 0.0],
                    [0.96, 0.0, 0.0],
                    [0.0, 0.96, 0.0],
                    [0.48, 0.48, 0.0],
                ]
            )
            / BOHR_TO_ANGSTROM
        )

    mol = gui_mod.build_molecule(GhostWfn())
    assert [a.GetAtomicNum() for a in mol.GetAtoms()] == [8, 1, 0, 0]
    bonds = {
        tuple(sorted((b.GetBeginAtomIdx(), b.GetEndAtomIdx()))) for b in mol.GetBonds()
    }
    assert bonds == {(0, 1)}


def test_grid_worker_cancellation_uses_pure_python_event(monkeypatch):
    from igmh_analyzer import gui as gui_mod

    captured = {}

    def fake_compute_grid(_wfn, _fragments, **_kwargs):
        captured["cancelled"] = _kwargs["cancelled"]

    monkeypatch.setattr(gui_mod.igmh, "compute_grid", fake_compute_grid)
    worker = gui_mod._GridWorker(MagicMock(), [[0], [1]], 0.5, 1.0)
    worker.run()
    cancel_fn = captured["cancelled"]
    assert cancel_fn is not worker.isInterruptionRequested
    assert cancel_fn() is False
    worker.cancel()
    assert cancel_fn() is True


def test_export_reentrancy_during_file_dialog(context, qapp, tmp_path, monkeypatch):
    context.menus["Analysis/Wavefunction/IGMH Analyzer..."]()
    window = context.windows[plugin.WINDOW_ID]
    assert window.load_file(os.path.join(FOLDER, "water_dimer.wfn"))
    window.spacing_spin.setValue(0.50)
    window.margin_spin.setValue(1.0)
    window.start_calculation()
    assert window._worker is not None and window._worker.wait(30000)
    qapp.processEvents()
    assert window.grid is not None

    # Cube export: invalidation while QFileDialog is open must not crash or write
    cube_out = tmp_path / "reentrant.cube"

    def invalidate_and_return_cube(*_args, **_kwargs):
        window._invalidate_results()
        return (str(cube_out), "")

    monkeypatch.setattr(
        QtWidgets.QFileDialog, "getSaveFileName", invalidate_and_return_cube
    )
    window.export_cube()
    assert not cube_out.exists()

    # Recompute and test table CSV + scatter CSV + scatter image re-entrancy
    window.start_calculation()
    assert window._worker is not None and window._worker.wait(30000)
    qapp.processEvents()

    csv_out = tmp_path / "reentrant_atoms.csv"

    def invalidate_and_return_csv(*_args, **_kwargs):
        window._invalidate_results()
        return (str(csv_out), "")

    monkeypatch.setattr(
        QtWidgets.QFileDialog, "getSaveFileName", invalidate_and_return_csv
    )
    window.export_table_csv()
    assert not csv_out.exists()

    window.start_calculation()
    assert window._worker is not None and window._worker.wait(30000)
    qapp.processEvents()
    window.open_scatter()
    assert window._scatter is not None

    scatter_csv = tmp_path / "reentrant_scatter.csv"

    def close_scatter_and_return_csv(*_args, **_kwargs):
        window.close_scatter()
        return (str(scatter_csv), "")

    monkeypatch.setattr(
        QtWidgets.QFileDialog, "getSaveFileName", close_scatter_and_return_csv
    )
    window._scatter.export_csv()
    assert not scatter_csv.exists()

    window.open_scatter()
    scatter_img = tmp_path / "reentrant_scatter.png"

    def close_scatter_and_return_img(*_args, **_kwargs):
        window.close_scatter()
        return (str(scatter_img), "")

    monkeypatch.setattr(
        QtWidgets.QFileDialog, "getSaveFileName", close_scatter_and_return_img
    )
    window._scatter.save_image()
    assert not scatter_img.exists()
    window.close()


def test_project_keeps_grid_settings_that_were_not_calculated(context, qapp):
    context.menus["Analysis/Wavefunction/IGMH Analyzer..."]()
    window = context.windows[plugin.WINDOW_ID]
    assert window.load_file(os.path.join(FOLDER, "water_dimer.wfn"))
    window.spacing_spin.setValue(0.35)
    window.margin_spin.setValue(1.5)
    state = context.save()
    assert state["options"]["grid_spacing"] == 0.35
    assert state["options"]["grid_margin"] == 1.5
    window.spacing_spin.setValue(0.20)
    window.margin_spin.setValue(3.0)
    assert window.restore(state["wfn"], state["fragments"], state["options"])
    assert window.spacing_spin.value() == 0.35
    assert window.margin_spin.value() == 1.5
    window.close()


def test_scatter_range_boxes_always_show_the_drawn_range(qapp):
    from igmh_analyzer import igmh
    from igmh_analyzer.scatter_window import ScatterWindow
    from igmh_analyzer.wavefunction import read_wfn

    wfn = read_wfn(os.path.join(FOLDER, "water_dimer.wfn"))
    grid = igmh.compute_grid(wfn, [[0, 1, 2], [3, 4, 5]], spacing=0.5, margin=1.0)
    window = ScatterWindow(settings_mod.DEFAULTS)
    window.set_data(grid, settings_mod.DEFAULTS)

    def check():
        shown = window.x_min.value(), window.x_max.value()
        assert shown[0] < shown[1]
        assert window.figure.axes[0].get_xlim() == pytest.approx(shown)
        assert window.figure.axes[0].get_ylim()[1] == window.y_max.value()

    window.x_min.setValue(0.08)
    assert window.x_min.value() == 0.08
    check()
    window.y_max.setValue(0.05)
    check()
    window.x_max.setValue(-0.02)
    assert window.x_max.value() == -0.02
    check()
    window.x_min.setValue(0.5)
    check()
    window.x_max.setValue(-0.5)
    check()
    window.close()


def test_calculation_reads_a_rewritten_file_again(context, qapp, tmp_path, monkeypatch):
    with open(os.path.join(FOLDER, "water_dimer.wfn"), encoding="utf-8") as handle:
        text = handle.read()
    path = tmp_path / "job.wfn"
    path.write_text(text, encoding="utf-8")
    context.menus["Analysis/Wavefunction/IGMH Analyzer..."]()
    window = context.windows[plugin.WINDOW_ID]
    assert window.load_file(str(path))
    window.spacing_spin.setValue(0.50)
    window.margin_spin.setValue(1.0)
    window.frag_edit.setText("1-3; 4-5")

    def calculate():
        window.start_calculation()
        assert window._worker is not None and window._worker.wait(30000)
        qapp.processEvents()
        return window.grid

    first = calculate()
    molecule, shown = context.current_molecule, context.draw_calls
    assert calculate().rho == pytest.approx(first.rho)
    assert context.draw_calls == shown  # an unchanged file is not read again

    # Same molecule, another density: used at once, with the same fragments.
    assert text.count("OCC NO =   2.00000000") == 10
    path.write_text(
        text.replace("OCC NO =   2.00000000", "OCC NO =   1.00000000"),
        encoding="utf-8",
    )
    second = calculate()
    assert second.rho == pytest.approx(0.5 * first.rho)
    assert second.fragments == first.fragments
    assert context.current_molecule is molecule

    # A file that cannot be read stops the calculation.
    critical = MagicMock()
    monkeypatch.setattr(QtWidgets.QMessageBox, "critical", critical)
    path.write_text("broken", encoding="utf-8")
    window.start_calculation()
    assert critical.call_count == 1 and window._worker is None

    # Another molecule: shown first, and the fragments are detected again.
    with open(os.path.join(FOLDER, "h2o_631gd.wfn"), encoding="utf-8") as handle:
        path.write_text(handle.read(), encoding="utf-8")
    window.start_calculation()
    assert window._worker is None and window.grid is None
    assert "another geometry" in window.status.text()
    assert context.current_molecule.GetNumAtoms() == 3
    assert window.frag_edit.text() == "1-3"
    assert calculate() is not None

    # A file that is gone does not stop anything.
    path.unlink()
    assert calculate() is not None
    window.close()


def test_window_says_that_the_isovalue_gives_no_surface(context, qapp):
    context.menus["Analysis/Wavefunction/IGMH Analyzer..."]()
    window = context.windows[plugin.WINDOW_ID]
    assert window.load_file(os.path.join(FOLDER, "water_dimer.wfn"))
    window.spacing_spin.setValue(0.50)
    window.margin_spin.setValue(1.0)
    window.start_calculation()
    assert window._worker is not None and window._worker.wait(30000)
    qapp.processEvents()
    assert "igmh_surface" in context.plotter.actors
    assert "No δg surface" not in window.status.text()

    window.iso_spin.setValue(0.30)  # delta-g_inter stays below 0.04
    assert "igmh_surface" not in context.plotter.actors
    assert "Done:" in window.status.text()
    assert "No δg surface at the isovalue 0.3000 a.u." in window.status.text()
    assert f"{window.grid.dg_inter.max():.4g} a.u." in window.status.text()

    window.show_check.setChecked(False)
    assert "No δg surface" not in window.status.text()
    window.show_check.setChecked(True)
    window.iso_spin.setValue(0.005)
    assert "igmh_surface" in context.plotter.actors
    assert "No δg surface" not in window.status.text()
    window.close()


def test_window_warns_of_missing_orbitals(context, qapp, monkeypatch):
    from igmh_analyzer import gui

    def read_without_an_orbital(path):
        wfn = read(path)
        wfn.occupations[-1] = 1.63
        return wfn

    read = gui.read_wfn
    monkeypatch.setattr(gui, "read_wfn", read_without_an_orbital)
    context.menus["Analysis/Wavefunction/IGMH Analyzer..."]()
    window = context.windows[plugin.WINDOW_ID]
    assert window.load_file(os.path.join(FOLDER, "water_dimer.wfn"))
    assert "The orbitals hold 19.63 electrons" in window.status.text()
    assert "Verify fragments" in window.status.text()

    window.spacing_spin.setValue(0.50)
    window.margin_spin.setValue(1.0)
    window.start_calculation()
    assert window._worker is not None and window._worker.wait(30000)
    qapp.processEvents()
    assert "Done:" in window.status.text()
    assert "The orbitals hold 19.63 electrons" in window.status.text()
    window.close()


MENU = "Analysis/Wavefunction/IGMH Analyzer..."


def _opened(context, name="water_dimer.wfn"):
    context.menus[MENU]()
    window = context.windows[plugin.WINDOW_ID]
    assert window.load_file(os.path.join(FOLDER, name))
    window.spacing_spin.setValue(0.5)
    window.margin_spin.setValue(1.5)
    return window


def _finish(window, qapp):
    window.start_calculation()
    assert window._worker.wait(30000)
    qapp.processEvents()


def _calculated(context, qapp):
    window = _opened(context)
    _finish(window, qapp)
    assert "igmh_surface" in context.plotter.actors
    return window


def _copy(target, name="water_dimer.wfn"):
    with open(os.path.join(FOLDER, name), encoding="utf-8") as handle:
        target.write_text(handle.read(), encoding="utf-8")
    return target


class FakeHost:
    """The parts of the main window that a new document needs, with its undo rules."""

    def __init__(self, context):
        self.context, self.is_xyz_derived = context, False
        self.undo_stack, self.redo_stack = [None], []
        self.has_unsaved_changes, self.asked, self.titles = False, 0, 0
        self.edit_actions_manager = self.state_manager = self
        self.answer = True

    def check_unsaved_changes(self):
        self.asked += 1
        return self.answer

    def clear_all(self, skip_check=False):
        self.context._current_molecule = None
        self.undo_stack, self.redo_stack = [None], []
        self.context.project = None
        for reset in self.context.resets:
            reset()

    def reset_history(self):
        self.undo_stack, self.redo_stack = [self.context.current_molecule], []
        self.has_unsaved_changes = True

    def set_has_unsaved_changes(self, value):
        self.has_unsaved_changes = value

    def update_window_title(self):
        self.titles += 1


def _with_host(context, monkeypatch):
    host = FakeHost(context)
    window = _opened(context)  # a FakeHost is no parent for it
    monkeypatch.setattr(context, "get_main_window", lambda: host)
    return host, window


def test_undo_after_opening_keeps_the_molecule(context, qapp, monkeypatch):
    host, window = _with_host(context, monkeypatch)
    assert window.load_file(os.path.join(FOLDER, "benzene.wfn"))
    assert host.undo_stack == [context.current_molecule]
    assert context.current_molecule.GetNumAtoms() == 12
    assert not host.has_unsaved_changes and host.titles == 1
    window.close()


def test_menu_loads_the_file_the_host_shows_now(context, qapp, monkeypatch, tmp_path):
    """Another functional or charge: the same nuclei in another file."""
    host, window = _with_host(context, monkeypatch)
    _finish(window, qapp)
    grid = window.grid
    window.frag_edit.setText("1-3;4-6")

    other = _copy(tmp_path / "other.wfn")
    shown = context.current_molecule
    context.project = str(other)
    window.follow_host()
    assert "igmh_surface" not in context.plotter.actors
    assert "now shows other.wfn" in window.status.text()
    assert "still holds water_dimer.wfn" in window.status.text()
    assert window.grid is grid and context.save() == {}
    window.start_calculation()
    assert window._worker is None

    # Saved as a project, the document is still that of the other file.
    context.project = str(tmp_path / "work.pmeprj")
    window.follow_host()
    assert "igmh_surface" not in context.plotter.actors

    context.project = str(other)
    host.has_unsaved_changes = True
    context.menus[MENU]()
    assert context.windows[plugin.WINDOW_ID] is window
    assert window.path == str(other) and window.grid is None
    assert window.frag_edit.text() == "1-3;4-6"  # typed for the same atoms
    assert context.current_molecule is shown and host.asked == 0
    assert host.undo_stack == [shown] and host.has_unsaved_changes

    # Steps the user can undo are not lost.
    host.undo_stack = [None, shown]
    context.project = str(_copy(tmp_path / "third.wfn"))
    context.menus[MENU]()
    assert window.path == context.project and host.undo_stack == [None, shown]
    window.close()


def test_saving_the_project_does_not_hide_the_surface(context, qapp, tmp_path):
    window = _calculated(context, qapp)
    for name in ("one.pmeprj", "two.pmeprj"):
        context.project = str(tmp_path / name)
        window.follow_host()
        assert "igmh_surface" in context.plotter.actors
        assert context.save()["wfn"] == window.path
    window.close()


def test_moved_atoms_hide_the_surface_until_undo(context, qapp):
    window = _calculated(context, qapp)
    before, grid = context.current_molecule, window.grid
    moved = Chem.Mol(before)
    moved.GetConformer().SetAtomPosition(1, (3.0, 0.0, 0.0))
    context.current_molecule = moved
    window.follow_host()
    assert "igmh_surface" not in context.plotter.actors
    assert "Undo brings it back" in window.status.text()
    assert context.save() == {}
    window.start_calculation()
    assert window._worker is None

    context.current_molecule = before
    window.follow_host()
    assert window.grid is grid and "igmh_surface" in context.plotter.actors
    assert "Done" in window.status.text()
    window.close()


def test_stop_worker_does_not_wait_for_ever(context, qapp):
    from igmh_analyzer import workers

    window = _opened(context)
    worker = MagicMock()
    worker.wait.return_value = False
    worker.isRunning.return_value = True
    window._worker = worker
    window._stop_worker()
    worker.wait.assert_called_once_with(5000)
    worker.setParent.assert_called_once_with(None)
    worker.deleteLater.assert_not_called()
    assert worker in workers._DETACHED_WORKERS and window._worker is None
    for call in worker.finished.connect.call_args_list:
        call.args[0]()
    assert worker not in workers._DETACHED_WORKERS
    window.close()


def test_same_fragments_keep_the_results(context, qapp):
    window = _calculated(context, qapp)
    grid = window.grid
    for text in ("1-3; 4-6 ", "1,2,3;4-6", "1-3; 4-6;"):
        window.frag_edit.setText(text)
        assert window.grid is grid
    for text in ("1-3; 4-5", "1-3; 4-"):
        window.grid = grid
        window.frag_edit.setText(text)
        assert window.grid is None
    window.close()


def test_edits_mark_the_project_but_opening_does_not(context, qapp):
    from PySide6.QtTest import QTest

    window = _opened(context)
    state = json.loads(json.dumps(context.save()))
    state["options"].update(isovalue=0.02, opacity=0.4, grid_spacing=0.45)
    state["fragments"] = "1,2; 3; 4-6"
    context.modified = 0
    assert window.restore(state["wfn"], state["fragments"], state["options"])
    assert context.modified == 0

    steps = (
        lambda: QTest.keyClicks(window.frag_edit, " "),
        window.auto_frag_button.click,
        lambda: window.iso_spin.setValue(0.01),
        lambda: window.margin_spin.setValue(2.5),
    )
    for count, step in enumerate(steps, 1):
        step()
        assert context.modified == count
    window.change_settings({"isovalue": 0.01})  # as it was
    window.change_settings({"scatter_y_max": 0.2})  # not part of a project
    window.auto_frag_button.click()
    assert context.modified == len(steps)
    window.close()


def test_project_options_do_not_become_the_defaults(context, qapp):
    window = _opened(context)
    state = json.loads(json.dumps(context.save()))
    state["options"].update(isovalue=0.02, colormap="viridis", grid_spacing=0.45)
    state["options"].update(color_min=0.06, color_max=0.2)
    assert window.restore(state["wfn"], state["fragments"], state["options"])
    _finish(window, qapp)
    window.opacity_spin.setValue(0.4)
    saved = settings_mod.load_settings()
    assert saved["opacity"] == 0.4
    for key in ("isovalue", "colormap", "grid_spacing", "color_min", "color_max"):
        assert saved[key] == settings_mod.DEFAULTS[key]
    window.cmin_spin.setValue(0.07)  # both ends belong together
    saved = settings_mod.load_settings()
    assert (saved["color_min"], saved["color_max"]) == (0.07, 0.2)
    window.close()


def test_surface_colour_can_be_exported(context, qapp, tmp_path, monkeypatch):
    window = _calculated(context, qapp)
    offered = []

    def dialog(_parent, _title, name, _filters):
        offered.append(name)
        return str(tmp_path / name), ""

    monkeypatch.setattr(QtWidgets.QFileDialog, "getSaveFileName", dialog)
    for action in window.cube_button.menu().actions():
        action.trigger()
    assert offered == ["igmh_dg_inter.cube", "igmh_sign_lambda2_rho.cube"]
    lines = (tmp_path / offered[1]).read_text(encoding="utf-8").splitlines()
    values = np.array(" ".join(lines[6 + 6 :]).split(), dtype=float)
    assert values == pytest.approx(window.grid.sign_lambda2_rho.ravel(), rel=1e-5)
    window.close()


def test_failed_drawing_is_reported(context, qapp, monkeypatch):
    from igmh_analyzer import igmh

    window = _calculated(context, qapp)

    def fail(*_args, **_kwargs):
        raise MemoryError("Unable to allocate")

    monkeypatch.setattr(igmh, "isosurface_mesh", fail)
    window.change_settings({"isovalue": 0.02})
    assert "could not be drawn: Unable to allocate" in window.status.text()
    window.close()


def test_rewritten_file_that_is_not_read_is_mentioned(
    context, qapp, tmp_path, monkeypatch
):
    host, window = _with_host(context, monkeypatch)
    path = _copy(tmp_path / "w.wfn")
    assert window.load_file(str(path))
    _copy(path, "benzene.wfn")
    host.answer = False  # Cancel in the question about unsaved changes
    window.start_calculation()
    assert window._worker is None
    assert "was not read again" in window.status.text()
    window.close()


def _open_project(context, qapp, state):
    context.load(state)
    for _ in range(3):
        qapp.processEvents()


def test_project_without_its_file_loses_nothing(context, qapp, tmp_path):
    path = _copy(tmp_path / "w.wfn")
    window = _opened(context)
    assert window.load_file(str(path))
    window.frag_edit.setText("1,2; 3; 4-6")
    state = json.loads(json.dumps(context.save()))
    window.close()
    path.unlink()

    molecule = context.current_molecule
    context.project = str(tmp_path / "p.pmeprj")
    _open_project(context, qapp, state)
    assert "was not found" in context.messages[-1]
    assert context.save() == state
    context._current_molecule = Chem.MolFromSmiles("C")  # another document
    assert context.save() == {}
    context._current_molecule = molecule
    for reset in context.resets:
        reset()
    assert context.save() == {}


def test_copied_project_reads_the_file_beside_it(context, qapp, tmp_path):
    for name in ("old", "new"):
        (tmp_path / name).mkdir()
        _copy(tmp_path / name / "w.wfn")
    window = _opened(context)
    assert window.load_file(str(tmp_path / "old" / "w.wfn"))
    state = json.loads(json.dumps(context.save()))
    context.project = str(tmp_path / "new" / "p.pmeprj")
    _open_project(context, qapp, state)
    window = context.windows[plugin.WINDOW_ID]
    assert window.path == str(tmp_path / "new" / "w.wfn")
    window.close()


def test_closed_window_releases_the_results(context, qapp):
    for close in ("close", "reject"):
        window = _calculated(context, qapp)
        getattr(window, close)()
        assert window.grid is None and window.wfn is None


def test_scatter_csv_names_its_limits(context, qapp, tmp_path, monkeypatch):
    window = _calculated(context, qapp)
    window.open_scatter()
    path = tmp_path / "s.csv"
    monkeypatch.setattr(
        QtWidgets.QFileDialog, "getSaveFileName", lambda *a: (str(path), "")
    )
    window._scatter.export_csv()
    lines = path.read_text(encoding="utf-8").splitlines()
    rows = len(lines) - 4
    assert 0 < rows < window.grid.n_points
    assert lines[2] == (
        f"# {rows} of {window.grid.n_points} grid points, cut at the limits of the "
        "plot: sign_lambda2_rho -0.05 to 0.05, dg_inter above 0 up to 0.1 a.u."
    )
    window.close()


def test_scatter_title_shows_any_file_name(context, qapp, tmp_path, monkeypatch):
    from types import SimpleNamespace

    from igmh_analyzer import scatter_window

    window = _opened(context)
    assert window.load_file(str(_copy(tmp_path / "a$b^$c.wfn")))
    _finish(window, qapp)
    window.open_scatter()
    window._scatter.canvas.draw()  # no formula
    assert "a$b^$c.wfn" in window._scatter.figure.axes[0].get_title()
    window.close()

    fonts = [SimpleNamespace(name="DejaVu Sans"), SimpleNamespace(name="Meiryo")]
    monkeypatch.setattr(scatter_window.fontManager, "ttflist", fonts)
    assert scatter_window.title_fonts("IGMH — a.wfn") == ["sans-serif"]
    assert scatter_window.title_fonts("IGMH — 水.wfn") == ["sans-serif", "Meiryo"]


def test_summary_names_metals_taken_as_ions(context, qapp, monkeypatch):
    window = _opened(context)
    monkeypatch.setattr(window.wfn, "symbols", ["Na", "H", "H", "O", "H", "H"])
    monkeypatch.setattr(window.wfn, "charges", np.array([11.0, 1, 1, 8, 1, 1]))
    window.frag_edit.setText("1; 2-6")
    assert "Na1: taken as ion(s)" in window.frag_summary.text()
    window.frag_edit.setText("1-3; 4-6")
    assert "ion" not in window.frag_summary.text()
    window.close()


# -- result files and cube files ---------------------------------------------


def _through_dialogs(monkeypatch, save=None, load=None):
    """Answer the file dialogs of the Results button."""
    from igmh_analyzer import results_button

    dialog = results_button.QFileDialog
    several = isinstance(load, list)
    monkeypatch.setattr(dialog, "getSaveFileName", lambda *_a: (save or "", ""))
    monkeypatch.setattr(
        dialog, "getOpenFileName", lambda *_a: ("" if several else load, "")
    )
    monkeypatch.setattr(dialog, "getOpenFileNames", lambda *_a: (load, ""))


def _saved(window, monkeypatch, path):
    """Save the results of *window* with its button."""
    button = window.results_button
    button.update_actions()
    assert button.save_action.isEnabled() and button.load_action.isEnabled()
    # The ending is added; the system has asked before a name that exists comes back.
    name = str(path) if path.exists() else str(path)[: -len(".npz")]
    _through_dialogs(monkeypatch, save=name)
    button.save_action.trigger()
    assert path.is_file()
    return str(path)


def _finish_or_reuse(window, qapp):
    """Calculate; an unchanged grid in memory needs no worker."""
    window.start_calculation()
    if window._worker is not None:
        assert window._worker.wait(30000)
        qapp.processEvents()


def test_results_come_back_without_the_wavefunction_file(
    context, qapp, tmp_path, monkeypatch
):
    context.menus[MENU]()
    window = context.windows[plugin.WINDOW_ID]
    window.results_button.update_actions()
    assert not window.results_button.save_action.isEnabled()
    copied = _copy(tmp_path / "copy.wfn")
    assert window.load_file(str(copied))
    window.spacing_spin.setValue(0.5)
    window.margin_spin.setValue(2.0)
    window.iso_spin.setValue(0.008)
    _finish(window, qapp)
    grid, options = window.grid, context.save()["options"]
    path = _saved(window, monkeypatch, tmp_path / "saved.npz")
    window.close()
    copied.unlink()

    context._current_molecule = None
    context.menus[MENU]()
    window = context.windows[plugin.WINDOW_ID]
    assert window.grid is None
    modified = context.modified
    _through_dialogs(monkeypatch, load=path)
    window.results_button.load_action.trigger()
    for name in ("rho", "dg_inter", "dg_total", "sign_lambda2_rho", "atom_dg_inter"):
        assert np.allclose(getattr(window.grid, name), getattr(grid, name), rtol=1e-6)
    assert window.grid.spacing == grid.spacing and window.grid.version == grid.version
    assert "igmh_surface" in context.plotter.actors
    assert window._worker is None and context.modified == modified
    assert "calculated with v" in window.status.text()
    assert window.iso_spin.value() == 0.008
    state = json.loads(json.dumps(context.save()))
    assert state["options"] == options and state["wfn"] == path

    # The wavefunction is in the file as well.
    window.spacing_spin.setValue(0.48)
    _finish(window, qapp)
    assert window.grid.spacing == 0.48
    window.close()

    # A project that names the result file shows the results at once.
    context.plotter.actors.clear()
    context.load(state)
    for _ in range(3):
        qapp.processEvents()
    window = context.windows[plugin.WINDOW_ID]
    assert window.grid.spacing == 0.5
    assert "igmh_surface" in context.plotter.actors
    window.close()


def test_results_beside_the_open_wavefunction_file(
    context, qapp, tmp_path, monkeypatch
):
    context.menus[MENU]()
    window = context.windows[plugin.WINDOW_ID]
    source = str(_copy(tmp_path / "copy.wfn"))
    assert window.load_file(source)
    window.spacing_spin.setValue(0.5)
    _finish(window, qapp)
    context.project = source  # as opened by the host
    path = _saved(window, monkeypatch, tmp_path / "saved.npz")
    molecule = context.current_molecule
    assert window.load_file(path)
    assert context.current_molecule is molecule  # the document stays
    window.follow_host()
    assert "igmh_surface" in context.plotter.actors
    context.menus[MENU]()  # only raises the window
    assert window.path == path and window.grid is not None

    # Saving over the open file is no change by somebody else.
    _saved(window, monkeypatch, tmp_path / "saved.npz")
    _finish_or_reuse(window, qapp)
    assert window.path == path and "changed" not in window.status.text()

    context.project = str(_copy(tmp_path / "another.wfn"))
    window.follow_host()
    assert "igmh_surface" not in context.plotter.actors
    window.close()


def test_foreign_result_files_are_refused(context, tmp_path, monkeypatch):
    from igmh_analyzer.results import Results, save_results

    context.menus[MENU]()
    window = context.windows[plugin.WINDOW_ID]
    assert window.load_file(os.path.join(FOLDER, "water_dimer.wfn"))
    wfn, shown = window.wfn, []
    monkeypatch.setattr(
        QtWidgets.QMessageBox, "critical", lambda *a: shown.append(a[2])
    )
    foreign, damaged = str(tmp_path / "a.npz"), str(tmp_path / "b.npz")
    save_results(foreign, "Another Analyzer", Results({"wfn": wfn}))
    save_results(damaged, gui_module()._RESULTS, Results({"wfn": wfn}))
    assert not window.load_file(foreign) and "Another Analyzer" in shown[0]
    assert not window.load_file(damaged) and "results" in shown[1]
    assert window.wfn is wfn
    window.close()


def gui_module():
    from igmh_analyzer import gui

    return gui


def test_exported_cubes_give_the_same_surface(context, qapp, tmp_path, monkeypatch):
    from igmh_analyzer import igmh

    window = _calculated(context, qapp)
    before = context.plotter.actors["igmh_surface"]
    paths = [str(tmp_path / name) for name in ("a.cube", "b.cube")]
    for path, field in zip(paths, ("sign_lambda2_rho", "dg_inter")):
        igmh.write_cube(path, window.wfn, window.grid, field)
    _through_dialogs(monkeypatch, load=paths)
    window.results_button.cube_action.trigger()
    after = context.plotter.actors["igmh_surface"]
    assert after.n_points == pytest.approx(before.n_points, rel=0.01)
    assert np.allclose(after.bounds, before.bounds, atol=0.01)
    assert "does not store cube files" in window.status.text()
    assert window.table.rowCount() == 0 and not window.export_button.isEnabled()
    for widget in (window.calc_button, window.frag_edit, window.qty_choice):
        assert not widget.isEnabled()
    window.open_scatter()
    window.close_scatter()
    assert context.save() == {}

    saved = _saved(window, monkeypatch, tmp_path / "saved.npz")
    assert window.load_file(os.path.join(FOLDER, "water_dimer.wfn"))
    assert window.calc_button.isEnabled() and window.qty_choice.isEnabled()
    assert window.load_file(saved)
    assert "igmh_surface" in context.plotter.actors
    window.close()


def test_the_quantity_of_a_cube_file():
    from igmh_analyzer.igmh import cube_quantity

    assert cube_quantity("dimer_dg_intra.cub title") == "dg_intra"
    assert cube_quantity("IGMH Analyzer v1 (dg_total)") == "dg_total"
    assert cube_quantity("dg_inter.cub") == cube_quantity("x.cube") == "dg_inter"


OWN_MATERIAL = {"ambient": 0.1, "diffuse": 0.9, "specular": 0.2}
SOFT_MATERIAL = {"ambient": 0.65, "diffuse": 0.25, "specular": 0.0}


class MaterialPlotter(FakePlotter):
    """Gives each actor a real material, and remembers the actors it removed."""

    def __init__(self):
        super().__init__()
        self.removed = []

    @staticmethod
    def actor():
        actor = pv.Actor()
        for key, value in OWN_MATERIAL.items():
            setattr(actor.prop, key, value)
        return actor

    def add_mesh(self, mesh, name, **kwargs):
        assert not set(kwargs) & set(OWN_MATERIAL)
        super().add_mesh(mesh, name, **kwargs)
        self.actors[name] = self.actor()

    def remove_actor(self, name, render=True):
        if name in self.actors:
            self.removed.append(self.actors[name])
        super().remove_actor(name, render=render)


def _material(actor):
    return {key: getattr(actor.prop, key) for key in OWN_MATERIAL}


def _surfaces(context):
    shown = [context.plotter.actors[name] for name in ("igmh_surface",)]
    assert _material(context.plotter.actors["atoms"]) == _material(pv.Actor())
    return shown


def test_soft_shading_changes_only_the_surface_and_survives_a_redraw(context, qapp):
    context.plotter = MaterialPlotter()
    window = _calculated(context, qapp)
    assert window.soft_check.text() == "Soft shading"
    assert not window.soft_check.isChecked()
    first = _surfaces(context)
    assert all(_material(actor) == OWN_MATERIAL for actor in first)

    for _ in range(2):  # applied to the surface that is shown, without drawing it anew
        window.soft_check.setChecked(True)
        assert all(a is b for a, b in zip(_surfaces(context), first))
        assert all(_material(actor) == SOFT_MATERIAL for actor in first)
        window.soft_check.setChecked(False)
        assert all(a is b for a, b in zip(_surfaces(context), first))
        assert all(_material(actor) == OWN_MATERIAL for actor in first)

    window.soft_check.setChecked(True)
    window.opacity_spin.setValue(0.5)
    window.draw() if hasattr(window, "draw") else window._redraw()
    again = _surfaces(context)
    assert all(a is not b for a, b in zip(again, first))
    assert all(_material(actor) == SOFT_MATERIAL for actor in again)
    window.soft_check.setChecked(
        False
    )  # also right for a surface drawn while it was on
    assert all(_material(actor) == OWN_MATERIAL for actor in _surfaces(context))
    window.close()


def test_soft_shading_values_can_be_changed(context, qapp):
    context.plotter = MaterialPlotter()
    window = _calculated(context, qapp)
    check = window.soft_check
    values = {key: spin.value() for key, spin in check.spins.items()}
    assert values == SOFT_MATERIAL
    assert not any(spin.isEnabled() for spin in check.spins.values())
    first = _surfaces(context)
    check.setChecked(True)
    assert all(spin.isEnabled() for spin in check.spins.values())
    chosen = {"ambient": 0.4, "diffuse": 0.5, "specular": 0.3}
    for key, value in chosen.items():
        check.spins[key].setValue(value)
    assert all(a is b for a, b in zip(_surfaces(context), first))
    assert all(_material(actor) == chosen for actor in first)
    window.opacity_spin.setValue(0.5)
    assert all(_material(actor) == chosen for actor in _surfaces(context))
    check.setChecked(False)
    assert not any(spin.isEnabled() for spin in check.spins.values())
    assert all(_material(actor) == OWN_MATERIAL for actor in _surfaces(context))
    check.setChecked(True)  # the values stay until the window is closed
    assert all(_material(actor) == chosen for actor in _surfaces(context))
    window.close()
    assert {key: spin.value() for key, spin in check.spins.items()} == SOFT_MATERIAL
    window = _calculated(context, qapp)
    values = {key: spin.value() for key, spin in window.soft_check.spins.items()}
    assert values == SOFT_MATERIAL
    window.close()


@pytest.mark.parametrize("leave", ["close", "reject", "new document"])
def test_soft_shading_ends_with_the_window(context, qapp, leave):
    context.plotter = MaterialPlotter()
    window = _calculated(context, qapp)
    window.soft_check.setChecked(True)
    shown = _surfaces(context)
    context.plotter.removed.clear()
    if leave == "new document":
        for reset in context.resets:
            reset()
    else:
        getattr(window, leave)()
    assert not window.isVisible() and not window.soft_check.isChecked()
    assert set(shown) <= set(context.plotter.removed)
    assert all(_material(actor) == OWN_MATERIAL for actor in shown)
    assert list(context.plotter.actors) == ["atoms"]
    assert _material(context.plotter.actors["atoms"]) == _material(pv.Actor())

    window = _calculated(context, qapp)
    assert not window.soft_check.isChecked()
    assert all(_material(actor) == OWN_MATERIAL for actor in _surfaces(context))
    window.close()


def test_soft_shading_is_not_stored(context, qapp, tmp_path, monkeypatch):
    context.plotter = MaterialPlotter()
    window = _calculated(context, qapp)
    project, modified = context.save(), context.modified
    plain = _saved(window, monkeypatch, tmp_path / "plain.npz")
    window.soft_check.setChecked(True)
    assert context.save() == project and context.modified == modified
    assert not any("soft" in key for key in window.settings)
    path = _saved(window, monkeypatch, tmp_path / "soft.npz")
    with np.load(plain) as one, np.load(path) as other:
        assert set(one.files) == set(other.files)
        assert all(np.array_equal(one[key], other[key]) for key in one.files)

    assert window.load_file(path)  # the option stays as it is
    assert window.soft_check.isChecked()
    assert all(_material(actor) == SOFT_MATERIAL for actor in _surfaces(context))
    window.close()
    assert not list(tmp_path.glob("settings.json")) or "soft" not in (
        tmp_path / "settings.json"
    ).read_text(encoding="utf-8")


def test_color_bar_can_be_switched_off(context, qapp, tmp_path, monkeypatch):
    plotter = context.plotter = MaterialPlotter()
    shown = []
    add_mesh = plotter.add_mesh

    def recorded(mesh, name, show_scalar_bar=None, **kwargs):
        shown.append(show_scalar_bar)
        add_mesh(mesh, name, show_scalar_bar=show_scalar_bar, **kwargs)

    plotter.add_mesh = recorded
    window = _calculated(context, qapp)
    assert window.bar_check.isChecked() and set(shown) == {True}
    window.soft_check.setChecked(True)
    project = context.save()
    shown.clear()
    window.bar_check.setChecked(False)
    assert shown == [False]
    window.opacity_spin.setValue(0.5)
    assert shown == [False, False]
    window.opacity_spin.setValue(0.85)
    assert all(_material(actor) == SOFT_MATERIAL for actor in _surfaces(context))
    assert context.save() == project
    path = _saved(window, monkeypatch, tmp_path / "saved.npz")
    shown.clear()
    assert window.load_file(path)
    assert not window.bar_check.isChecked() and set(shown) == {False}
    shown.clear()
    window.bar_check.setChecked(True)
    assert shown == [True]
    window.bar_check.setChecked(False)
    window.close()

    shown.clear()
    window = _calculated(context, qapp)
    assert window.bar_check.isChecked() and set(shown) == {True}
    window.close()


def test_color_bar_is_at_the_bottom_right_and_goes_with_the_surface(context, qapp):
    """PyVista removes a bar by itself only if it chose the place."""
    plotter = context.plotter = MaterialPlotter()
    bars = {}
    add_mesh = plotter.add_mesh

    def recorded(mesh, name, show_scalar_bar=None, scalar_bar_args=None, **kwargs):
        if show_scalar_bar and scalar_bar_args:
            bars[scalar_bar_args["title"]] = scalar_bar_args
        add_mesh(mesh, name, **kwargs)

    def remove_scalar_bar(title, render=True):
        del bars[title]

    plotter.add_mesh, plotter.remove_scalar_bar = recorded, remove_scalar_bar
    window = _calculated(context, qapp)
    (bar,) = bars.values()
    assert bar["position_x"] + bar["width"] == pytest.approx(0.95)
    assert bar["position_y"] < 0.1 and not bar["vertical"]
    window.bar_check.setChecked(False)
    assert not bars
    window.bar_check.setChecked(True)
    assert len(bars) == 1
    window.close()
    assert not bars
