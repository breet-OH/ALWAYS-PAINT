"""Whole-image DL / PAINT aligner and merge, V2 (cross-platform, PyQt6).

The PAINT channel is rendered directly from the HDF5 localization table using
Picasso's own render routine with the reference settings (smooth blur, density
0.0..1.0, magma LUT), so PAINT.png reproduces the reference view pixel for
pixel. The DL TIFF is upscaled to the same display grid, and Merge.png adds
the two channels. Alignment controls keep V1's dx/dy nudge steps.

Run with::

    uv run offsetshift
"""

from __future__ import annotations

import os
import sys
from dataclasses import replace

from PyQt6 import QtCore, QtGui, QtWidgets

from . import core

__version__ = core.__version__

DEFAULT_OUTPUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "output")
BLUR_CHOICES = (
    ("One-pixel (smooth)", "smooth"),
    ("None", None),
    ("Global loc. prec. (convolve)", "convolve"),
    ("Individual loc. prec. (gaussian)", "gaussian"),
)
PAINT_LUTS = ("magma", "inferno", "viridis", "plasma", "gray")


class ZoomGraphicsView(QtWidgets.QGraphicsView):
    """Graphics view with wheel zoom around the cursor."""

    def wheelEvent(self, event: QtGui.QWheelEvent):
        factor = 1.25 if event.angleDelta().y() > 0 else 1.0 / 1.25
        self.scale(factor, factor)
        event.accept()


class FileRow(QtWidgets.QWidget):
    """A role button plus an elided file/folder name with the full path in a tooltip."""

    def __init__(self, role: str, on_browse, parent=None):
        super().__init__(parent)
        layout = QtWidgets.QHBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        self.button = QtWidgets.QPushButton(role)
        self.button.clicked.connect(on_browse)
        self.check = QtWidgets.QLabel("✗")
        self.check.setFixedWidth(14)
        self.check.setAlignment(QtCore.Qt.AlignmentFlag.AlignCenter)
        self.label = QtWidgets.QLabel("(none)")
        self.label.setStyleSheet("color: #666666;")
        self.label.setMinimumWidth(60)
        self.label.mousePressEvent = lambda _event: on_browse()
        layout.addWidget(self.button, stretch=0)
        layout.addWidget(self.check, stretch=0)
        layout.addWidget(self.label, stretch=1)

    def set_path(self, path: str):
        self.label.setToolTip(path or "")
        ok = bool(path) and os.path.exists(path)
        self.check.setText("✓" if ok else "✗")
        self.check.setStyleSheet(
            "color: #009E73; font-weight: bold;" if ok else "color: #D55E00; font-weight: bold;"
        )
        if not path:
            self.label.setText("(none)")
            self.label.setStyleSheet("color: #666666;")
            return
        name = os.path.basename(path.rstrip(os.sep)) or path
        metrics = self.label.fontMetrics()
        elided = metrics.elidedText(name, QtCore.Qt.TextElideMode.ElideMiddle, 170)
        self.label.setText(elided)
        self.label.setStyleSheet("color: #222222;")


class WholeImageMergeWindow(QtWidgets.QMainWindow):
    """Viewer and alignment controls for a whole DL / PAINT pair."""

    def __init__(self):
        super().__init__()
        self.setWindowTitle(f"OffsetShift V{__version__} — DL/PAINT Offset Detector")
        self.resize(1320, 940)
        self.pair = None
        self.dx = 0.0
        self.dy = 0.0
        self.alignment_score = None
        self.dl_bnc_mode = "auto"
        self.paths = {"dl": "", "locs": "", "settings": "", "out": DEFAULT_OUTPUT}
        self.rows = {}
        self.render_timer = QtCore.QTimer(self)
        self.render_timer.setSingleShot(True)
        self.render_timer.setInterval(150)
        self.render_timer.timeout.connect(self.apply_render_settings)
        self.init_ui()

    def init_ui(self):
        central = QtWidgets.QWidget()
        self.setCentralWidget(central)
        main = QtWidgets.QHBoxLayout(central)

        panel = QtWidgets.QWidget()
        panel.setMinimumWidth(360)
        panel.setMaximumWidth(400)
        column = QtWidgets.QVBoxLayout(panel)
        main.addWidget(panel, stretch=0)

        # View menu: match Picasso:Render's shortcut (verified in 0.10.3 render.py).
        menubar = self.menuBar()
        view_menu = menubar.addMenu("View")
        self.fit_action = QtGui.QAction("Fit Image to Window", self)
        self.fit_action.setShortcut("Ctrl+W")
        self.fit_action.triggered.connect(self.fit_view)
        view_menu.addAction(self.fit_action)

        def file_row(key: str, role: str, pattern: str | None, parent_layout):
            row = FileRow(
                role, lambda: self.select_path(key, pattern), self
            )
            parent_layout.addWidget(row)
            self.rows[key] = row
            row.set_path(self.paths[key])

        # 1. Inputs
        inputs = QtWidgets.QGroupBox("1. Inputs")
        inputs_layout = QtWidgets.QVBoxLayout(inputs)
        file_row("dl", "DL image (.tif)", "TIFF Files (*.tif *.tiff)", inputs_layout)
        file_row("locs", "DNA-PAINT table (.hdf5)", "HDF5 Files (*.hdf5)", inputs_layout)
        file_row(
            "settings",
            "HDF5 view settings (.yaml)",
            "YAML Files (*.yaml *.yml)",
            inputs_layout,
        )
        column.addWidget(inputs)

        # 2. Output
        output = QtWidgets.QGroupBox("2. Output")
        output_layout = QtWidgets.QVBoxLayout(output)
        file_row("out", "Output folder", None, output_layout)
        column.addWidget(output)

        # 3. Picasso Render Settings
        render = QtWidgets.QGroupBox("3. Picasso Render Settings")
        rform = QtWidgets.QFormLayout(render)
        self.zoom = QtWidgets.QDoubleSpinBox()
        self.zoom.setRange(0.5, 8.0)
        self.zoom.setDecimals(3)
        self.zoom.setValue(core.DEFAULT_ZOOM)
        self.zoom.setToolTip(
            "Oversampling of the localization render (Picasso Zoom). Higher "
            "zoom gives more display pixels per camera pixel and takes more "
            "time and memory; dx/dy are in camera pixels, so the visual shift "
            "scales with zoom."
        )
        self.zoom.valueChanged.connect(self.queue_render)
        rform.addRow("Zoom (oversampling)", self.zoom)

        self.blur = QtWidgets.QComboBox()
        for label, value in BLUR_CHOICES:
            self.blur.addItem(label, value)
        self.blur.currentIndexChanged.connect(self.queue_render)
        rform.addRow("Blur", self.blur)

        contrast_row = QtWidgets.QHBoxLayout()
        self.vmin = QtWidgets.QDoubleSpinBox()
        self.vmax = QtWidgets.QDoubleSpinBox()
        for spin, value in ((self.vmin, 0.0), (self.vmax, 1.0)):
            spin.setRange(-1000.0, 10000.0)
            spin.setDecimals(2)
            spin.setValue(value)
            spin.valueChanged.connect(self.queue_render)
        contrast_row.addWidget(self.vmin)
        contrast_row.addWidget(self.vmax)
        rform.addRow("Min / Max density", contrast_row)

        self.paint_lut = QtWidgets.QComboBox()
        self.paint_lut.addItems(PAINT_LUTS)
        self.paint_lut.setToolTip("Colormap applied to the DNA-PAINT localization table.")
        self.paint_lut.currentIndexChanged.connect(self.queue_render)
        rform.addRow("DNA-PAINT LUT", self.paint_lut)
        column.addWidget(render)

        # 4. Diffraction Limited Settings
        diffr = QtWidgets.QGroupBox("4. Diffraction Limited Settings")
        dform = QtWidgets.QFormLayout(diffr)
        self.dl_lut = QtWidgets.QComboBox()
        self.dl_lut.addItems(list(core.DL_LUTS))
        self.dl_lut.setToolTip(
            "Tint of the DL channel in DL.png and Merge.png."
        )
        self.dl_lut.currentIndexChanged.connect(self.update_view)
        dform.addRow("DL LUT", self.dl_lut)

        self.dl_gain = QtWidgets.QSlider(QtCore.Qt.Orientation.Horizontal)
        self.dl_gain.setRange(0, 100)
        self.dl_gain.setValue(int(core.DEFAULT_DL_GAIN * 100))
        self.dl_gain.setToolTip("Brightness of the DL channel in Merge.png only.")
        self.dl_gain.valueChanged.connect(self.update_view)
        dform.addRow("DL gain (Merge)", self.dl_gain)

        range_row = QtWidgets.QHBoxLayout()
        self.dl_min = QtWidgets.QDoubleSpinBox()
        self.dl_max = QtWidgets.QDoubleSpinBox()
        for spin in (self.dl_min, self.dl_max):
            spin.setRange(-1e6, 1e6)
            spin.setDecimals(2)
            spin.valueChanged.connect(self.on_dl_spin_changed)
        range_row.addWidget(self.dl_min)
        range_row.addWidget(self.dl_max)
        rlabel = QtWidgets.QLabel("Min / Max (BnC)")
        rlabel.setToolTip(
            "Same 16-bit intensity values as FIJI/ImageJ's Brightness/Contrast "
            "Min and Max sliders. These exact values are used when exporting "
            "DL.png; exchange them with colleagues."
        )
        dform.addRow(rlabel, range_row)

        bnc_row = QtWidgets.QHBoxLayout()
        btn_original = QtWidgets.QPushButton("Reset to original BnC")
        btn_original.setToolTip("FIJI default on open: the TIFF's own min and max.")
        btn_original.clicked.connect(lambda: self.set_dl_bnc("original"))
        btn_auto = QtWidgets.QPushButton("Auto BnC")
        btn_auto.setToolTip(
            "Auto stretch (0 to the 99.5th percentile): makes the DL structures "
            "clearly visible, as in the earlier version."
        )
        btn_auto.clicked.connect(lambda: self.set_dl_bnc("auto"))
        bnc_row.addWidget(btn_original)
        bnc_row.addWidget(btn_auto)
        dform.addRow(bnc_row)
        column.addWidget(diffr)

        # 5. Align
        align = QtWidgets.QGroupBox("5. Align")
        align_layout = QtWidgets.QVBoxLayout(align)
        self.lbl_vector = QtWidgets.QLabel("Offset: dx = +0.00 | dy = +0.00")
        self.lbl_vector.setStyleSheet(
            "font-size: 16px; font-weight: bold; color: #8A2BE2;"
        )
        align_layout.addWidget(self.lbl_vector)
        btn_auto = QtWidgets.QPushButton("Auto-align (seed offset)")
        btn_auto.setToolTip(
            "Measure the uniform dx/dy shift between the PAINT render and the "
            "DL image by cross-correlation, then refine with the arrows. "
            "dx/dy are in camera pixels; +dx moves PAINT left, +dy moves it up."
        )
        btn_auto.clicked.connect(self.auto_align)
        align_layout.addWidget(btn_auto)

        self.chk_manual = QtWidgets.QCheckBox("Use manual dx, dy")
        align_layout.addWidget(self.chk_manual)
        manual = QtWidgets.QWidget()
        manual_layout = QtWidgets.QHBoxLayout(manual)
        manual_layout.setContentsMargins(0, 0, 0, 0)
        self.spin_dx = QtWidgets.QDoubleSpinBox()
        self.spin_dy = QtWidgets.QDoubleSpinBox()
        for spin in (self.spin_dx, self.spin_dy):
            spin.setRange(-1000.0, 1000.0)
            spin.setDecimals(2)
            spin.setSingleStep(1.0)
            spin.valueChanged.connect(self.apply_manual)
        manual_layout.addWidget(QtWidgets.QLabel("dx"))
        manual_layout.addWidget(self.spin_dx)
        manual_layout.addWidget(QtWidgets.QLabel("dy"))
        manual_layout.addWidget(self.spin_dy)
        manual.setVisible(False)
        self.chk_manual.toggled.connect(manual.setVisible)
        self.chk_manual.toggled.connect(
            lambda checked: self.apply_manual() if checked else None
        )
        align_layout.addWidget(manual)

        step_box = QtWidgets.QGroupBox("Step (camera px)")
        step_layout = QtWidgets.QHBoxLayout(step_box)
        self.steps = {}
        for label, value in (("1.0", 1.0), ("0.1", 0.1), ("0.01", 0.01)):
            radio = QtWidgets.QRadioButton(label)
            radio.setChecked(label == "1.0")
            step_layout.addWidget(radio)
            self.steps[value] = radio
        align_layout.addWidget(step_box)

        arrows = QtWidgets.QGridLayout()
        btn_up = QtWidgets.QPushButton("Up")
        btn_down = QtWidgets.QPushButton("Down")
        btn_left = QtWidgets.QPushButton("Left")
        btn_right = QtWidgets.QPushButton("Right")
        btn_up.clicked.connect(lambda: self.nudge(0.0, self.step()))
        btn_down.clicked.connect(lambda: self.nudge(0.0, -self.step()))
        btn_left.clicked.connect(lambda: self.nudge(self.step(), 0.0))
        btn_right.clicked.connect(lambda: self.nudge(-self.step(), 0.0))
        arrows.addWidget(btn_up, 0, 1)
        arrows.addWidget(btn_left, 1, 0)
        arrows.addWidget(btn_right, 1, 2)
        arrows.addWidget(btn_down, 2, 1)
        align_layout.addLayout(arrows)
        column.addWidget(align)

        # 6. FOV and ROI — visual foundation only; inactive in this version.
        fov_roi = QtWidgets.QGroupBox("6. FOV and ROI (planned)")
        fov_roi.setEnabled(False)
        fov_roi.setToolTip("Foundation only; enabled after whole-image alignment is frozen.")
        f_layout = QtWidgets.QVBoxLayout(fov_roi)
        f_layout.addWidget(QtWidgets.QLabel("FOV (Picasso)"))
        f_layout.addWidget(QtWidgets.QPushButton("Input FOV"))
        f_layout.addWidget(QtWidgets.QLabel("ROI (FIJI)"))
        f_layout.addWidget(QtWidgets.QPushButton("Input ROI"))
        f_layout.addWidget(QtWidgets.QPushButton("Export Adjusted FOV"))
        f_layout.addWidget(QtWidgets.QPushButton("Export Adjusted ROI"))
        column.addWidget(fov_roi)

        btn_export = QtWidgets.QPushButton("Export Aligned Channels")
        btn_export.setStyleSheet(
            "background-color: #2E8B57; color: white; font-weight: bold; padding: 12px;"
        )
        btn_export.clicked.connect(self.export)
        column.addWidget(btn_export)
        column.addStretch(1)

        self.lbl_status = QtWidgets.QLabel("Select a DL .tif and a DNA-PAINT .hdf5.")
        self.lbl_status.setWordWrap(True)
        column.addWidget(self.lbl_status)

        canvas_column = QtWidgets.QVBoxLayout()
        self.scene = QtWidgets.QGraphicsScene()
        self.item = QtWidgets.QGraphicsPixmapItem()
        self.scene.addItem(self.item)
        self.view = ZoomGraphicsView(self.scene)
        self.view.setRenderHint(QtGui.QPainter.RenderHint.Antialiasing, False)
        self.view.setDragMode(QtWidgets.QGraphicsView.DragMode.ScrollHandDrag)
        self.view.setTransformationAnchor(
            QtWidgets.QGraphicsView.ViewportAnchor.AnchorUnderMouse
        )
        self.view.setBackgroundBrush(QtGui.QBrush(QtGui.QColor(20, 20, 20)))
        canvas_column.addWidget(self.view, stretch=1)
        btn_fit = QtWidgets.QPushButton("Fit Image to Window   (Ctrl+W)")
        btn_fit.clicked.connect(self.fit_view)
        canvas_column.addWidget(btn_fit, stretch=0)
        main.addLayout(canvas_column, stretch=1)

        QtWidgets.QApplication.setStyle("Fusion")

    def select_path(self, key: str, pattern: str | None):
        start = self.paths["out"] if key == "out" else ""
        if pattern:
            path, _ = QtWidgets.QFileDialog.getOpenFileName(
                self, f"Select {key}", start, pattern
            )
        else:
            path = QtWidgets.QFileDialog.getExistingDirectory(
                self, "Select output folder", start
            )
        if not path:
            return
        self.paths[key] = path
        self.rows[key].set_path(path)
        if key == "settings":
            self.apply_settings_yaml(path)
        elif key in ("dl", "locs") and self.paths["dl"] and self.paths["locs"]:
            self.load_pair()

    def apply_settings_yaml(self, path: str):
        """Copy the loaded GUI settings into the controls."""
        settings = core.load_settings(path)
        if settings.get("zoom"):
            self.zoom.setValue(float(settings["zoom"]))
        if settings.get("blur_method") is not None:
            index = self.blur.findData(settings["blur_method"])
            if index >= 0:
                self.blur.setCurrentIndex(index)
        if settings.get("contrast"):
            self.vmin.setValue(settings["contrast"][0])
            self.vmax.setValue(settings["contrast"][1])
        if settings.get("colormap"):
            index = self.paint_lut.findText(settings["colormap"])
            if index >= 0:
                self.paint_lut.setCurrentIndex(index)
        if self.paths["dl"] and self.paths["locs"]:
            self.load_pair()

    def step(self) -> float:
        for value, radio in self.steps.items():
            if radio.isChecked():
                return value
        return 1.0

    def load_pair(self, *_args):
        """Read the files once; subsequent setting changes reuse the cached data."""
        if not (self.paths["dl"] and self.paths["locs"]):
            return
        self.lbl_status.setText("Loading files from disk…")
        QtWidgets.QApplication.processEvents()
        try:
            self.dl_bnc_mode = "auto"
            pair = core.load_pair(
                self.paths["dl"],
                self.paths["locs"],
                self.paths["settings"] or None,
                zoom=self.zoom.value(),
                dl_bnc_mode="auto",
            )
            pair = replace(
                pair,
                blur_method=self.blur.currentData(),
                contrast=(self.vmin.value(), self.vmax.value()),
                colormap=self.paint_lut.currentText(),
            )
        except (OSError, ValueError, KeyError) as error:
            self.pair = None
            self.lbl_status.setText(f"Could not load pair: {error}")
            return
        self.pair = pair
        self.dl_min.blockSignals(True)
        self.dl_max.blockSignals(True)
        self.dl_min.setValue(pair.dl_min)
        self.dl_max.setValue(pair.dl_max)
        self.dl_min.blockSignals(False)
        self.dl_max.blockSignals(False)
        self.report_loaded()
        self.update_view()
        self.fit_view()

    def report_loaded(self):
        pair = self.pair
        self.lbl_status.setText(
            f"Loaded {pair.canvas_shape[1]} x {pair.canvas_shape[0]} canvas, "
            f"{len(pair.locs):,} localizations, zoom {pair.oversampling:.3f}, "
            f"blur {pair.blur_method}, density {pair.contrast}."
        )

    def queue_render(self):
        """Debounce render-setting changes so dragging a spinbox stays responsive."""
        if self.pair is None:
            return
        self.render_timer.start()

    def apply_render_settings(self):
        """Rebuild the render from cached locs/DL without reading files again."""
        if self.pair is None:
            return
        try:
            self.pair = replace(
                self.pair,
                disp_px_size=self.pair.pixelsize / self.zoom.value(),
                blur_method=self.blur.currentData(),
                contrast=(self.vmin.value(), self.vmax.value()),
                colormap=self.paint_lut.currentText(),
            )
            self.report_loaded()
            self.update_view()
        except (ValueError, OSError) as error:
            self.lbl_status.setText(f"Render settings: {error}")
            return

    def on_dl_spin_changed(self):
        """A manual Min/Max edit switches the recorded BnC mode to 'custom'."""
        self.dl_bnc_mode = "custom"
        self.apply_dl_settings()

    def apply_dl_settings(self):
        """Update the FIJI-equivalent DL Min/Max display stretch."""
        if self.pair is None:
            return
        try:
            dl_norm = core.normalize_dl(
                self.pair.dl, self.dl_min.value(), self.dl_max.value()
            )
        except ValueError as error:
            self.lbl_status.setText(str(error))
            return
        self.pair = replace(
            self.pair,
            dl_min=self.dl_min.value(),
            dl_max=self.dl_max.value(),
            dl_bnc_mode=self.dl_bnc_mode,
            dl_norm=dl_norm,
        )
        self.update_view()

    def set_dl_bnc(self, mode: str):
        """Apply 'original' (TIFF min/max) or 'auto' (0..99.5 pct) BnC."""
        if self.pair is None:
            return
        vmin, vmax = (
            core.auto_bnc_range(self.pair.dl)
            if mode == "auto"
            else core.dl_display_range(self.pair.dl)
        )
        self.dl_bnc_mode = mode
        self.dl_min.blockSignals(True)
        self.dl_max.blockSignals(True)
        self.dl_min.setValue(vmin)
        self.dl_max.setValue(vmax)
        self.dl_min.blockSignals(False)
        self.dl_max.blockSignals(False)
        self.apply_dl_settings()

    def auto_align(self):
        """Measure and apply the uniform translation, then allow manual nudge."""
        if self.pair is None:
            return
        self.lbl_status.setText("Measuring alignment…")
        QtWidgets.QApplication.processEvents()
        try:
            result = core.auto_align(self.pair)
        except (ValueError, OSError) as error:
            self.lbl_status.setText(f"Auto-align failed: {error}")
            return
        self.dx = result["dx"]
        self.dy = result["dy"]
        self.alignment_score = result["score"]
        self.spin_dx.blockSignals(True)
        self.spin_dy.blockSignals(True)
        self.spin_dx.setValue(self.dx)
        self.spin_dy.setValue(self.dy)
        self.spin_dx.blockSignals(False)
        self.spin_dy.blockSignals(False)
        self.update_view()
        self.lbl_status.setText(
            f"Auto-aligned: dx={self.dx:+.2f}, dy={self.dy:+.2f} camera px "
            f"(r={result['score']:.3f}). Fine-tune with the arrows."
        )

    def nudge(self, dx: float, dy: float):
        if self.pair is None:
            return
        self.dx += dx
        self.dy += dy
        self.spin_dx.blockSignals(True)
        self.spin_dy.blockSignals(True)
        self.spin_dx.setValue(self.dx)
        self.spin_dy.setValue(self.dy)
        self.spin_dx.blockSignals(False)
        self.spin_dy.blockSignals(False)
        self.update_view()

    def apply_manual(self):
        if self.pair is None or not self.chk_manual.isChecked():
            return
        self.dx = self.spin_dx.value()
        self.dy = self.spin_dy.value()
        self.update_view()

    def update_view(self):
        self.lbl_vector.setText(f"Offset: dx = {self.dx:+.2f} | dy = {self.dy:+.2f}")
        if self.pair is None:
            return
        try:
            paint_rgb, _density = core.paint_image(self.pair, self.dx, self.dy)
            dl_norm = core.dl_image(self.pair)
            rgb = core.as_uint8_rgb(
                paint_rgb,
                dl_norm,
                "merge",
                self.dl_gain.value() / 100.0,
                self.dl_lut.currentText(),
            )
        except (ValueError, OSError) as error:
            self.lbl_status.setText(str(error))
            return
        height, width, _ = rgb.shape
        image = QtGui.QImage(
            rgb.data, width, height, width * 3, QtGui.QImage.Format.Format_RGB888
        )
        self.item.setPixmap(QtGui.QPixmap.fromImage(image.copy()))

    def fit_view(self):
        rect = self.scene.itemsBoundingRect()
        if not rect.isEmpty():
            self.view.fitInView(rect, QtCore.Qt.AspectRatioMode.KeepAspectRatio)

    def export(self):
        if self.pair is None:
            QtWidgets.QMessageBox.information(self, "Export", "Load a pair first.")
            return
        try:
            paths = core.export_triplet(
                self.pair,
                self.paths["out"],
                self.dx,
                self.dy,
                self.dl_gain.value() / 100.0,
                self.dl_lut.currentText(),
                self.alignment_score,
            )
        except (OSError, ValueError) as error:
            QtWidgets.QMessageBox.warning(self, "Export", str(error))
            return
        self.rows["out"].set_path(self.paths["out"])
        self.lbl_status.setText(
            f"Exported to {self.paths['out']} (dx={self.dx:+.2f}, dy={self.dy:+.2f})."
        )
        QtWidgets.QMessageBox.information(
            self,
            "Export complete",
            "Written:\n"
            + "\n".join(f"  {os.path.basename(p)}" for p in paths.values()),
        )


def main() -> int:
    app = QtWidgets.QApplication(sys.argv)
    window = WholeImageMergeWindow()
    window.show()
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())
