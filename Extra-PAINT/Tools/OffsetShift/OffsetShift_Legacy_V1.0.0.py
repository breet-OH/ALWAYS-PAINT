"""OffsetShift (Legacy) V1.0.0 - historical Windows-only orchestrator.

This is the original script from which OffsetShift V2.0.0 (this folder) grew.
It drove Picasso:Render and FIJI through simulated keystrokes (pyautogui)
and a hardcoded Windows shortcut, using the same viewport-shift (dx, dy)
alignment idea and 1.0 / 0.1 / 0.01 px nudges.

Superseded by the cross-platform uv package in this folder: run
``uv run offsetshift`` or ``uv run offsetshift-core`` there. Kept here for
provenance only; no longer maintained.
"""
import sys
import os
import time
import subprocess
import pyautogui
import pyperclip
import shutil
import glob
import numpy as np
import tifffile
from PIL import Image
from PyQt5 import QtWidgets, QtCore, QtGui
import pyqtgraph as pg

# Picasso & ROI imports
try:
    from picasso import io as picasso_io
    from picasso import render as picasso_render
except ImportError:
    print("❌ ERROR: Picasso no está instalado.")
    sys.exit(1)

try:
    import roifile
except ImportError:
    print("❌ ERROR: roifile no instalado. Ejecuta: pip install roifile")
    sys.exit(1)

# ==============================================================================
# MÓDULO 2: PURIST ALIGNER (CON SAFE-CROP)
# ==============================================================================
class PuristAlignerDialog(QtWidgets.QDialog):
    def __init__(self, tif_path, hdf5_path, roi_x, roi_y, roi_w, roi_h):
        super().__init__()
        self.setWindowTitle("CLEAN-PAINT: Purist Alignment Engine")
        self.resize(1200, 800)
        self.setModal(True)
        self.tif_path, self.hdf5_path = tif_path, hdf5_path
        self.roi_x, self.roi_y, self.roi_w, self.roi_h = roi_x, roi_y, roi_w, roi_h
        self.target_resolution = 768
        self.data_dx, self.data_dy = 0.0, 0.0 
        self.init_ui()
        self.load_data()
        self.render_and_update()

    def init_ui(self):
        layout = QtWidgets.QHBoxLayout(self)
        self.glw = pg.GraphicsLayoutWidget()
        self.view = self.glw.addViewBox()
        self.view.setAspectLocked(True)
        self.view.invertY(True)
        self.img_item = pg.ImageItem(axisOrder='row-major')
        self.view.addItem(self.img_item)
        layout.addWidget(self.glw, stretch=3)
        control_panel = QtWidgets.QVBoxLayout()
        layout.addLayout(control_panel, stretch=1)
        self.lbl_vector = QtWidgets.QLabel("Offset: ΔX = +0.00 | ΔY = +0.00")
        self.lbl_vector.setStyleSheet("font-size: 18px; font-weight: bold; color: #8A2BE2;")
        control_panel.addWidget(self.lbl_vector)
        group_box = QtWidgets.QGroupBox("Paso")
        vbox = QtWidgets.QVBoxLayout()
        self.rb_coarse = QtWidgets.QRadioButton("1.0 px"); self.rb_coarse.setChecked(True)
        self.rb_fine = QtWidgets.QRadioButton("0.1 px"); self.rb_ultra = QtWidgets.QRadioButton("0.01 px")
        vbox.addWidget(self.rb_coarse); vbox.addWidget(self.rb_fine); vbox.addWidget(self.rb_ultra); group_box.setLayout(vbox)
        control_panel.addWidget(group_box)
        grid_dir = QtWidgets.QGridLayout()
        btn_up = QtWidgets.QPushButton("↑ Up"); btn_down = QtWidgets.QPushButton("↓ Down")
        btn_left = QtWidgets.QPushButton("← Left"); btn_right = QtWidgets.QPushButton("→ Right")
        btn_up.clicked.connect(lambda: self.move_paint(0, self.get_step()))    
        btn_down.clicked.connect(lambda: self.move_paint(0, -self.get_step())) 
        btn_left.clicked.connect(lambda: self.move_paint(self.get_step(), 0))   
        btn_right.clicked.connect(lambda: self.move_paint(-self.get_step(), 0)) 
        grid_dir.addWidget(btn_up, 0, 1); grid_dir.addWidget(btn_left, 1, 0)
        grid_dir.addWidget(btn_right, 1, 2); grid_dir.addWidget(btn_down, 2, 1)
        control_panel.addLayout(grid_dir)
        self.slider_max = QtWidgets.QSlider(QtCore.Qt.Horizontal); self.slider_max.setRange(1, 100); self.slider_max.setValue(50)
        self.slider_max.valueChanged.connect(self.update_composite)
        control_panel.addWidget(QtWidgets.QLabel("\nContraste PAINT:")); control_panel.addWidget(self.slider_max)
        btn_harvest = QtWidgets.QPushButton("GUARDAR Y CONTINUAR")
        btn_harvest.setStyleSheet("background-color: #2E8B57; color: white; font-weight: bold; padding: 15px;")
        btn_harvest.clicked.connect(self.accept); control_panel.addWidget(btn_harvest)

    def get_step(self):
        if self.rb_coarse.isChecked(): return 1.0
        return 0.1 if self.rb_fine.isChecked() else 0.01

    def load_data(self):
        tif_full = tifffile.imread(self.tif_path)
        y_s, y_e = int(np.floor(self.roi_y)), int(np.ceil(self.roi_y + self.roi_h))
        x_s, x_e = int(np.floor(self.roi_x)), int(np.ceil(self.roi_x + self.roi_w))
        tif_crop = tif_full[y_s:y_e, x_s:x_e]
        osr = self.target_resolution / max(self.roi_w, self.roi_h)
        pil_scaled = Image.fromarray(tif_crop).resize((int(self.roi_w * osr), int(self.roi_h * osr)), resample=Image.NEAREST)
        self.tif_scaled = np.array(pil_scaled).astype(float)
        t_m, t_M = self.tif_scaled.min(), self.tif_scaled.max()
        if t_M > t_m: self.tif_scaled = (self.tif_scaled - t_m) / (t_M - t_m)
        self.locs, self.info = picasso_io.load_locs(self.hdf5_path)

    def move_paint(self, dx, dy):
        self.data_dx += dx; self.data_dy += dy
        self.lbl_vector.setText(f"Offset: ΔX = {self.data_dx:+.2f} | ΔY = {self.data_dy:+.2f}")
        self.render_and_update()

    def render_and_update(self):
        vp_xmin, vp_ymin = self.roi_x + self.data_dx, self.roi_y + self.data_dy
        viewport = [(vp_ymin, vp_xmin), (vp_ymin + self.roi_h, vp_xmin + self.roi_w)]
        oversampling = self.target_resolution / max(self.roi_w, self.roi_h)
        _, self.paint_img = picasso_render.render(self.locs, self.info, oversampling, viewport=viewport)
        target_shape = self.tif_scaled.shape
        self.paint_img = self.paint_img[:target_shape[0], :target_shape[1]]
        self.paint_max_absolute = self.paint_img.max() if self.paint_img.max() > 0 else 1.0
        self.update_composite()

    def update_composite(self):
        paint_norm = np.clip(self.paint_img / (self.paint_max_absolute * (self.slider_max.value() / 100.0)), 0, 1)
        self.img_item.setImage(np.stack([(paint_norm*255).astype(np.uint8), (self.tif_scaled*255).astype(np.uint8), (paint_norm*255).astype(np.uint8)], axis=-1))

# ==============================================================================
# MASTER ORCHESTRATOR
# ==============================================================================
class MasterOrchestrator(QtWidgets.QDialog):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("CLEAN-PAINT: Master Orchestrator V1.0")
        self.setMinimumWidth(550); self.layout = QtWidgets.QVBoxLayout(self)
        self.paths = {"tif": "", "roi": "", "h473": "", "h640": "", "ijm": "", "fiji": ""}
        self.init_ui()

    def init_ui(self):
        group_files = QtWidgets.QGroupBox("Módulo 1: Setup")
        grid = QtWidgets.QGridLayout(group_files); self.btns = {}
        file_configs = [("tif", "1. DL Image (.tif)", "TIFF Files (*.tif *.tiff)"), ("roi", "2. FIJI ROI (.roi)", "ROI Files (*.roi)"), ("h473", "3. HDF5 L473", "HDF5 Files (*.hdf5)"), ("h640", "4. HDF5 L640", "HDF5 Files (*.hdf5)"), ("ijm", "5. Macro (.ijm)", "Macro Files (*.ijm)"), ("fiji", "6. FIJI (.exe)", "Executables (*.exe)")]
        for i, (key, label, f_str) in enumerate(file_configs):
            btn = QtWidgets.QPushButton(label)
            btn.clicked.connect(lambda checked, k=key, f=f_str: self.select_file(k, f))
            grid.addWidget(btn, i // 2, i % 2); self.btns[key] = btn
        self.layout.addWidget(group_files)
        group_align = QtWidgets.QGroupBox("Módulo 2: Alineamiento")
        align_layout = QtWidgets.QVBoxLayout(group_align)
        self.chk_known = QtWidgets.QCheckBox("Usar ΔX, ΔY manual"); align_layout.addWidget(self.chk_known)
        self.manual_inputs = QtWidgets.QWidget(); m_grid = QtWidgets.QHBoxLayout(self.manual_inputs)
        self.in_dx = QtWidgets.QDoubleSpinBox(); self.in_dy = QtWidgets.QDoubleSpinBox()
        for spin in [self.in_dx, self.in_dy]: spin.setRange(-100, 100); spin.setDecimals(2); m_grid.addWidget(spin)
        self.manual_inputs.setVisible(False); self.chk_known.toggled.connect(self.manual_inputs.setVisible); align_layout.addWidget(self.manual_inputs)
        self.rb_473 = QtWidgets.QRadioButton("Alinear con L473"); self.rb_473.setChecked(True); self.rb_640 = QtWidgets.QRadioButton("Alinear con L640")
        align_layout.addWidget(self.rb_473); align_layout.addWidget(self.rb_640); self.layout.addWidget(group_align)
        btn_run = QtWidgets.QPushButton("EJECUTAR PIPELINE COMPLETA")
        btn_run.setStyleSheet("background-color: #8A2BE2; color: white; font-weight: bold; padding: 15px;"); btn_run.clicked.connect(self.run_pipeline); self.layout.addWidget(btn_run)

    def select_file(self, key, filter_str):
        path, _ = QtWidgets.QFileDialog.getOpenFileName(self, f"Seleccionar {key}", "", filter_str)
        if path: self.paths[key] = path; self.btns[key].setText(f"✓ {os.path.basename(path)}")

    def paste_text(self, text):
        pyperclip.copy(text); time.sleep(0.1); pyautogui.hotkey('ctrl', 'v'); time.sleep(0.1)

    def run_unified_picasso_robot(self, new_x, new_y, w, h, export_dir, fov_filename, roi_name):
        print("🤖 Iniciando Sesión Unificada de Picasso...")
        picasso_lnk = r"C:\ProgramData\Microsoft\Windows\Start Menu\Programs\Picasso\Render.lnk"
        subprocess.Popen(f'"{picasso_lnk}"', shell=True); time.sleep(15)
        for path in [self.paths["h473"], self.paths["h640"]]:
            pyautogui.hotkey('ctrl', 'o'); time.sleep(1); self.paste_text(os.path.normpath(path)); pyautogui.press('enter'); time.sleep(8)
        pyautogui.hotkey('ctrl', 'd'); time.sleep(1); pyautogui.press('tab', presses=5, interval=0.2); pyautogui.write('1.0'); pyautogui.press('tab'); time.sleep(1); pyautogui.write('5.0'); pyautogui.press('tab'); time.sleep(1); pyautogui.press('esc'); time.sleep(1)
        pyautogui.hotkey('ctrl', 'i'); time.sleep(0.5); pyautogui.press('enter'); time.sleep(0.5)
        for val in [new_x, new_y, w, h]:
            pyautogui.hotkey('ctrl', 'a'); pyautogui.press('backspace'); pyautogui.write(str(val)); pyautogui.press('tab'); time.sleep(0.1)
        pyautogui.press('enter'); time.sleep(2); pyautogui.press('tab'); pyautogui.press('enter'); time.sleep(2)
        self.paste_text(os.path.normpath(os.path.join(export_dir, fov_filename))); pyautogui.press('enter'); time.sleep(4); pyautogui.press('esc'); time.sleep(0.5)
        pyautogui.hotkey('ctrl', 'f'); time.sleep(1); pyautogui.press('tab', presses=5, interval=0.2); pyautogui.write('green'); pyautogui.press('tab', presses=5, interval=0.2); pyautogui.write('magenta'); pyautogui.press('tab', presses=5, interval=0.2); pyautogui.press('esc', presses=2, interval=0.2); time.sleep(1)
        pyautogui.hotkey('alt', 'space'); time.sleep(0.5); pyautogui.press('down', presses=2, interval=0.2); pyautogui.press('enter'); time.sleep(0.5); pyautogui.press('left', presses=55, interval=0.2); pyautogui.press('enter'); time.sleep(0.5); pyautogui.hotkey('alt', 'space'); time.sleep(3); pyautogui.press('esc', presses=10, interval=0.2); time.sleep(1)
        pyautogui.press('alt'); time.sleep(0.5); pyautogui.press('space'); time.sleep(0.5); pyautogui.press('alt'); time.sleep(0.5); pyautogui.press('space'); time.sleep(0.5); pyautogui.press('down', presses=10, interval=0.5); pyautogui.press('enter'); time.sleep(1); pyautogui.press('del'); time.sleep(0.5)
        pyautogui.write(f"_{roi_name}"); pyautogui.press("enter"); time.sleep(60); print('Exportando'); pyautogui.hotkey('alt', 'f4'); time.sleep(2)

    def run_pipeline(self):
        if not all(self.paths.values()):
            QtWidgets.QMessageBox.warning(self, "Error", "Faltan archivos por seleccionar.")
            return
        self.hide()

        # 1. Parsing ROI
        roi = roifile.ImagejRoi.fromfile(self.paths["roi"])
        roi_name = os.path.splitext(os.path.basename(self.paths["roi"]))[0]
        x, y, w, h = roi.left, roi.top, roi.right - roi.left, roi.bottom - roi.top

        # 2. Alineamiento
        if self.chk_known.isChecked():
            dx, dy = self.in_dx.value(), self.in_dy.value()
        else:
            target = self.paths["h473"] if self.rb_473.isChecked() else self.paths["h640"]
            aligner = PuristAlignerDialog(self.paths["tif"], target, x, y, w, h)
            aligner.exec_()
            dx, dy = aligner.data_dx, aligner.data_dy

        # 3. Preparación de Carpeta (Limpieza Nuclear)
        export_dir = os.path.join(os.path.dirname(self.paths["tif"]), f"{roi_name}_Data")
        if os.path.exists(export_dir): 
            shutil.rmtree(export_dir)
        os.makedirs(export_dir)

        # 4. Robot Picasso
        fov_file = f"{roi_name}_calibrated_FOV.txt"
        self.run_unified_picasso_robot(x + dx, y + dy, w, h, export_dir, fov_file, roi_name)

        # 5. Cosecha y Renombrado
        print("\n--- 5. HARVESTING & RENAMING ---")
        shutil.copy2(self.paths["tif"], os.path.join(export_dir, "DL.tif"))
        
        # 🟢 CAMBIO 1: Copiamos el archivo .roi para que FIJI lo pueda leer sin dar error "Index 0"
        shutil.copy2(self.paths["roi"], os.path.join(export_dir, f"{roi_name}.roi"))
        
        def harvest_color(hdf5_path, laser):
            h_dir = os.path.dirname(hdf5_path)
            pattern = os.path.join(h_dir, f"*{laser}*_{roi_name}*")
            for f in glob.glob(pattern):
                if "scalebar" in f.lower(): continue
                ext = os.path.splitext(f)[1]
                dest = os.path.join(export_dir, f"PAINT_{laser}_{roi_name}{ext}")
                
                if os.path.exists(dest): os.remove(dest)
                shutil.move(f, dest)
                print(f"Secured: {os.path.basename(dest)}")

        harvest_color(self.paths["h473"], "L473")
        harvest_color(self.paths["h640"], "L640")
                
        # Generación garantizada del Log de Trazabilidad
        log_path = os.path.join(export_dir, "alignment_log.txt")
        with open(log_path, "w", encoding="utf-8") as log:
            log.write("=== CLEAN-PAINT ALIGNMENT LOG ===\n")
            log.write(f"ROI Name: {roi_name}\n")
            log.write(f"Original Vector: x={x}, y={y}, w={w}, h={h}\n")
            log.write(f"Offset Applied: dx={dx}, dy={dy}\n")
            log.write(f"Calibrated FOV: x={x+dx}, y={y+dy}, w={w}, h={h}\n\n")
            log.write("--- Trazabilidad de Archivos Originales ---\n")
            log.write(f"Source L473: {os.path.basename(self.paths['h473'])}\n")
            log.write(f"Source L640: {os.path.basename(self.paths['h640'])}\n")
            log.write(f"Source DL:   {os.path.basename(self.paths['tif'])}\n")
        print("Log de trazabilidad generado.")

        # --- MODULE 6: FIJI SHOW ---
        print("\n--- 6. LANZANDO FIJI ---")
        fiji_exe = self.paths["fiji"]
        fiji_dir = os.path.dirname(fiji_exe)

        # 🟢 CAMBIO 2: Empaquetamos la ruta y el nombre con el asterisco (*) como en el Dummy
        argumento_combinado = f"{export_dir}*{roi_name}"

        # 🟢 CAMBIO 3: Usamos start "" para que Windows no lance la advertencia
        cmd = f'start "" "{fiji_exe}" -macro "{self.paths["ijm"]}" "{argumento_combinado}"'
        
        print(f"Ejecutando en: {fiji_dir}")
        subprocess.Popen(cmd, shell=True, cwd=fiji_dir)

        QtWidgets.QMessageBox.information(None, "Éxito", "Pipeline Completada. Ejecutando FIJI...")
        self.accept()

if __name__ == '__main__':
    app = QtWidgets.QApplication(sys.argv)
    MasterOrchestrator().show()
    sys.exit(app.exec_())