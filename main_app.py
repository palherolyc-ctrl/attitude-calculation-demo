"""
Main Application - Smart Tennis Dampener Attitude Visualization
PyQt5 + pyqtgraph.opengl based 3D visualization with BLE connectivity.
"""

import sys
import queue
import logging
import numpy as np

from PyQt5.QtWidgets import (
    QApplication, QMainWindow, QWidget, QVBoxLayout, QHBoxLayout,
    QPushButton, QLabel, QListWidget, QListWidgetItem, QGroupBox,
    QProgressBar, QSplitter, QStatusBar, QFrame, QDoubleSpinBox,
    QFormLayout, QMessageBox, QLineEdit
)
from PyQt5.QtCore import QTimer, Qt, pyqtSignal
from PyQt5.QtGui import QFont

import pyqtgraph.opengl as gl
import pyqtgraph as pg

from ble_comm import BLECommLayer
from data_parser import DataBufferLayer, IMUFrame
from madgwick_ahrs import MadgwickAHRS
from calibration import GyroCalibrator, CoordinateMapper
from racket_model import create_racket_mesh

logger = logging.getLogger(__name__)

# Application constants
RENDER_FPS = 60
RENDER_INTERVAL_MS = int(1000 / RENDER_FPS)
DEFAULT_SAMPLE_RATE = 100.0  # Hz
DEFAULT_BETA = 0.3


class MainWindow(QMainWindow):
    # Cross-thread signals (thread-safe Qt mechanism)
    _sig_scan_results = pyqtSignal(list)
    _sig_connected = pyqtSignal()
    _sig_disconnected = pyqtSignal()

    def __init__(self):
        super().__init__()
        self.setWindowTitle("Smart Tennis Dampener - Attitude Visualization")
        self.setMinimumSize(1200, 800)

        # --- Core pipeline objects ---
        self._raw_queue = queue.Queue(maxsize=4096)
        self._ble = BLECommLayer(self._raw_queue)
        self._buffer = DataBufferLayer(self._raw_queue)
        self._calibrator = GyroCalibrator()
        self._mapper = CoordinateMapper()
        self._ahrs = MadgwickAHRS(
            sample_period=1.0 / DEFAULT_SAMPLE_RATE,
            beta=DEFAULT_BETA
        )

        # State
        self._is_connected = False
        self._frame_count = 0
        self._auto_connect_name = None  # For auto-connect by name after scan

        # Connect cross-thread signals to slots (must be done before any BLE ops)
        self._sig_scan_results.connect(self._populate_devices)
        self._sig_connected.connect(self._on_connected)
        self._sig_disconnected.connect(self._on_disconnected)

        # Build UI
        self._build_ui()

        # Start BLE thread
        self._ble.start()

        # Main processing timer (render + data processing)
        self._timer = QTimer()
        self._timer.timeout.connect(self._process_loop)
        self._timer.start(RENDER_INTERVAL_MS)

        # Status update timer (slower, for UI labels)
        self._status_timer = QTimer()
        self._status_timer.timeout.connect(self._update_status)
        self._status_timer.start(250)

        self.statusBar().showMessage("Ready. Click 'Scan' to find BLE devices.")

    def _build_ui(self):
        central = QWidget()
        self.setCentralWidget(central)
        main_layout = QHBoxLayout(central)

        # --- Left panel: controls ---
        left_panel = QWidget()
        left_layout = QVBoxLayout(left_panel)
        left_panel.setFixedWidth(360)

        # BLE Connection Group
        ble_group = QGroupBox("BLE Connection")
        ble_layout = QVBoxLayout(ble_group)

        btn_row = QHBoxLayout()
        self._btn_scan = QPushButton("Scan Devices")
        self._btn_scan.clicked.connect(self._on_scan)
        btn_row.addWidget(self._btn_scan)

        self._btn_connect = QPushButton("Connect")
        self._btn_connect.clicked.connect(self._on_connect)
        self._btn_connect.setEnabled(False)
        btn_row.addWidget(self._btn_connect)

        self._btn_disconnect = QPushButton("Disconnect")
        self._btn_disconnect.clicked.connect(self._on_disconnect)
        self._btn_disconnect.setEnabled(False)
        btn_row.addWidget(self._btn_disconnect)
        ble_layout.addLayout(btn_row)

        self._device_list = QListWidget()
        self._device_list.itemSelectionChanged.connect(self._on_device_selected)
        ble_layout.addWidget(self._device_list)

        # Manual address input
        manual_row = QHBoxLayout()
        self._txt_address = QLineEdit()
        self._txt_address.setPlaceholderText("Manual: device address or name (e.g. ai-thinker)")
        manual_row.addWidget(self._txt_address)
        self._btn_direct_connect = QPushButton("Direct Connect")
        self._btn_direct_connect.clicked.connect(self._on_direct_connect)
        manual_row.addWidget(self._btn_direct_connect)
        ble_layout.addLayout(manual_row)

        self._lbl_ble_status = QLabel("Status: Disconnected")
        ble_layout.addWidget(self._lbl_ble_status)

        left_layout.addWidget(ble_group)

        # Calibration Group
        cal_group = QGroupBox("Gyro Calibration")
        cal_layout = QVBoxLayout(cal_group)

        self._cal_progress = QProgressBar()
        self._cal_progress.setRange(0, 100)
        self._cal_progress.setValue(0)
        cal_layout.addWidget(self._cal_progress)

        self._lbl_cal_status = QLabel("Waiting for connection...")
        cal_layout.addWidget(self._lbl_cal_status)

        self._lbl_bias = QLabel("Bias: -")
        cal_layout.addWidget(self._lbl_bias)

        self._btn_recalibrate = QPushButton("Re-calibrate")
        self._btn_recalibrate.clicked.connect(self._on_recalibrate)
        self._btn_recalibrate.setEnabled(False)
        cal_layout.addWidget(self._btn_recalibrate)

        left_layout.addWidget(cal_group)

        # Algorithm Parameters Group
        param_group = QGroupBox("Algorithm Parameters")
        param_layout = QFormLayout(param_group)

        self._spin_sample_rate = QDoubleSpinBox()
        self._spin_sample_rate.setRange(10, 1000)
        self._spin_sample_rate.setValue(DEFAULT_SAMPLE_RATE)
        self._spin_sample_rate.setSuffix(" Hz")
        self._spin_sample_rate.valueChanged.connect(self._on_params_changed)
        param_layout.addRow("Sample Rate:", self._spin_sample_rate)

        self._spin_beta = QDoubleSpinBox()
        self._spin_beta.setRange(0.001, 2.0)
        self._spin_beta.setValue(DEFAULT_BETA)
        self._spin_beta.setDecimals(3)
        self._spin_beta.setSingleStep(0.05)
        self._spin_beta.valueChanged.connect(self._on_params_changed)
        param_layout.addRow("Madgwick β:", self._spin_beta)

        left_layout.addWidget(param_group)

        # Attitude Display Group
        att_group = QGroupBox("Attitude (Euler Angles)")
        att_layout = QFormLayout(att_group)

        font_mono = QFont("Consolas", 12)
        self._lbl_roll = QLabel("0.0°")
        self._lbl_roll.setFont(font_mono)
        att_layout.addRow("Roll:", self._lbl_roll)

        self._lbl_pitch = QLabel("0.0°")
        self._lbl_pitch.setFont(font_mono)
        att_layout.addRow("Pitch:", self._lbl_pitch)

        self._lbl_yaw = QLabel("0.0°")
        self._lbl_yaw.setFont(font_mono)
        att_layout.addRow("Yaw:", self._lbl_yaw)

        left_layout.addWidget(att_group)

        # Sensor Data Group
        sensor_group = QGroupBox("Sensor Data (Raw)")
        sensor_layout = QFormLayout(sensor_group)

        self._lbl_gyro = QLabel("-")
        self._lbl_gyro.setFont(QFont("Consolas", 9))
        sensor_layout.addRow("Gyro (dps):", self._lbl_gyro)

        self._lbl_accel = QLabel("-")
        self._lbl_accel.setFont(QFont("Consolas", 9))
        sensor_layout.addRow("Accel (g):", self._lbl_accel)

        left_layout.addWidget(sensor_group)

        # Stats
        stats_group = QGroupBox("Statistics")
        stats_layout = QFormLayout(stats_group)

        self._lbl_fps = QLabel("0")
        stats_layout.addRow("Frames:", self._lbl_fps)

        self._lbl_parser_stats = QLabel("-")
        stats_layout.addRow("Parser:", self._lbl_parser_stats)

        left_layout.addWidget(stats_group)

        # Reset button
        self._btn_reset = QPushButton("Reset Attitude")
        self._btn_reset.clicked.connect(self._on_reset_attitude)
        left_layout.addWidget(self._btn_reset)

        left_layout.addStretch()

        # --- Right panel: 3D view ---
        self._gl_widget = gl.GLViewWidget()
        self._gl_widget.setBackgroundColor(pg.mkColor(30, 30, 40))
        self._gl_widget.setCameraPosition(distance=15, elevation=25, azimuth=45)

        # Add grid
        grid = gl.GLGridItem()
        grid.setSize(20, 20, 1)
        grid.setSpacing(1, 1, 1)
        grid.setColor((100, 100, 100, 80))
        self._gl_widget.addItem(grid)

        # Add axes
        axes = gl.GLAxisItem()
        axes.setSize(3, 3, 3)
        self._gl_widget.addItem(axes)

        # Add tennis racket model
        self._racket_items = create_racket_mesh()
        # Wrap all racket items in a parent transform
        self._racket_transform = np.eye(4, dtype=np.float32)
        for item in self._racket_items:
            self._gl_widget.addItem(item)

        # Layout
        splitter = QSplitter(Qt.Horizontal)
        splitter.addWidget(left_panel)
        splitter.addWidget(self._gl_widget)
        splitter.setStretchFactor(0, 0)
        splitter.setStretchFactor(1, 1)
        main_layout.addWidget(splitter)

    # --- BLE Actions ---

    def _on_scan(self):
        self._btn_scan.setEnabled(False)
        self._btn_scan.setText("Scanning...")
        self._device_list.clear()
        self.statusBar().showMessage("Scanning for BLE devices...")
        self._ble.scan_devices(self._on_scan_callback, timeout=5.0)

    def _on_scan_callback(self, devices: list):
        """Called from BLE thread - emit Qt signal for thread-safe UI update."""
        self._sig_scan_results.emit(devices)

    def _populate_devices(self, devices: list):
        self._device_list.clear()
        for d in devices:
            name = d["name"]
            addr = d["address"]
            rssi = d.get("rssi", "?")
            item = QListWidgetItem(f"{name}  [{addr}]  RSSI: {rssi}")
            item.setData(Qt.UserRole, addr)
            self._device_list.addItem(item)
        self._btn_scan.setEnabled(True)
        self._btn_scan.setText("Scan Devices")
        self.statusBar().showMessage(f"Found {len(devices)} devices.")

        # Auto-connect by name if requested
        if self._auto_connect_name:
            target = self._auto_connect_name
            self._auto_connect_name = None
            for d in devices:
                if target in (d["name"] or "").lower():
                    self.statusBar().showMessage(f"Auto-connecting to {d['name']}...")
                    self._start_connect(d["address"])
                    return
            self.statusBar().showMessage(f"Device '{target}' not found in scan results.")

    def _on_device_selected(self):
        self._btn_connect.setEnabled(self._device_list.currentItem() is not None)

    def _on_connect(self):
        item = self._device_list.currentItem()
        if not item:
            return
        address = item.data(Qt.UserRole)
        self._start_connect(address)

    def _on_direct_connect(self):
        """Connect by manually entered address or device name."""
        text = self._txt_address.text().strip()
        if not text:
            self.statusBar().showMessage("Please enter a device address or name.")
            return
        # If text does not look like a MAC address, treat as device name
        is_mac = len(text) == 17 and text.count(':') == 5
        if not is_mac:
            # Try to find by name in already-scanned list
            for i in range(self._device_list.count()):
                item = self._device_list.item(i)
                if text.lower() in item.text().lower():
                    address = item.data(Qt.UserRole)
                    self._start_connect(address)
                    return
            # If not found in list, scan first then auto-connect
            self._auto_connect_name = text.lower()
            self._on_scan()
            self.statusBar().showMessage(f"Scanning to find '{text}'...")
            return
        self._start_connect(text)

    def _start_connect(self, address: str):
        self._btn_connect.setEnabled(False)
        self._btn_direct_connect.setEnabled(False)
        self._lbl_ble_status.setText(f"Connecting to {address}...")
        self.statusBar().showMessage(f"Connecting to {address}...")
        self._ble.connect_device(
            address,
            on_connected=lambda: self._sig_connected.emit(),
            on_disconnected=lambda: self._sig_disconnected.emit()
        )

    def _on_connected(self):
        self._is_connected = True
        self._btn_connect.setEnabled(False)
        self._btn_direct_connect.setEnabled(False)
        self._btn_disconnect.setEnabled(True)
        self._btn_recalibrate.setEnabled(True)
        self._lbl_ble_status.setText("Status: Connected ✓")
        self._lbl_cal_status.setText("Calibrating... Keep device still!")
        self.statusBar().showMessage("Connected! Calibrating gyroscope - keep device still...")

        # Reset state for new connection
        self._calibrator.reset()
        self._ahrs.reset()
        self._frame_count = 0

    def _on_disconnected(self):
        self._is_connected = False
        self._btn_connect.setEnabled(True)
        self._btn_direct_connect.setEnabled(True)
        self._btn_disconnect.setEnabled(False)
        self._btn_recalibrate.setEnabled(False)
        self._lbl_ble_status.setText("Status: Disconnected")
        self._cal_progress.setValue(0)
        self._lbl_cal_status.setText("Waiting for connection...")
        self.statusBar().showMessage("Disconnected.")

    def _on_disconnect(self):
        self._ble.disconnect_device()

    # --- Calibration ---

    def _on_recalibrate(self):
        self._calibrator.reset()
        self._ahrs.reset()
        self._cal_progress.setValue(0)
        self._lbl_cal_status.setText("Re-calibrating... Keep device still!")
        self.statusBar().showMessage("Re-calibrating gyroscope - keep device still...")

    # --- Parameters ---

    def _on_params_changed(self):
        sample_rate = self._spin_sample_rate.value()
        beta = self._spin_beta.value()
        self._ahrs.sample_period = 1.0 / sample_rate
        self._ahrs.beta = beta

    # --- Reset ---

    def _on_reset_attitude(self):
        self._ahrs.reset()

    # --- Main Processing Loop ---

    def _process_loop(self):
        """
        Called by QTimer at render FPS.
        Pulls data from buffer, runs calibration/algorithm, updates 3D view.
        """
        frames = self._buffer.get_frames()
        if not frames:
            return

        last_frame = None
        for frame in frames:
            self._frame_count += 1

            # Calibration phase
            if not self._calibrator.is_calibrated:
                self._calibrator.feed(frame)
                self._cal_progress.setValue(int(self._calibrator.progress * 100))
                if self._calibrator.is_calibrated:
                    bias = self._calibrator.bias_dps
                    self._lbl_cal_status.setText("Calibration complete ✓")
                    self._lbl_bias.setText(
                        f"X:{bias[0]:+.3f}  Y:{bias[1]:+.3f}  Z:{bias[2]:+.3f} dps"
                    )
                    self.statusBar().showMessage("Calibration done. Real-time tracking active.")
                continue

            # Get mapped & bias-compensated data
            gyro_rads, accel_g = self._mapper.map_frame(
                frame, bias_dps=self._calibrator.bias_dps
            )

            # Madgwick AHRS update
            self._ahrs.update(gyro_rads, accel_g)
            last_frame = frame

        # Update 3D visualization with latest quaternion
        q = self._ahrs.get_quaternion()
        rot_matrix = MadgwickAHRS.quaternion_to_rotation_matrix(q)
        self._update_racket_transform(rot_matrix)

        # Update sensor display with last frame
        if last_frame is not None:
            self._lbl_gyro.setText(
                f"X:{last_frame.gyro_x_dps:+8.2f}  "
                f"Y:{last_frame.gyro_y_dps:+8.2f}  "
                f"Z:{last_frame.gyro_z_dps:+8.2f}"
            )
            self._lbl_accel.setText(
                f"X:{last_frame.accel_x_g:+7.4f}  "
                f"Y:{last_frame.accel_y_g:+7.4f}  "
                f"Z:{last_frame.accel_z_g:+7.4f}"
            )

        # Update euler display
        roll, pitch, yaw = self._ahrs.get_euler_degrees()
        self._lbl_roll.setText(f"{roll:+.1f}°")
        self._lbl_pitch.setText(f"{pitch:+.1f}°")
        self._lbl_yaw.setText(f"{yaw:+.1f}°")

    def _update_racket_transform(self, rot_matrix: np.ndarray):
        """Apply rotation matrix to all racket mesh items."""
        # pyqtgraph GLMeshItem.setTransform expects a 4x4 numpy array (row-major)
        # Our rot_matrix from quaternion_to_rotation_matrix is already row-major 4x4
        for item in self._racket_items:
            item.resetTransform()
            item.setTransform(rot_matrix)

    def _update_status(self):
        """Periodic status label updates."""
        stats = self._buffer.parser_stats
        self._lbl_fps.setText(str(self._frame_count))
        self._lbl_parser_stats.setText(
            f"OK: {stats['parsed']}  Drop: {stats['dropped']}  Buf: {stats['buffer_len']}"
        )

    # --- Cleanup ---

    def closeEvent(self, event):
        """Clean up on window close."""
        self._timer.stop()
        self._status_timer.stop()
        self._ble.stop()
        event.accept()


def main():
    # Configure logging
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(name)s] %(levelname)s: %(message)s",
        datefmt="%H:%M:%S"
    )

    app = QApplication(sys.argv)
    app.setStyle("Fusion")

    # Dark theme
    palette = app.palette()
    from PyQt5.QtGui import QColor, QPalette
    palette.setColor(QPalette.Window, QColor(53, 53, 53))
    palette.setColor(QPalette.WindowText, QColor(255, 255, 255))
    palette.setColor(QPalette.Base, QColor(35, 35, 35))
    palette.setColor(QPalette.AlternateBase, QColor(53, 53, 53))
    palette.setColor(QPalette.ToolTipBase, QColor(25, 25, 25))
    palette.setColor(QPalette.ToolTipText, QColor(255, 255, 255))
    palette.setColor(QPalette.Text, QColor(255, 255, 255))
    palette.setColor(QPalette.Button, QColor(53, 53, 53))
    palette.setColor(QPalette.ButtonText, QColor(255, 255, 255))
    palette.setColor(QPalette.BrightText, QColor(255, 0, 0))
    palette.setColor(QPalette.Link, QColor(42, 130, 218))
    palette.setColor(QPalette.Highlight, QColor(42, 130, 218))
    palette.setColor(QPalette.HighlightedText, QColor(35, 35, 35))
    app.setPalette(palette)

    window = MainWindow()
    window.show()

    sys.exit(app.exec_())


if __name__ == "__main__":
    main()
