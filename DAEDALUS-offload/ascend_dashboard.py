#!/usr/bin/env python3
"""
ascend_dashboard.py
════════════════════
Standalone Linux desktop dashboard for ASCEND autopilot.

Run on your PC:
    python3 ascend_dashboard.py

Enter the Pi IP in the top bar and hit Connect. Streams update smoothly
via QImage — no browser page refresh, no flicker.

Dependencies:
    pip install PyQt5 opencv-python requests
"""

import sys
import json
import time
import threading
import urllib.request

import cv2
import numpy as np
from PyQt5.QtWidgets import (
    QApplication, QMainWindow, QWidget, QLabel, QLineEdit, QPushButton,
    QGridLayout, QVBoxLayout, QHBoxLayout, QFrame, QSizePolicy
)
from PyQt5.QtGui import QImage, QPixmap, QFont, QPalette, QColor
from PyQt5.QtCore import Qt, QThread, pyqtSignal, QTimer


# ── Dark palette ──────────────────────────────────────────────────────────────
DARK_BG     = "#0a0a0a"
PANEL_BG    = "#111111"
CARD_BG     = "#1a1a1a"
BORDER_COL  = "#2a2a2a"
TEXT_COL    = "#e0e0e0"
ACCENT      = "#7ef0ff"
GREEN       = "#4caf50"
RED         = "#f44336"
YELLOW      = "#ffeb3b"
ORANGE      = "#ff9800"


class MJPEGStreamThread(QThread):
    """Reads an MJPEG stream and emits decoded frames as QImage."""
    frame_ready = pyqtSignal(QImage)
    status_changed = pyqtSignal(bool)   # connected / disconnected

    def __init__(self, url, parent=None):
        super().__init__(parent)
        self.url = url
        self._running = True

    def run(self):
        while self._running:
            try:
                stream = urllib.request.urlopen(self.url, timeout=5)
                self.status_changed.emit(True)
                buf = b''
                while self._running:
                    chunk = stream.read(4096)
                    if not chunk:
                        break
                    buf += chunk
                    a = buf.find(b'\xff\xd8')
                    b = buf.find(b'\xff\xd9')
                    if a != -1 and b != -1 and b > a:
                        jpg = buf[a:b+2]
                        buf = buf[b+2:]
                        arr = np.frombuffer(jpg, dtype=np.uint8)
                        frame = cv2.imdecode(arr, cv2.IMREAD_COLOR)
                        if frame is not None:
                            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                            h, w, ch = rgb.shape
                            qimg = QImage(rgb.data, w, h, ch * w, QImage.Format_RGB888).copy()
                            self.frame_ready.emit(qimg)
                stream.close()
            except Exception:
                self.status_changed.emit(False)
                time.sleep(1.0)
            if self._running:
                time.sleep(0.5)

    def set_url(self, url):
        self.url = url

    def stop(self):
        self._running = False
        self.wait(2000)


class StatusPollThread(QThread):
    """Polls /events SSE endpoint and emits parsed JSON status."""
    status_ready = pyqtSignal(dict)
    connection_changed = pyqtSignal(bool)

    def __init__(self, base_url, parent=None):
        super().__init__(parent)
        self.base_url = base_url
        self._running = True

    def run(self):
        while self._running:
            try:
                req = urllib.request.Request(f"{self.base_url}/events")
                resp = urllib.request.urlopen(req, timeout=10)
                self.connection_changed.emit(True)
                buf = b''
                while self._running:
                    line = resp.readline()
                    if not line:
                        break
                    if line.startswith(b'data: '):
                        try:
                            data = json.loads(line[6:].decode())
                            self.status_ready.emit(data)
                        except Exception:
                            pass
                resp.close()
            except Exception:
                self.connection_changed.emit(False)
                time.sleep(1.0)
            if self._running:
                time.sleep(0.5)

    def set_base_url(self, url):
        self.base_url = url

    def stop(self):
        self._running = False
        self.wait(2000)


class StreamPanel(QFrame):
    """A single video stream panel with title label and live image."""
    def __init__(self, title, accent_color, parent=None):
        super().__init__(parent)
        self.setStyleSheet(f"""
            QFrame {{
                background-color: #000000;
                border: 2px solid {BORDER_COL};
                border-radius: 6px;
            }}
        """)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)

        self.title_label = QLabel(title)
        self.title_label.setStyleSheet(f"""
            background-color: rgba(0,0,0,180);
            color: {accent_color};
            padding: 4px 10px;
            font-family: monospace;
            font-size: 11px;
            font-weight: bold;
            border: none;
        """)
        self.title_label.setFixedHeight(24)

        self.image_label = QLabel("waiting for stream...")
        self.image_label.setAlignment(Qt.AlignCenter)
        self.image_label.setStyleSheet(f"color: #555; background-color: #000; border: none;")
        self.image_label.setMinimumSize(200, 150)
        self.image_label.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)

        layout.addWidget(self.title_label)
        layout.addWidget(self.image_label, 1)

        self._last_pixmap = None

    def update_frame(self, qimg: QImage):
        pixmap = QPixmap.fromImage(qimg)
        self._last_pixmap = pixmap
        self._rescale()

    def _rescale(self):
        if self._last_pixmap is None:
            return
        scaled = self._last_pixmap.scaled(
            self.image_label.size(), Qt.KeepAspectRatio, Qt.SmoothTransformation
        )
        self.image_label.setPixmap(scaled)

    def resizeEvent(self, event):
        self._rescale()
        super().resizeEvent(event)

    def set_offline(self):
        self.image_label.setText("disconnected")
        self.image_label.setPixmap(QPixmap())


class StatCard(QFrame):
    """Small sidebar stat card — label + value."""
    def __init__(self, label_text, parent=None):
        super().__init__(parent)
        self.setStyleSheet(f"""
            QFrame {{
                background-color: {CARD_BG};
                border: 1px solid {BORDER_COL};
                border-radius: 6px;
            }}
        """)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(10, 8, 10, 8)
        layout.setSpacing(2)

        self.lbl = QLabel(label_text.upper())
        self.lbl.setStyleSheet(f"color: #666; font-size: 9px; font-family: monospace; border: none;")

        self.val = QLabel("—")
        self.val.setStyleSheet(f"color: {TEXT_COL}; font-size: 14px; font-weight: bold; "
                               f"font-family: monospace; border: none;")
        self.val.setWordWrap(True)

        layout.addWidget(self.lbl)
        layout.addWidget(self.val)

    def set_value(self, text, color=None):
        self.val.setText(str(text))
        c = color or TEXT_COL
        self.val.setStyleSheet(f"color: {c}; font-size: 14px; font-weight: bold; "
                               f"font-family: monospace; border: none;")


class AscendDashboard(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("ASCEND Dashboard")
        self.resize(1500, 900)
        self.setStyleSheet(f"background-color: {DARK_BG}; color: {TEXT_COL};")

        self.pi_ip = "10.97.251.1"
        self.stream_threads = {}
        self.status_thread = None

        self._build_ui()
        self._connect()

    # ── UI construction ─────────────────────────────────────────────────────
    def _build_ui(self):
        central = QWidget()
        self.setCentralWidget(central)
        root = QVBoxLayout(central)
        root.setContentsMargins(8, 8, 8, 8)
        root.setSpacing(8)

        # Header bar
        header = QFrame()
        header.setStyleSheet(f"background-color: {PANEL_BG}; border-radius: 6px;")
        header.setFixedHeight(50)
        hl = QHBoxLayout(header)
        hl.setContentsMargins(12, 6, 12, 6)

        self.dot = QLabel("●")
        self.dot.setStyleSheet(f"color: {RED}; font-size: 16px; border: none;")

        title = QLabel("ASCEND Dashboard")
        title.setStyleSheet(f"color: {ACCENT}; font-size: 15px; font-weight: bold; "
                            f"font-family: monospace; border: none;")

        ip_label = QLabel("Pi IP:")
        ip_label.setStyleSheet("color: #888; font-family: monospace; border: none;")

        self.ip_input = QLineEdit(self.pi_ip)
        self.ip_input.setFixedWidth(140)
        self.ip_input.setStyleSheet(f"""
            background-color: {CARD_BG}; color: {TEXT_COL};
            border: 1px solid {BORDER_COL}; border-radius: 4px;
            padding: 4px 8px; font-family: monospace;
        """)

        connect_btn = QPushButton("Connect")
        connect_btn.setStyleSheet(f"""
            QPushButton {{
                background-color: {CARD_BG}; color: {ACCENT};
                border: 1px solid {ACCENT}; border-radius: 4px;
                padding: 5px 14px; font-family: monospace;
            }}
            QPushButton:hover {{ background-color: #1f2a2e; }}
        """)
        connect_btn.clicked.connect(self._on_connect_clicked)

        self.status_label = QLabel("not connected")
        self.status_label.setStyleSheet("color: #666; font-family: monospace; font-size: 11px; border: none;")

        hl.addWidget(self.dot)
        hl.addWidget(title)
        hl.addSpacing(20)
        hl.addWidget(ip_label)
        hl.addWidget(self.ip_input)
        hl.addWidget(connect_btn)
        hl.addStretch()
        hl.addWidget(self.status_label)

        root.addWidget(header)

        # Body — streams grid + sidebar
        body = QHBoxLayout()
        body.setSpacing(8)

        # Stream grid (2x2)
        grid_frame = QFrame()
        grid = QGridLayout(grid_frame)
        grid.setSpacing(6)
        grid.setContentsMargins(0, 0, 0, 0)

        self.panel_raw      = StreamPanel("RAW CAM — TAKEOFF", "#7ef0ff")
        self.panel_orb      = StreamPanel("ORB SURVEY", "#4caf50")
        self.panel_boundary = StreamPanel("BOUNDARY DETECTION", "#ff9800")
        self.panel_qr       = StreamPanel("QR PRECISION LANDING", "#ff5588")

        grid.addWidget(self.panel_raw,      0, 0)
        grid.addWidget(self.panel_orb,      0, 1)
        grid.addWidget(self.panel_boundary, 1, 0)
        grid.addWidget(self.panel_qr,       1, 1)
        grid.setColumnStretch(0, 1)
        grid.setColumnStretch(1, 1)
        grid.setRowStretch(0, 1)
        grid.setRowStretch(1, 1)

        body.addWidget(grid_frame, 3)

        # Sidebar
        sidebar = QFrame()
        sidebar.setFixedWidth(220)
        sidebar.setStyleSheet(f"background-color: {PANEL_BG}; border-radius: 6px;")
        sl = QVBoxLayout(sidebar)
        sl.setContentsMargins(10, 10, 10, 10)
        sl.setSpacing(8)

        self.card_mode     = StatCard("Mode")
        self.card_armed    = StatCard("Armed")
        self.card_alt      = StatCard("Altitude")
        self.card_flow     = StatCard("Flow Quality")
        self.card_ekf      = StatCard("EKF")
        self.card_ap       = StatCard("Autopilot State")
        self.card_orb_link = StatCard("ORB Link")
        self.card_boundary = StatCard("Boundary")

        for c in (self.card_mode, self.card_armed, self.card_alt, self.card_flow,
                  self.card_ekf, self.card_ap, self.card_orb_link, self.card_boundary):
            sl.addWidget(c)
        sl.addStretch()

        body.addWidget(sidebar, 0)

        root.addLayout(body, 1)

    # ── Connection management ───────────────────────────────────────────────
    def _on_connect_clicked(self):
        self.pi_ip = self.ip_input.text().strip()
        self._disconnect_all()
        self._connect()

    def _disconnect_all(self):
        for t in self.stream_threads.values():
            t.stop()
        self.stream_threads = {}
        if self.status_thread:
            self.status_thread.stop()
            self.status_thread = None

    def _connect(self):
        base = f"http://{self.pi_ip}"

        streams = {
            'raw':      (f"{base}:8081/stream", self.panel_raw),
            'orb':      (f"{base}:8082/stream", self.panel_orb),
            'boundary': (f"{base}:8084/stream", self.panel_boundary),
            'qr':       (f"{base}:8083/stream", self.panel_qr),
        }

        for key, (url, panel) in streams.items():
            t = MJPEGStreamThread(url)
            t.frame_ready.connect(panel.update_frame)
            t.status_changed.connect(lambda ok, p=panel: (None if ok else p.set_offline()))
            t.start()
            self.stream_threads[key] = t

        self.status_thread = StatusPollThread(f"{base}:5760")
        self.status_thread.status_ready.connect(self._on_status)
        self.status_thread.connection_changed.connect(self._on_dashboard_connection)
        self.status_thread.start()

        self.status_label.setText(f"connecting to {self.pi_ip} ...")

    def _on_dashboard_connection(self, connected: bool):
        if connected:
            self.dot.setStyleSheet(f"color: {GREEN}; font-size: 16px; border: none;")
            self.status_label.setText(f"connected — {self.pi_ip}")
        else:
            self.dot.setStyleSheet(f"color: {RED}; font-size: 16px; border: none;")
            self.status_label.setText(f"disconnected — retrying...")

    # ── Status updates ───────────────────────────────────────────────────────
    def _on_status(self, d: dict):
        mode = d.get('mode', '—')
        self.card_mode.set_value(mode)

        armed = d.get('armed', False)
        self.card_armed.set_value("ARMED" if armed else "DISARMED",
                                  GREEN if armed else RED)

        alt = d.get('alt_m', 0)
        alt_src = d.get('alt_source', '?')
        self.card_alt.set_value(f"{alt:.3f} m\n[{alt_src}]")

        fq = d.get('flow_qual', 0)
        fhealth = d.get('flow_health', 'NONE')
        fcolor = {'GOOD': GREEN, 'OK': YELLOW, 'WEAK': ORANGE, 'NONE': RED}.get(fhealth, TEXT_COL)
        fvx = d.get('flow_vx', 0); fvy = d.get('flow_vy', 0)
        self.card_flow.set_value(f"{fq}/255 [{fhealth}]\nvx={fvx:.3f} vy={fvy:.3f}", fcolor)

        ekf_flags = d.get('ekf_flags', 0)
        bits = [(0, 'ATT'), (1, 'VELH'), (2, 'VELV'), (3, 'POSREL'), (5, 'POSZ')]
        ekf_str = ' '.join(f"{'✓' if ekf_flags & (1 << b) else '✗'}{n}" for b, n in bits)
        self.card_ekf.set_value(ekf_str)

        ap_state = d.get('ap_state', 'IDLE')
        ap_colors = {'IDLE': TEXT_COL, 'TAKEOFF': YELLOW, 'SURVEY': GREEN,
                    'LAND': ORANGE, 'DONE': ACCENT}
        self.card_ap.set_value(ap_state, ap_colors.get(ap_state, TEXT_COL))

        orb_running = d.get('orb_running', False)
        orb_connected = d.get('orb_connected', False)
        if not orb_running:
            self.card_orb_link.set_value("not running", "#666")
        elif orb_connected:
            self.card_orb_link.set_value("CONNECTED", GREEN)
        else:
            self.card_orb_link.set_value("DISCONNECTED", RED)

        boundary = d.get('boundary', {})
        if boundary.get('running'):
            sides = boundary.get('sides', {})
            side_str = '  '.join(f"{k}={v}" for k, v in sides.items())
            inside = boundary.get('inside', False)
            confirmed = boundary.get('confirmed', 0)
            self.card_boundary.set_value(f"{side_str}\ninside={inside} conf={confirmed}/4")
        else:
            self.card_boundary.set_value("not running", "#666")

        # Switch active stream highlight
        active = d.get('active_stream', 'raw')
        self._highlight_active(active)

    def _highlight_active(self, active: str):
        panels = {'raw': self.panel_raw, 'orb': self.panel_orb, 'qr': self.panel_qr}
        for key, panel in panels.items():
            if key == active:
                panel.setStyleSheet(f"""
                    QFrame {{ background-color: #000; border: 2px solid {ACCENT}; border-radius: 6px; }}
                """)
            else:
                panel.setStyleSheet(f"""
                    QFrame {{ background-color: #000; border: 2px solid {BORDER_COL}; border-radius: 6px; }}
                """)

    def closeEvent(self, event):
        self._disconnect_all()
        event.accept()


def main():
    app = QApplication(sys.argv)
    app.setStyle('Fusion')
    win = AscendDashboard()
    win.show()
    sys.exit(app.exec_())


if __name__ == '__main__':
    main()
