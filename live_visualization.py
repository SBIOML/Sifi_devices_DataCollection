import collections
import queue
import threading

import numpy as np
import sifi_bridge_py as sbp
from PyQt5 import QtWidgets, QtCore
import pyqtgraph as pg


# ----------------- CONFIG -----------------
EMG_FS = 2000           # Hz
EMG_BUFFER_SEC = 2      # seconds of EMG history to show

IMU_FS = 50             # Hz
IMU_BUFFER_SEC = 5      # seconds of IMU history

PPG_FS = 50             # Hz
PPG_BUFFER_SEC = 5      # seconds of PPG history

# Derived buffer lengths
EMG_BUF_LEN = int(EMG_FS * EMG_BUFFER_SEC)
IMU_BUF_LEN = int(IMU_FS * IMU_BUFFER_SEC)
PPG_BUF_LEN = int(PPG_FS * PPG_BUFFER_SEC)
# ------------------------------------------


def as_list(x):
    """
    Convert incoming data to a clean list of floats.

    Handles:
    - scalar: 1.2
    - list: [1.2, 1.3, 1.4]
    - nested list: [[1.2, 1.3, 1.4]]
    - numpy arrays
    """
    if x is None:
        return []

    if isinstance(x, np.ndarray):
        x = x.tolist()

    if isinstance(x, (list, tuple)):
        if len(x) == 0:
            return []

        # Flatten one level if needed.
        # Example: [[1, 2, 3]] -> [1, 2, 3]
        if isinstance(x[0], (list, tuple, np.ndarray)):
            out = []

            for sub in x:
                if isinstance(sub, np.ndarray):
                    sub = sub.tolist()

                if isinstance(sub, (list, tuple)):
                    out.extend(sub)
                else:
                    out.append(sub)

            x = out

        clean = []

        for v in x:
            try:
                clean.append(float(v))
            except (TypeError, ValueError):
                pass

        return clean

    try:
        return [float(x)]
    except (TypeError, ValueError):
        return []


class DataReaderThread(threading.Thread):
    """Background thread that blocks on bridge.get_data() and pushes packets to a queue."""

    def __init__(self, bridge, pkt_queue, stop_event):
        super().__init__(daemon=True)
        self.bridge = bridge
        self.q = pkt_queue
        self.stop_event = stop_event

    def run(self):
        while not self.stop_event.is_set():
            try:
                pkt = self.bridge.get_data()
                self.q.put(pkt)
            except Exception as e:
                print("Reader thread error:", e)
                break


class BioPointViewer(QtWidgets.QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("BioPoint Live Viewer (EMG + IMU + PPG)")
        self.resize(1200, 800)

        # ---- Buffers ----
        self.emg_buf = collections.deque(
            [0.0] * EMG_BUF_LEN,
            maxlen=EMG_BUF_LEN,
        )

        self.imu_buf = {
            "ax": collections.deque([0.0] * IMU_BUF_LEN, maxlen=IMU_BUF_LEN),
            "ay": collections.deque([0.0] * IMU_BUF_LEN, maxlen=IMU_BUF_LEN),
            "az": collections.deque([0.0] * IMU_BUF_LEN, maxlen=IMU_BUF_LEN),
        }

        self.ppg_buf = {
            "ir": collections.deque([0.0] * PPG_BUF_LEN, maxlen=PPG_BUF_LEN),
            "red": collections.deque([0.0] * PPG_BUF_LEN, maxlen=PPG_BUF_LEN),
            "green": collections.deque([0.0] * PPG_BUF_LEN, maxlen=PPG_BUF_LEN),
            "blue": collections.deque([0.0] * PPG_BUF_LEN, maxlen=PPG_BUF_LEN),
        }

        # ---- UI setup ----
        central = QtWidgets.QWidget()
        self.setCentralWidget(central)
        layout = QtWidgets.QVBoxLayout(central)

        self.plot_widget = pg.GraphicsLayoutWidget()
        layout.addWidget(self.plot_widget)

        # EMG plot
        self.emg_plot = self.plot_widget.addPlot(
            row=0,
            col=0,
            title="EMG (1 ch, last 2 s)",
        )
        self.emg_plot.showGrid(x=True, y=True)

        self.emg_x = np.linspace(-EMG_BUFFER_SEC, 0, EMG_BUF_LEN)
        self.emg_curve = self.emg_plot.plot(
            self.emg_x,
            np.zeros(EMG_BUF_LEN),
        )

        # IMU plot
        self.imu_plot = self.plot_widget.addPlot(
            row=1,
            col=0,
            title="IMU (ax, ay, az)",
        )
        self.imu_plot.showGrid(x=True, y=True)

        self.imu_x = np.linspace(-IMU_BUFFER_SEC, 0, IMU_BUF_LEN)
        self.imu_curves = {
            "ax": self.imu_plot.plot(
                self.imu_x,
                np.zeros(IMU_BUF_LEN),
                pen=pg.mkPen(),
            ),
            "ay": self.imu_plot.plot(
                self.imu_x,
                np.zeros(IMU_BUF_LEN),
                pen=pg.mkPen(),
            ),
            "az": self.imu_plot.plot(
                self.imu_x,
                np.zeros(IMU_BUF_LEN),
                pen=pg.mkPen(),
            ),
        }

        # PPG plot
        self.ppg_plot = self.plot_widget.addPlot(
            row=2,
            col=0,
            title="PPG (IR, Red, Green, Blue)",
        )
        self.ppg_plot.showGrid(x=True, y=True)

        self.ppg_x = np.linspace(-PPG_BUFFER_SEC, 0, PPG_BUF_LEN)
        self.ppg_curves = {
            "ir": self.ppg_plot.plot(
                self.ppg_x,
                np.zeros(PPG_BUF_LEN),
                pen=pg.mkPen(),
            ),
            "red": self.ppg_plot.plot(
                self.ppg_x,
                np.zeros(PPG_BUF_LEN),
                pen=pg.mkPen(),
            ),
            "green": self.ppg_plot.plot(
                self.ppg_x,
                np.zeros(PPG_BUF_LEN),
                pen=pg.mkPen(),
            ),
            "blue": self.ppg_plot.plot(
                self.ppg_x,
                np.zeros(PPG_BUF_LEN),
                pen=pg.mkPen(),
            ),
        }

        # ---- Sifi bridge setup ----
        self.bridge = sbp.SifiBridge()

        print("Connecting to BioPoint_v1_3...")
        self.bridge.connect(handle=sbp.DeviceType.BIOPOINT_V1_3)

        # Only enable channels we actually use
        self.bridge.set_channels(
            ecg=False,
            emg=True,
            eda=False,
            imu=True,
            ppg=True,
        )

        if not self.bridge.start():
            raise RuntimeError("Failed to start acquisition")

        # ---- Threading: background reader ----
        self.pkt_queue = queue.Queue(maxsize=1000)
        self.stop_event = threading.Event()

        self.reader_thread = DataReaderThread(
            self.bridge,
            self.pkt_queue,
            self.stop_event,
        )
        self.reader_thread.start()

        # ---- Qt timer for GUI update ----
        self.timer = QtCore.QTimer()
        self.timer.setInterval(30)  # ~33 FPS
        self.timer.timeout.connect(self.update_plots)
        self.timer.start()

    def closeEvent(self, event):
        """Ensure clean shutdown when the window is closed."""
        self.timer.stop()
        self.stop_event.set()
        self.reader_thread.join(timeout=2.0)

        try:
            self.bridge.stop()
        except Exception as e:
            print("Error stopping bridge:", e)

        try:
            self.bridge.disconnect()
        except Exception as e:
            print("Error disconnecting bridge:", e)

        event.accept()

    def update_plots(self):
        """Drain the queue, update buffers with ALL samples, then redraw curves."""
        processed_any = False

        while True:
            try:
                pkt = self.pkt_queue.get_nowait()
            except queue.Empty:
                break

            processed_any = True

            ptype = pkt.get("packet_type")
            pdata = pkt.get("data", {})

            # --- EMG ---
            if ptype == "emg":
                emg_samples = as_list(pdata.get("emg", []))

                for v in emg_samples:
                    self.emg_buf.append(v)

            # --- IMU ---
            elif ptype == "imu":
                ax_samples = as_list(pdata.get("ax", pdata.get("acc_x", [])))
                ay_samples = as_list(pdata.get("ay", pdata.get("acc_y", [])))
                az_samples = as_list(pdata.get("az", pdata.get("acc_z", [])))

                # Keep ax, ay, az aligned by using the shortest list.
                n = min(
                    len(ax_samples),
                    len(ay_samples),
                    len(az_samples),
                )

                for i in range(n):
                    self.imu_buf["ax"].append(ax_samples[i])
                    self.imu_buf["ay"].append(ay_samples[i])
                    self.imu_buf["az"].append(az_samples[i])

            # --- PPG ---
            elif ptype == "ppg":
                ppg_data = pdata.get("ppg", pdata)

                ir_samples = as_list(ppg_data.get("ir", []))

                # Support both possible naming formats:
                # r/g/b and red/green/blue
                red_samples = as_list(
                    ppg_data.get("red", ppg_data.get("r", []))
                )
                green_samples = as_list(
                    ppg_data.get("green", ppg_data.get("g", []))
                )
                blue_samples = as_list(
                    ppg_data.get("blue", ppg_data.get("b", []))
                )

                # Keep all PPG channels aligned by using the shortest list.
                n = min(
                    len(ir_samples),
                    len(red_samples),
                    len(green_samples),
                    len(blue_samples),
                )

                for i in range(n):
                    self.ppg_buf["ir"].append(ir_samples[i])
                    self.ppg_buf["red"].append(red_samples[i])
                    self.ppg_buf["green"].append(green_samples[i])
                    self.ppg_buf["blue"].append(blue_samples[i])

        if not processed_any:
            return  # no new data, skip redraw

        # ---- Update plots ----

        # EMG
        emg_arr = np.fromiter(
            self.emg_buf,
            dtype=float,
            count=EMG_BUF_LEN,
        )
        self.emg_curve.setData(self.emg_x, emg_arr)

        # IMU
        for key in ("ax", "ay", "az"):
            imu_arr = np.fromiter(
                self.imu_buf[key],
                dtype=float,
                count=IMU_BUF_LEN,
            )
            self.imu_curves[key].setData(self.imu_x, imu_arr)

        # PPG
        for key in ("ir", "red", "green", "blue"):
            ppg_arr = np.fromiter(
                self.ppg_buf[key],
                dtype=float,
                count=PPG_BUF_LEN,
            )
            self.ppg_curves[key].setData(self.ppg_x, ppg_arr)


def main():
    app = QtWidgets.QApplication([])
    viewer = BioPointViewer()
    viewer.show()
    app.exec_()


if __name__ == "__main__":
    main()