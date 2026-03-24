import csv
import queue
import threading
from datetime import datetime

from PyQt5.QtWidgets import QMessageBox, QWidget

from .cca_window import CCAWindow
from .config import CHANNEL_NAMES
from .threads import CCAThread


class CCAController:
    """Controller for online Canonical Correlation Analysis between two channel groups."""

    def __init__(self, parent: QWidget):
        self.parent = parent

        self.job_q: queue.Queue = queue.Queue(maxsize=4)
        self.result_q: queue.Queue = queue.Queue()
        self.lock = threading.Lock()

        self.cca_file = None
        self.cca_writer = None
        self.cca_thread: CCAThread | None = None
        self.cca_window: CCAWindow | None = None
        self.active = False

    def start(self, data_thread, ch_x: list[str], ch_y: list[str], win: int, step: int):
        """Start CCA between channel groups *ch_x* and *ch_y*."""
        for ch in ch_x + ch_y:
            if ch not in CHANNEL_NAMES:
                QMessageBox.critical(self.parent, "Error", f"Unknown channel: {ch}")
                return

        idx_x = [CHANNEL_NAMES.index(c) for c in ch_x]
        idx_y = [CHANNEL_NAMES.index(c) for c in ch_y]

        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        x_str = "_".join(ch_x)
        y_str = "_".join(ch_y)
        fname = f"logs/cca_{x_str}_vs_{y_str}_win{win}_step{step}_{ts}.txt"
        self.cca_file = open(fname, "w", newline="", buffering=8192)
        self.cca_writer = csv.writer(self.cca_file, delimiter=" ")
        k = min(len(idx_x), len(idx_y))
        header = ["timestamp"] + [f"cc{i + 1}" for i in range(k)]
        self.cca_writer.writerow(header)

        for q in (self.job_q, self.result_q):
            while not q.empty():
                try:
                    q.get_nowait()
                except queue.Empty:
                    break

        if self.cca_thread and self.cca_thread.is_alive():
            self.cca_thread.stop()
            self.cca_thread.join(timeout=0.5)

        self.cca_thread = CCAThread(
            ch_x=idx_x,
            ch_y=idx_y,
            job_q=self.job_q,
            result_q=self.result_q,
            cca_file=self.cca_file,
            cca_writer=self.cca_writer,
            lock=self.lock,
        )
        self.cca_thread.start()

        data_thread.set_cca(True, win, step, self.job_q)
        self.active = True

        if self.cca_window is None:
            self.cca_window = CCAWindow(n_components=k)
        title = f"CCA: [{', '.join(ch_x)}] vs [{', '.join(ch_y)}]"
        self.cca_window.setWindowTitle(title)
        self.cca_window.reset()
        self.cca_window.show()
        self.cca_window.raise_()
        print(f"CCA started: {ch_x} vs {ch_y}  win={win}  step={step}")

    def stop(self, data_thread=None):
        self.active = False

        if data_thread:
            data_thread.set_cca(False, 0, 0, None)

        if self.cca_thread:
            self.cca_thread.stop()
            self.cca_thread.join(timeout=0.5)
            self.cca_thread = None

        with self.lock:
            if self.cca_file:
                self.cca_file.flush()
                self.cca_file.close()
                self.cca_file = self.cca_writer = None

        if self.cca_window:
            self.cca_window.close()
            self.cca_window = None

        print("CCA stopped")

    def drain_results(self):
        results = []
        while True:
            try:
                results.append(self.result_q.get_nowait())
            except queue.Empty:
                break
        return results

    def update_plot(self):
        if self.cca_window and self.active:
            results = self.drain_results()
            if results:
                correlations, _A, _B, _t = results[-1]
                self.cca_window.add_point(correlations)
