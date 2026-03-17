import csv
import queue
import threading
from datetime import datetime

import numpy as np
from PyQt5.QtWidgets import QMessageBox, QWidget

from .config import CHANNEL_NAMES
from .entropy_window import EntropyWindow
from .threads import EntropyThread


class EntropyController:
    def __init__(self, parent: QWidget):
        self.parent = parent

        self.job_q: queue.Queue = queue.Queue(maxsize=4)
        self.result_q: queue.Queue = queue.Queue()
        self.lock = threading.Lock()

        self.entropy_file = None
        self.entropy_writer = None
        self.entropy_thread: EntropyThread | None = None
        self.entropy_window: EntropyWindow | None = None
        self.active = False

    def start(self, data_thread, channel, win, step, method, sample_entropy_params=None):
        if channel not in CHANNEL_NAMES:
            QMessageBox.critical(self.parent, "Error", f"Unknown channel: {channel}")
            return

        ch_idx = CHANNEL_NAMES.index(channel)

        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        method_name = "sampen" if method == 0 else "specen"
        fname = f"logs/entropy_{channel}_{method_name}_win{win}_step{step}_{ts}.txt"
        self.entropy_file = open(fname, "w", newline="", buffering=8192)
        self.entropy_writer = csv.writer(self.entropy_file, delimiter=" ")
        self.entropy_writer.writerow(["timestamp", f"{method_name}_{channel}"])

        for q in (self.job_q, self.result_q):
            while not q.empty():
                try:
                    q.get_nowait()
                except queue.Empty:
                    break

        if self.entropy_thread and self.entropy_thread.is_alive():
            self.entropy_thread.stop()
            self.entropy_thread.join(timeout=0.5)

        self.entropy_thread = EntropyThread(
            ch_idx=ch_idx,
            method=method,
            sample_entropy_params=sample_entropy_params or {},
            job_q=self.job_q,
            result_q=self.result_q,
            entropy_file=self.entropy_file,
            entropy_writer=self.entropy_writer,
            lock=self.lock,
        )
        self.entropy_thread.start()

        data_thread.set_entropy(True, win, step, ch_idx, self.job_q)
        self.active = True
        
        if self.entropy_window is None:
            self.entropy_window = EntropyWindow()
        self.entropy_window.setWindowTitle(f"Entropy: {channel} ({method_name})")
        self.entropy_window.reset()

        self.entropy_window.show()
        self.entropy_window.raise_()
        print(f"Entropy started: {channel} method={method_name} win={win} step={step}")

    def stop(self, data_thread=None):
        self.active = False

        if data_thread:
            data_thread.set_entropy(False, 0, 0, 0, None)

        if self.entropy_thread:
            self.entropy_thread.stop()
            self.entropy_thread.join(timeout=0.5)
            self.entropy_thread = None

        with self.lock:
            if self.entropy_file:
                self.entropy_file.flush()
                self.entropy_file.close()
                self.entropy_file = self.entropy_writer = None

        if self.entropy_window:
            self.entropy_window.close()
            self.entropy_window = None

        print("Entropy stopped")

    def drain_results(self):
        results = []
        while True:
            try:
                results.append(self.result_q.get_nowait())
            except queue.Empty:
                break
        return results