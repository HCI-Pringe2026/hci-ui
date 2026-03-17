import csv
import queue
import threading
from datetime import datetime

import numpy as np
from PyQt5.QtWidgets import QMessageBox, QWidget

from .config import CHANNEL_NAMES
from .threads import WaveletThread
from .wavelet_window import WaveletWindow


class WaveletController:
    def __init__(self, parent: QWidget):
        self.parent = parent

        self.job_q: queue.Queue = queue.Queue(maxsize=2)  # Меньше размер, т.к. данные тяжелые
        self.result_q: queue.Queue = queue.Queue()
        self.lock = threading.Lock()

        self.wavelet_file = None
        self.wavelet_writer = None
        self.wavelet_thread: WaveletThread | None = None
        self.wavelet_window: WaveletWindow | None = None
        self.active = False

    def start(self, data_thread, channel, win, step, wavelet_name, scales):
        if channel not in CHANNEL_NAMES:
            QMessageBox.critical(self.parent, "Error", f"Unknown channel: {channel}")
            return

        ch_idx = CHANNEL_NAMES.index(channel)

        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        fname = f"logs/wavelet_{channel}_{wavelet_name}_win{win}_step{step}_{ts}.txt"
        self.wavelet_file = open(fname, "w", newline="", buffering=8192)
        self.wavelet_writer = csv.writer(self.wavelet_file, delimiter=" ")
        self.wavelet_writer.writerow(["timestamp", "scale", "energy"])

        for q in (self.job_q, self.result_q):
            while not q.empty():
                try:
                    q.get_nowait()
                except queue.Empty:
                    break

        if self.wavelet_thread and self.wavelet_thread.is_alive():
            self.wavelet_thread.stop()
            self.wavelet_thread.join(timeout=0.5)

        self.wavelet_thread = WaveletThread(
            ch_idx=ch_idx,
            wavelet_name=wavelet_name,
            scales=scales,
            job_q=self.job_q,
            result_q=self.result_q,
            wavelet_file=self.wavelet_file,
            wavelet_writer=self.wavelet_writer,
            lock=self.lock,
        )
        self.wavelet_thread.start()

        data_thread.set_wavelet(True, win, step, ch_idx)
        self.active = True

        if self.wavelet_window is None:
            self.wavelet_window = WaveletWindow()
            self.wavelet_window.setWindowTitle(f"Wavelet: {channel} ({wavelet_name})")
        self.wavelet_window.reset()
        self.wavelet_window.set_scales(scales)

        self.wavelet_window.show()
        self.wavelet_window.raise_()
        print(f"Wavelet started: {channel} wavelet={wavelet_name} win={win} step={step} scales={scales}")

    def stop(self, data_thread=None):
        self.active = False

        if data_thread:
            data_thread.set_wavelet(False)

        if self.wavelet_thread:
            self.wavelet_thread.stop()
            self.wavelet_thread.join(timeout=0.5)
            self.wavelet_thread = None

        with self.lock:
            if self.wavelet_file:
                self.wavelet_file.flush()
                self.wavelet_file.close()
                self.wavelet_file = self.wavelet_writer = None

        if self.wavelet_window:
            self.wavelet_window.close()
            self.wavelet_window = None

        print("Wavelet stopped")

    def drain_results(self):
        results = []
        while True:
            try:
                results.append(self.result_q.get_nowait())
            except queue.Empty:
                break
        return results

    def update_plot(self):
        if self.wavelet_window and self.active:
            results = self.drain_results()
            if results:
                # Берем только последний результат для скалограммы
                coeffs, scales, t = results[-1]
                self.wavelet_window.update_scalogram(coeffs, scales, t)
