import numpy as np
import pyqtgraph as pg
from PyQt5.QtCore import Qt
from PyQt5.QtWidgets import QVBoxLayout, QWidget


class EntropyWindow(QWidget):
    MAXLEN = 50

    def __init__(self):
        super().__init__()
        self.setWindowTitle("Entropy (online)")
        self.resize(600, 300)

        layout = QVBoxLayout(self)
        self.plot = pg.PlotWidget()
        self.plot.showGrid(x=True, y=True)
        self.plot.setLabel("left", "Entropy")
        self.plot.setLabel("bottom", "Window #")
        self.plot.setMouseEnabled(x=False, y=False)
        self.plot.hideButtons()
        self.curve = self.plot.plot(pen=pg.mkPen("c", width=2))
        layout.addWidget(self.plot)

        self._ys = np.full(self.MAXLEN, np.nan, dtype=np.float32)
        self._ptr = 0
        self._cnt = 0
        self._idx = 0

    def add_point(self, val):
        self._ys[self._ptr] = val
        self._ptr = (self._ptr + 1) % self.MAXLEN
        self._cnt = min(self._cnt + 1, self.MAXLEN)
        self._idx += 1

        if self._cnt < self.MAXLEN:
            ys = self._ys[: self._cnt]
            xs = np.arange(self._idx - self._cnt, self._idx, dtype=np.int32)
        else:
            ys = np.roll(self._ys, -self._ptr)
            xs = np.arange(self._idx - self.MAXLEN, self._idx, dtype=np.int32)

        self.curve.setData(xs, ys)

    def reset(self):
        self._ys[:] = np.nan
        self._ptr = 0
        self._cnt = 0
        self._idx = 0
        self.curve.setData([], [])
