import numpy as np
import pyqtgraph as pg
from PyQt5.QtWidgets import QVBoxLayout, QWidget


class CCAWindow(QWidget):
    """Rolling plot of canonical correlations over time."""

    MAXLEN = 50

    def __init__(self, n_components: int = 1):
        super().__init__()
        self.setWindowTitle("CCA - Canonical Correlations (online)")
        self.resize(700, 350)

        self.n_components = n_components

        layout = QVBoxLayout(self)
        self.plot = pg.PlotWidget()
        self.plot.setYRange(0, 1)
        self.plot.showGrid(x=True, y=True)
        self.plot.setLabel("left", "Canonical Correlation")
        self.plot.setLabel("bottom", "Window #")
        self.plot.setMouseEnabled(x=False, y=False)
        self.plot.hideButtons()

        # One curve per canonical variate; colour-coded
        self._curves = []
        colors = ["y", "c", "m", "g", "r", "w"]
        for i in range(n_components):
            color = colors[i % len(colors)]
            curve = self.plot.plot(
                pen=pg.mkPen(color, width=2),
                name=f"CC{i + 1}",
            )
            self._curves.append(curve)

        self.plot.addLegend()
        layout.addWidget(self.plot)

        # Ring buffers
        self._ys = np.full((self.MAXLEN, n_components), np.nan, dtype=np.float32)
        self._ptr = 0
        self._cnt = 0
        self._idx = 0

    def add_point(self, correlations: np.ndarray):
        """Append one window's worth of canonical correlations."""
        k = min(len(correlations), self.n_components)
        self._ys[self._ptr, :k] = correlations[:k]
        self._ptr = (self._ptr + 1) % self.MAXLEN
        self._cnt = min(self._cnt + 1, self.MAXLEN)
        self._idx += 1

        if self._cnt < self.MAXLEN:
            ys_view = self._ys[: self._cnt]
            xs = np.arange(self._idx - self._cnt, self._idx, dtype=np.int32)
        else:
            ys_view = np.roll(self._ys, -self._ptr, axis=0)
            xs = np.arange(self._idx - self.MAXLEN, self._idx, dtype=np.int32)

        for i, curve in enumerate(self._curves):
            curve.setData(xs, ys_view[:, i])

    def reset(self):
        self._ys[:] = np.nan
        self._ptr = 0
        self._cnt = 0
        self._idx = 0
        for curve in self._curves:
            curve.setData([], [])
