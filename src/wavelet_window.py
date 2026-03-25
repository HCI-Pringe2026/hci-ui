import logging

import numpy as np
import pyqtgraph as pg
from PyQt5.QtGui import QFont
from PyQt5.QtWidgets import QLabel, QTabWidget, QTextEdit, QVBoxLayout, QWidget

logger = logging.getLogger(__name__)

_MATRIX_CSS = """
    QTextEdit {
        background: #1e1e1e;
        color: #d4d4d4;
        font-family: 'Courier New', monospace;
        font-size: 11px;
        border: none;
    }
"""


class WaveletWindow(QWidget):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Wavelet Scalogram (online)")
        self.resize(820, 520)

        tabs = QTabWidget(self)
        main_layout = QVBoxLayout(self)
        main_layout.setContentsMargins(0, 0, 0, 0)
        main_layout.addWidget(tabs)

        # Tab 1: rolling scalogram
        scalogram_widget = QWidget()
        sl = QVBoxLayout(scalogram_widget)
        sl.setContentsMargins(4, 4, 4, 4)

        self.plot = pg.PlotWidget()
        self.plot.setLabel("left", "Scale")
        self.plot.setLabel("bottom", "Time (samples)")
        self.plot.setMouseEnabled(x=False, y=False)
        self.plot.hideButtons()

        self.img = pg.ImageItem()
        self.plot.addItem(self.img)

        self.colorbar = pg.ColorBarItem(
            values=(0, 1),
            colorMap=pg.colormap.get("viridis"),
            orientation="right",
        )
        self.colorbar.setImageItem(self.img)
        sl.addWidget(self.plot)
        tabs.addTab(scalogram_widget, "Scalogram")

        # Tab 2: numerical coefficient matrix
        matrix_widget = QWidget()
        ml = QVBoxLayout(matrix_widget)
        ml.setContentsMargins(4, 4, 4, 4)

        self._matrix_info = QLabel()
        self._matrix_info.setStyleSheet("color: #aaaaaa; font-size: 11px;")
        ml.addWidget(self._matrix_info)

        self._matrix_view = QTextEdit()
        self._matrix_view.setReadOnly(True)
        self._matrix_view.setStyleSheet(_MATRIX_CSS)
        self._matrix_view.setLineWrapMode(QTextEdit.NoWrap)
        font = QFont("Courier New", 11)
        font.setStyleHint(QFont.Monospace)
        self._matrix_view.setFont(font)
        ml.addWidget(self._matrix_view)

        tabs.addTab(matrix_widget, "Coefficient matrix")

        self.current_coeffs = None
        self.current_scales = None
        self._tabs = tabs

    def set_scales(self, scales):
        self.current_scales = scales

    def update_scalogram(self, coeffs, scales):
        if coeffs is None or len(coeffs) == 0:
            return

        self.current_coeffs = coeffs
        self.current_scales = scales

        amp = np.abs(coeffs)  # (n_scales, n_time)

        logger.debug(
            "Wavelet coefficient matrix  shape=%s  min=%.4f  max=%.4f  mean=%.4f",
            amp.shape,
            float(amp.min()),
            float(amp.max()),
            float(amp.mean()),
        )
        logger.debug("Coefficient matrix (|W|):\n%s", np.array2string(amp, precision=4, suppress_small=True))

        vmin = float(amp.min())
        vmax = float(amp.max()) if amp.max() > 0 else 1.0

        # Tab 1 — scalogram
        scalogram_T = amp.T  # (n_time, n_scales)
        self.img.setImage(scalogram_T)
        n_time, n_scales = scalogram_T.shape
        self.img.setRect(0, 0, n_time, n_scales)
        self.colorbar.setLevels((vmin, vmax))
        self._set_scale_ticks(self.plot, scales, n_scales)
        self.plot.autoRange()

        # Tab 2 — only render when visible to avoid wasted work
        if self._tabs.currentIndex() == 1:
            self._refresh_matrix_tab(amp, scales, vmin, vmax)

    def _refresh_matrix_tab(self, amp, scales, vmin, vmax):
        n_scales, n_time = amp.shape
        self._matrix_info.setText(
            f"Shape: {n_scales} scales × {n_time} time samples   "
            f"min={vmin:.4f}   max={vmax:.4f}   mean={amp.mean():.4f}"
        )

        # Cap columns for readability: show at most 40 evenly-spaced time points
        max_cols = 40
        step = max(1, n_time // max_cols)
        col_indices = list(range(0, n_time, step))

        lines = []
        header = "   scale  |  " + "  ".join(f"{i:>7}" for i in col_indices)
        lines.append(header)
        lines.append("-" * len(header))

        for si in range(n_scales):
            row = f"{scales[si]:>8.2f}  |  " + "  ".join(f"{amp[si, ci]:>7.3f}" for ci in col_indices)
            lines.append(row)

        self._matrix_view.setPlainText("\n".join(lines))

    def reset(self):
        self.img.clear()
        self._matrix_view.clear()
        self._matrix_info.setText("")
        self.current_coeffs = None

    @staticmethod
    def _set_scale_ticks(plot_widget, scales, n_scales):
        if n_scales < 1:
            return
        tick_indices = np.linspace(0, n_scales - 1, min(6, n_scales), dtype=int)
        tick_labels = [f"{scales[i]:.1f}" for i in tick_indices]
        plot_widget.getAxis("left").setTicks([list(zip(tick_indices.tolist(), tick_labels))])
