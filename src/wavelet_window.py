import logging

import numpy as np
import pyqtgraph as pg
from PyQt5.QtWidgets import QVBoxLayout, QWidget

logger = logging.getLogger(__name__)


class WaveletWindow(QWidget):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Wavelet Scalogram (online)")
        self.resize(800, 400)

        layout = QVBoxLayout(self)

        self.plot = pg.PlotWidget()
        self.plot.setLabel("left", "Scale")
        self.plot.setLabel("bottom", "Time (samples)")
        self.plot.setMouseEnabled(x=False, y=False)
        self.plot.hideButtons()

        self.img = pg.ImageItem()
        self.plot.addItem(self.img)

        # ColorBarItem with auto-adjusting levels (non-normalised range)
        self.colorbar = pg.ColorBarItem(
            values=(0, 1),
            colorMap=pg.colormap.get("viridis"),
            orientation="right",
        )
        self.colorbar.setImageItem(self.img)

        layout.addWidget(self.plot)

        self.current_coeffs = None
        self.current_scales = None
        self.scale_indices = None
        self.cmap = pg.colormap.get("viridis")

    def set_scales(self, scales):
        self.current_scales = scales
        self.scale_indices = np.arange(len(scales))

    def update_scalogram(self, coeffs, scales):
        """Update the scalogram with raw (non-normalised) wavelet amplitudes."""
        if coeffs is None or len(coeffs) == 0:
            return

        self.current_coeffs = coeffs
        self.current_scales = scales

        # Absolute value of CWT coefficients - NOT normalised
        scalogram = np.abs(coeffs)  # shape: (n_scales, n_time)

        # Log the raw coefficient matrix
        logger.debug(
            "Wavelet coefficient matrix shape=%s  min=%.4f  max=%.4f  mean=%.4f",
            scalogram.shape,
            float(scalogram.min()),
            float(scalogram.max()),
            float(scalogram.mean()),
        )
        logger.debug("Wavelet coefficients (raw):\n%s", np.array2string(scalogram, precision=4, suppress_small=True))

        # Transpose so that X=time, Y=scale
        scalogram_T = scalogram.T  # shape: (n_time, n_scales)

        self.img.setImage(scalogram_T)

        n_time, n_scales = scalogram_T.shape
        self.img.setRect(0, 0, n_time, n_scales)

        # Set colorbar to actual data range (no normalisation)
        vmin = float(scalogram_T.min())
        vmax = float(scalogram_T.max()) if scalogram_T.max() > 0 else 1.0
        self.colorbar.setLevels((vmin, vmax))

        # Y-axis tick labels (scale values)
        if n_scales > 0:
            tick_indices = np.linspace(0, n_scales - 1, min(5, n_scales), dtype=int)
            tick_labels = [f"{scales[i]:.1f}" for i in tick_indices]
            ticks = list(zip(tick_indices.tolist(), tick_labels))
            self.plot.getAxis("left").setTicks([ticks])

        self.plot.autoRange()

    def reset(self):
        self.img.clear()
        self.current_coeffs = None
