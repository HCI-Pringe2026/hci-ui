import numpy as np
import pyqtgraph as pg
from PyQt5.QtCore import Qt
from PyQt5.QtWidgets import QVBoxLayout, QWidget


class WaveletWindow(QWidget):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Wavelet Scalogram (online)")
        self.resize(800, 400)

        layout = QVBoxLayout(self)
        
        # Создаем виджет для изображения
        self.plot = pg.PlotWidget()
        self.plot.setLabel("left", "Scale")
        self.plot.setLabel("bottom", "Time (samples)")
        self.plot.setMouseEnabled(x=False, y=False)
        self.plot.hideButtons()
        
        # Создаем ImageItem для скалограммы
        self.img = pg.ImageItem()
        self.plot.addItem(self.img)
        
        # Добавляем colorbar
        self.colorbar = pg.ColorBarItem(
            values=(0, 1),
            colorMap=pg.colormap.get('viridis'),
            orientation='right'
        )
        self.colorbar.setImageItem(self.img)
        
        layout.addWidget(self.plot)
        
        # Текущее состояние
        self.current_coeffs = None
        self.current_scales = None
        self.scale_indices = None
        self.cmap = pg.colormap.get('viridis')
        
    def set_scales(self, scales):
        """Сохраняет информацию о масштабах для правильного отображения"""
        self.current_scales = scales
        self.scale_indices = np.arange(len(scales))
        
    def update_scalogram(self, coeffs, scales, timestamp):
        """Обновляет скалограмму новыми коэффициентами"""
        if coeffs is None or len(coeffs) == 0:
            return
            
        self.current_coeffs = coeffs
        self.current_scales = scales
        
        # Берем амплитуды (модуль коэффициентов)
        scalogram = np.abs(coeffs)
        
        # Нормализуем для лучшего отображения
        if scalogram.max() > 0:
            scalogram = scalogram / scalogram.max()
        
        # Транспонируем для правильной ориентации (время по X, масштаб по Y)
        scalogram = scalogram.T
        
        # Обновляем изображение
        self.img.setImage(scalogram)
        
        # Настраиваем оси
        n_scales, n_time = scalogram.shape
        self.img.setRect(0, 0, n_time, n_scales)
        
        # Обновляем цветовую шкалу
        self.colorbar.setLevels((scalogram.min(), scalogram.max()))
        
        # Устанавливаем подписи для оси Y (масштабы)
        if n_scales > 0 and self.scale_indices is not None:
            # Показываем только некоторые метки для масштабов
            tick_indices = np.linspace(0, n_scales-1, min(5, n_scales), dtype=int)
            tick_scales = [f"{scales[i]:.1f}" for i in tick_indices]
            ticks = [(i, s) for i, s in zip(tick_indices, tick_scales)]
            axis = self.plot.getAxis('left')
            axis.setTicks([ticks])
        
        # Автоматически подбираем диапазон
        self.plot.autoRange()
        
    def reset(self):
        """Сбрасывает скалограмму"""
        self.img.clear()
        self.current_coeffs = None
