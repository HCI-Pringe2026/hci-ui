import contextlib
import logging
import queue
import threading
import time
from collections import deque

import numpy as np
import pywt
from sampen import sampen2
from scipy.stats import pearsonr, spearmanr

from .config import CHANNEL_NAMES, LOG_FLUSH_N

logger = logging.getLogger(__name__)


class DataThread(threading.Thread):
    def __init__(
        self,
        inlet,
        fs,
        log_file,
        log_writer,
        disp_lock,
        disp_buffers,
        corr_job_q,
        active_channels_getter,
        shown_channels_getter,
    ):
        super().__init__(daemon=True)
        self.inlet = inlet
        self.fs = fs
        self.log_file = log_file
        self.log_writer = log_writer
        self.disp_lock = disp_lock
        self.disp_buffers = disp_buffers
        self.corr_job_q = corr_job_q
        self.entropy_job_q = None
        self.wavelet_job_q = None
        self.active_channels_getter = active_channels_getter
        self.shown_channels_getter = shown_channels_getter

        self.running = True

        # Corr
        self.corr_active = False
        self.window_size = 500
        self.step_size = 50
        self.corr_ring = deque()
        self.samples_step = 0

        # ENT
        self.entropy_active = False
        self.entropy_window_size = 500
        self.entropy_step_size = 50
        self.entropy_ring = deque()
        self.entropy_samples_step = 0
        self.entropy_ch_idx = 0

        # Wave
        self.wavelet_active = False
        self.wavelet_window_size = 500
        self.wavelet_step_size = 50
        self.wavelet_ring = deque()
        self.wavelet_samples_step = 0
        self.wavelet_ch_idx = 0

        # RGB
        self.rgb_active = False
        self.rgb_rings = [deque() for _ in range(6)]
        self.rgb_ch_idx = list(range(6))

        # CCA
        self.cca_active = False
        self.cca_window_size = 500
        self.cca_step_size = 50
        self.cca_ring: deque = deque()
        self.cca_samples_step = 0
        self.cca_job_q: queue.Queue | None = None

        self._flush_cnt = 0

    def run(self):
        while self.running:
            chunk, timestamps = self.inlet.pull_chunk(timeout=0.02, max_samples=256)
            if not chunk:
                continue

            active_channels = self.active_channels_getter()
            shown_channels = self.shown_channels_getter()
            active_indices = [CHANNEL_NAMES.index(ch) for ch in active_channels]

            rows = []
            disp_batch = {ch: [] for ch in shown_channels}

            for sample, ts in zip(chunk, timestamps):
                t = ts if ts else time.time()

                row = []
                for i in active_indices:
                    row.append(f"{sample[i]:.4f}" if i < len(sample) else "0.0000")
                rows.append(row)

                for i, ch in enumerate(CHANNEL_NAMES):
                    if ch in disp_batch and i < len(sample):
                        disp_batch[ch].append(sample[i])

                # Corr
                if self.corr_active:
                    self.corr_ring.append(sample)
                    self.samples_step += 1
                    if self.samples_step >= self.step_size:
                        self.samples_step = 0
                        if len(self.corr_ring) >= self.window_size:
                            with contextlib.suppress(queue.Full):
                                self.corr_job_q.put_nowait((list(self.corr_ring), t))

                # ENTROPY
                if self.entropy_active and self.entropy_job_q is not None:
                    self.entropy_ring.append(sample[self.entropy_ch_idx])
                    self.entropy_samples_step += 1
                    if self.entropy_samples_step >= self.entropy_step_size:
                        self.entropy_samples_step = 0
                        if len(self.entropy_ring) >= self.entropy_window_size:
                            with contextlib.suppress(queue.Full):
                                self.entropy_job_q.put_nowait((list(self.entropy_ring), t))

                # Wavelet
                if self.wavelet_active and self.wavelet_job_q is not None:
                    self.wavelet_ring.append(sample[self.wavelet_ch_idx])
                    self.wavelet_samples_step += 1
                    if self.wavelet_samples_step >= self.wavelet_step_size:
                        self.wavelet_samples_step = 0
                        if len(self.wavelet_ring) >= self.wavelet_window_size:
                            with contextlib.suppress(queue.Full):
                                self.wavelet_job_q.put_nowait((list(self.wavelet_ring), t))

                # RGB
                if self.rgb_active:
                    for k, ci in enumerate(self.rgb_ch_idx):
                        if ci < len(sample):
                            self.rgb_rings[k].append(sample[ci])

                # CCA
                if self.cca_active and self.cca_job_q is not None:
                    self.cca_ring.append(sample)
                    self.cca_samples_step += 1
                    if self.cca_samples_step >= self.cca_step_size:
                        self.cca_samples_step = 0
                        if len(self.cca_ring) >= self.cca_window_size:
                            with contextlib.suppress(queue.Full):
                                self.cca_job_q.put_nowait((list(self.cca_ring), t))

            for row in rows:
                self.log_writer.writerow(row)
            self._flush_cnt += len(rows)
            if self._flush_cnt >= LOG_FLUSH_N:
                self.log_file.flush()
                self._flush_cnt = 0

            with self.disp_lock:
                for ch in shown_channels:
                    if ch in self.disp_buffers:
                        self.disp_buffers[ch].extend(disp_batch[ch])

    def stop(self):
        self.running = False

    def set_corr(self, active, window_size=500, step_size=50):
        self.window_size = window_size
        self.step_size = step_size
        self.corr_ring = deque(maxlen=window_size)
        self.samples_step = 0
        self.corr_active = active

    def set_entropy(self, active, window_size, step_size, ch_idx, job_q):
        self.entropy_active = active
        if active:
            self.entropy_window_size = window_size
            self.entropy_step_size = step_size
            self.entropy_ring = deque(maxlen=window_size)
            self.entropy_samples_step = 0
            self.entropy_ch_idx = ch_idx
            self.entropy_job_q = job_q
        else:
            self.entropy_job_q = None
            self.entropy_ring.clear()

    def set_wavelet(self, active, window_size, step_size, ch_idx, job_q):
        self.wavelet_active = active
        if active:
            self.wavelet_window_size = window_size
            self.wavelet_step_size = step_size
            self.wavelet_ring = deque(maxlen=window_size)
            self.wavelet_samples_step = 0
            self.wavelet_ch_idx = ch_idx
            self.wavelet_job_q = job_q
        else:
            self.wavelet_job_q = None
            self.wavelet_ring.clear()

    def set_rgb(self, active, ch_indices, window_size=500):
        self.rgb_ch_idx = ch_indices
        self.rgb_rings = [deque(maxlen=window_size) for _ in range(6)]
        self.rgb_active = active

    def set_cca(self, active: bool, window_size: int = 500, step_size: int = 50, job_q: queue.Queue | None = None):
        self.cca_active = active
        if active:
            self.cca_window_size = window_size
            self.cca_step_size = step_size
            self.cca_ring = deque(maxlen=window_size)
            self.cca_samples_step = 0
            self.cca_job_q = job_q
        else:
            self.cca_job_q = None
            self.cca_ring.clear()


class CorrThread(threading.Thread):
    def __init__(self, i1, i2, method, job_q, result_q, corr_file, corr_writer, lock, sound_callback=None):
        super().__init__(daemon=True)
        self.i1 = i1
        self.i2 = i2
        self.method = method  # 0 = Spearman, 1 = Pearson
        self.job_q = job_q
        self.result_q = result_q
        self.corr_file = corr_file
        self.corr_writer = corr_writer
        self.lock = lock
        self.running = True
        self.sound_callback = sound_callback

    def run(self):
        while self.running:
            try:
                window, t = self.job_q.get(timeout=0.1)
            except queue.Empty:
                continue

            i1, i2 = self.i1, self.i2
            try:
                x = np.array([s[i1] for s in window if i1 < len(s)], dtype=np.float64)
                y = np.array([s[i2] for s in window if i2 < len(s)], dtype=np.float64)
            except Exception:
                continue

            if len(x) < 2 or len(y) < 2:
                continue

            if np.all(x == x[0]) or np.all(y == y[0]):
                r = 0.0
            else:
                if self.method == 0:
                    r, _ = spearmanr(x, y)
                else:
                    r, _ = pearsonr(x, y)
                if not np.isfinite(r):
                    r = 0.0

            with self.lock:
                if self.corr_writer:
                    self.corr_writer.writerow([f"{t:.6f}", f"{r:.6f}"])
                    self.corr_file.flush()

            with contextlib.suppress(queue.Full):
                self.result_q.put_nowait((r, t))

    def stop(self):
        self.running = False


class EntropyThread(threading.Thread):
    def __init__(self, ch_idx, method, sample_entropy_params, job_q, result_q, entropy_file, entropy_writer, lock):
        super().__init__(daemon=True)
        self.ch_idx = ch_idx
        self.method = method
        self.params = sample_entropy_params
        self.job_q = job_q
        self.result_q = result_q
        self.entropy_file = entropy_file
        self.entropy_writer = entropy_writer
        self.lock = lock
        self.running = True

    def run(self):
        while self.running:
            try:
                window, t = self.job_q.get(timeout=0.1)
            except queue.Empty:
                continue

            if len(window) < 2:
                continue

            data = np.array(window, dtype=np.float64)

            if self.method == 0:  # Sample Entropy
                try:
                    m = int(self.params.get("m", 2))
                    r = float(self.params.get("r", 0.2))

                    # ruff: disable[SIM108]
                    if np.std(data) > 0:
                        data_norm = (data - np.mean(data)) / np.std(data)
                    else:
                        data_norm = data

                    res = sampen2(data_norm, mm=m, r=r, normalize=False)

                    if res and len(res) > m:
                        ent = res[m][1] if res[m][1] is not None else 0.0
                    else:
                        ent = 0.0
                    # ruff: enable[SIM108]

                except Exception as e:
                    print(f"[EntropyThread] Exception: {e}")
                    ent = 0.0
            else:
                ent = 0.0

            with self.lock:
                if self.entropy_writer:
                    self.entropy_writer.writerow([f"{t:.6f}", f"{ent:.6f}"])
                    self.entropy_file.flush()

            with contextlib.suppress(queue.Full):
                self.result_q.put_nowait((ent, t))

    def stop(self):
        self.running = False


class WaveletThread(threading.Thread):
    def __init__(self, ch_idx, wavelet_name, scales, job_q, result_q, wavelet_file, wavelet_writer, lock):
        super().__init__(daemon=True)
        self.ch_idx = ch_idx
        self.wavelet_name = wavelet_name
        self.scales = scales
        self.job_q = job_q
        self.result_q = result_q
        self.wavelet_file = wavelet_file
        self.wavelet_writer = wavelet_writer
        self.lock = lock
        self.running = True

    def run(self):
        while self.running:
            try:
                window, t = self.job_q.get(timeout=0.1)
            except queue.Empty:
                continue

            if len(window) < 2:
                continue

            data = np.array(window, dtype=np.float64)

            try:
                max_scale = self.scales.get("max_scale", 32)
                num_scales = self.scales.get("num_scales", max_scale)
                scales = np.linspace(1, max_scale, num_scales)
                coeffs, _freqs = pywt.cwt(data, scales, self.wavelet_name, sampling_period=1.0)
            except Exception as e:
                print(f"[WaveletThread] Exception: {e}")
                coeffs = None
                scales = None

            with self.lock:
                if self.wavelet_writer and coeffs is not None:
                    energy = np.mean(np.abs(coeffs))
                    self.wavelet_writer.writerow([f"{t:.6f}", f"{energy:.6f}"])
                    self.wavelet_file.flush()
                    logger.debug("[WaveletThread] coeffs shape=%s  energy=%.4f", coeffs.shape, energy)
                    logger.debug(
                        "[WaveletThread] coefficient matrix:\n%s",
                        np.array2string(np.abs(coeffs), precision=4, suppress_small=True),
                    )

            if coeffs is not None:
                with contextlib.suppress(queue.Full):
                    self.result_q.put_nowait((coeffs, scales, t))

    def stop(self):
        self.running = False


def compute_cca(X: np.ndarray, Y: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute Canonical Correlation Analysis between two multi-variate signals.

    Parameters
    ----------
    X : ndarray of shape (n_samples, p)
        First set of variables.
    Y : ndarray of shape (n_samples, q)
        Second set of variables.

    Returns
    -------
    correlations : ndarray of shape (min(p, q),)
        Canonical correlations, sorted descending.
    A : ndarray of shape (p, min(p, q))
        Canonical weights for X.
    B : ndarray of shape (q, min(p, q))
        Canonical weights for Y.

    Raises
    ------
    ValueError
        If inputs are not 2-D, have fewer samples than variables, or have
        fewer than 2 samples.
    """
    if X.ndim != 2 or Y.ndim != 2:
        raise ValueError("X and Y must be 2-D arrays.")
    n, p = X.shape
    _, q = Y.shape
    if n != Y.shape[0]:
        raise ValueError("X and Y must have the same number of rows.")
    if n < 2:
        raise ValueError("Need at least 2 samples.")
    if n < p or n < q:
        raise ValueError("Number of samples must be >= number of variables.")

    # Centre each variable
    X = X - X.mean(axis=0)
    Y = Y - Y.mean(axis=0)

    # QR decompositions for numerical stability
    Qx, Rx = np.linalg.qr(X, mode="reduced")
    Qy, Ry = np.linalg.qr(Y, mode="reduced")

    # SVD of the cross-covariance of the Q factors
    U, s, Vt = np.linalg.svd(Qx.T @ Qy, full_matrices=False)

    # Clip to valid correlation range
    s = np.clip(s, 0.0, 1.0)

    k = min(p, q)
    correlations = s[:k]

    # Back-transform weights
    A = np.linalg.solve(Rx, U[:, :k])
    B = np.linalg.solve(Ry, Vt[:k, :].T)

    return correlations, A, B


class CCAThread(threading.Thread):
    """Background thread that computes CCA between two channel groups.

    Each job is a tuple ``(window, timestamp)`` where *window* is a list of
    samples (each sample is a list/array with at least ``max(ch_x + ch_y) + 1``
    elements).

    Results posted to *result_q* are tuples
    ``(correlations, A, B, timestamp)``.
    """

    def __init__(
        self,
        ch_x: list[int],
        ch_y: list[int],
        job_q: queue.Queue,
        result_q: queue.Queue,
        cca_file,
        cca_writer,
        lock: threading.Lock,
    ):
        super().__init__(daemon=True)
        self.ch_x = ch_x
        self.ch_y = ch_y
        self.job_q = job_q
        self.result_q = result_q
        self.cca_file = cca_file
        self.cca_writer = cca_writer
        self.lock = lock
        self.running = True

    def run(self):
        while self.running:
            try:
                window, t = self.job_q.get(timeout=0.1)
            except queue.Empty:
                continue

            if len(window) < 2:
                continue

            try:
                arr = np.array(window, dtype=np.float64)  # (n_samples, n_channels)
                X = arr[:, self.ch_x]
                Y = arr[:, self.ch_y]
                correlations, A, B = compute_cca(X, Y)
            except Exception as e:
                logger.warning("[CCAThread] Exception: %s", e)
                continue

            with self.lock:
                if self.cca_writer and self.cca_file:
                    row = [f"{t:.6f}"] + [f"{c:.6f}" for c in correlations]
                    self.cca_writer.writerow(row)
                    self.cca_file.flush()

            with contextlib.suppress(queue.Full):
                self.result_q.put_nowait((correlations, A, B, t))

    def stop(self):
        self.running = False
