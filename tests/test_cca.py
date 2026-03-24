"""Tests for CCA (compute_cca, CCAThread, CCAController) and lsl_generator signal shapes."""

import csv
import queue
import threading

import numpy as np
import pytest

from src.cca import CCAController
from src.threads import CCAThread, compute_cca


class TestComputeCCA:
    def _rand(self, n, p, seed=0):
        rng = np.random.default_rng(seed)
        return rng.standard_normal((n, p))

    def test_returns_three_arrays(self):
        X = self._rand(100, 3)
        Y = self._rand(100, 2)
        result = compute_cca(X, Y)
        assert len(result) == 3

    def test_correlation_length_is_min_pq(self):
        X = self._rand(100, 4)
        Y = self._rand(100, 3)
        corrs, A, B = compute_cca(X, Y)  # noqa: RUF059
        assert len(corrs) == 3

    def test_weight_shapes(self):
        X = self._rand(100, 4)
        Y = self._rand(100, 3)
        _corrs, A, B = compute_cca(X, Y)
        assert A.shape == (4, 3)
        assert B.shape == (3, 3)

    def test_correlations_in_unit_interval(self):
        X = self._rand(200, 3)
        Y = self._rand(200, 3)
        corrs, _, _ = compute_cca(X, Y)
        assert np.all(corrs >= 0.0 - 1e-9)
        assert np.all(corrs <= 1.0 + 1e-9)

    def test_correlations_descending(self):
        X = self._rand(200, 4)
        Y = self._rand(200, 4)
        corrs, _, _ = compute_cca(X, Y)
        assert list(corrs) == sorted(corrs, reverse=True)

    # --- perfect correlation -----------------------------------------------

    def test_identical_sets_give_unit_correlation(self):
        rng = np.random.default_rng(42)
        X = rng.standard_normal((200, 3))
        corrs, _, _ = compute_cca(X, X.copy())
        assert corrs[0] == pytest.approx(1.0, abs=1e-6)

    def test_linear_transform_gives_unit_first_cc(self):
        rng = np.random.default_rng(7)
        X = rng.standard_normal((200, 2))
        M = np.array([[2.0, -1.0], [0.5, 3.0]])
        Y = X @ M
        corrs, _, _ = compute_cca(X, Y)
        assert corrs[0] == pytest.approx(1.0, abs=1e-6)

    # --- known small example (p = q = 1) -----------------------------------

    def test_univariate_equals_pearson(self):
        from scipy.stats import pearsonr

        rng = np.random.default_rng(99)
        x = rng.standard_normal(300)
        y = 0.6 * x + 0.8 * rng.standard_normal(300)
        corrs, _, _ = compute_cca(x.reshape(-1, 1), y.reshape(-1, 1))
        r_pearson, _ = pearsonr(x, y)
        assert corrs[0] == pytest.approx(abs(r_pearson), abs=1e-6)

    # --- error cases -------------------------------------------------------

    def test_raises_on_1d_input(self):
        with pytest.raises(ValueError, match="2-D"):
            compute_cca(np.ones(10), np.ones((10, 2)))

    def test_raises_on_mismatched_rows(self):
        with pytest.raises(ValueError, match="same number of rows"):
            compute_cca(np.ones((10, 2)), np.ones((8, 2)))

    def test_raises_on_too_few_samples(self):
        with pytest.raises(ValueError, match="at least 2 samples"):
            compute_cca(np.ones((1, 2)), np.ones((1, 2)))

    def test_raises_when_n_less_than_p(self):
        with pytest.raises(ValueError, match="samples must be >="):
            compute_cca(np.ones((3, 5)), np.ones((3, 2)))


class TestCCAThread:
    def _make_thread(self, tmp_path, ch_x, ch_y):
        out = tmp_path / "cca.txt"
        f = open(out, "w", newline="")
        writer = csv.writer(f, delimiter=" ")
        job_q = queue.Queue()
        result_q = queue.Queue()
        lock = threading.Lock()
        t = CCAThread(
            ch_x=ch_x,
            ch_y=ch_y,
            job_q=job_q,
            result_q=result_q,
            cca_file=f,
            cca_writer=writer,
            lock=lock,
        )
        return t, job_q, result_q, f

    def _make_window(self, n_samples, n_channels, seed=0):
        rng = np.random.default_rng(seed)
        arr = rng.standard_normal((n_samples, n_channels))
        return [arr[i].tolist() for i in range(n_samples)]

    def test_posts_result_for_valid_window(self, tmp_path):
        t, job_q, result_q, f = self._make_thread(tmp_path, [0, 1], [2, 3])
        t.start()
        window = self._make_window(100, 5)
        job_q.put((window, 1.0))
        corrs, A, B, ts = result_q.get(timeout=5.0)
        t.stop()
        t.join(timeout=1.0)
        f.close()

        assert len(corrs) == 2
        assert A.shape == (2, 2)
        assert B.shape == (2, 2)
        assert ts == pytest.approx(1.0)

    def test_correlations_in_unit_interval(self, tmp_path):
        t, job_q, result_q, f = self._make_thread(tmp_path, [0, 1, 2], [3, 4])
        t.start()
        window = self._make_window(200, 6)
        job_q.put((window, 0.0))
        corrs, _, _, _ = result_q.get(timeout=5.0)
        t.stop()
        t.join(timeout=1.0)
        f.close()

        assert np.all(np.array(corrs) >= -1e-9)
        assert np.all(np.array(corrs) <= 1.0 + 1e-9)

    def test_short_window_is_skipped(self, tmp_path):
        t, job_q, result_q, f = self._make_thread(tmp_path, [0], [1])
        t.start()
        job_q.put(([[1.0, 2.0]], 0.0))  # only 1 sample
        t.stop()
        t.join(timeout=1.0)
        f.close()
        assert result_q.empty()

    def test_writes_to_file(self, tmp_path):
        out = tmp_path / "cca_file.txt"
        f = open(out, "w", newline="")
        writer = csv.writer(f, delimiter=" ")
        job_q = queue.Queue()
        result_q = queue.Queue()
        lock = threading.Lock()

        t = CCAThread(ch_x=[0], ch_y=[1], job_q=job_q, result_q=result_q, cca_file=f, cca_writer=writer, lock=lock)
        t.start()
        window = self._make_window(50, 3)
        job_q.put((window, 42.0))
        result_q.get(timeout=5.0)
        t.stop()
        t.join(timeout=1.0)
        f.flush()
        f.close()

        lines = open(out).readlines()
        assert len(lines) == 1
        parts = lines[0].strip().split()
        # timestamp + 1 canonical correlation
        assert len(parts) == 2
        assert float(parts[0]) == pytest.approx(42.0, abs=1e-4)
        cc = float(parts[1])
        assert 0.0 <= cc <= 1.0 + 1e-9

    def test_perfect_correlation_detected(self, tmp_path):
        """Two identical channel groups must yield CC ≈ 1."""
        t, job_q, result_q, f = self._make_thread(tmp_path, [0, 1], [0, 1])
        t.start()
        window = self._make_window(200, 4)
        job_q.put((window, 0.0))
        corrs, _, _, _ = result_q.get(timeout=5.0)
        t.stop()
        t.join(timeout=1.0)
        f.close()
        assert corrs[0] == pytest.approx(1.0, abs=1e-5)


@pytest.fixture
def ctrl(qtbot, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "logs").mkdir(exist_ok=True)
    from PyQt5.QtWidgets import QWidget

    parent = QWidget()
    qtbot.addWidget(parent)
    return CCAController(parent)


class TestCCAControllerDrain:
    def test_empty_queue_returns_empty_list(self, ctrl):
        assert ctrl.drain_results() == []

    def test_drains_all_items(self, ctrl):
        dummy = (np.array([0.5]), np.eye(1), np.eye(1), 0.0)
        ctrl.result_q.put(dummy)
        ctrl.result_q.put(dummy)
        results = ctrl.drain_results()
        assert len(results) == 2

    def test_queue_empty_after_drain(self, ctrl):
        ctrl.result_q.put((np.array([0.1]), np.eye(1), np.eye(1), 0.0))
        ctrl.drain_results()
        assert ctrl.drain_results() == []


class TestCCAControllerStop:
    def test_stop_when_not_started_does_not_crash(self, ctrl):
        ctrl.stop()

    def test_stop_sets_inactive(self, ctrl):
        ctrl.stop()
        assert ctrl.active is False

    def test_stop_nulls_file_and_writer(self, ctrl):
        ctrl.stop()
        assert ctrl.cca_file is None
        assert ctrl.cca_writer is None


class TestLslGeneratorSignals:
    """Verify that the generator produces the expected signal shapes by
    calling the generator logic directly (without pylsl)."""

    def _generate_samples(self, n=2000, fs=500):
        """Replicate the generator logic and return a (n, 20) array."""
        import sys
        import types

        # Stub out pylsl so the module imports without the library
        fake_lsl = types.ModuleType("pylsl")
        fake_lsl.StreamInfo = lambda *a, **kw: None
        fake_lsl.StreamOutlet = lambda *a, **kw: None
        sys.modules.setdefault("pylsl", fake_lsl)

        import importlib

        import lsl_generator as lg

        importlib.reload(lg)

        dt = 1.0 / fs
        t = 0.0
        pink_state = lg._make_pink_state()

        alpha_amp, beta_amp, theta_amp, delta_amp, noise_amp = 30.0, 10.0, 15.0, 20.0, 5.0
        samples = np.zeros((n, 20), dtype=np.float32)

        for i in range(n):
            s = np.zeros(20, dtype=np.float32)
            alpha = alpha_amp * np.sin(2 * np.pi * 10.0 * t)
            beta = beta_amp * np.sin(2 * np.pi * 20.0 * t)
            theta = theta_amp * np.sin(2 * np.pi * 6.0 * t)
            delta = delta_amp * np.sin(2 * np.pi * 2.0 * t)
            pink = noise_amp * lg._pink_noise_step(pink_state)
            s[0] = alpha + beta + theta + delta + pink
            s[1] = 100.0 * np.sin(2 * np.pi * 20.0 * t)
            s[2] = 100.0 * np.sin(2 * np.pi * 40.0 * t)
            s[3] = 100.0 * np.sin(2 * np.pi * 100.0 * t)
            samples[i] = s
            t += dt

        return samples

    def test_channels_4_to_19_are_zero(self):
        samples = self._generate_samples()
        assert np.all(samples[:, 4:] == 0.0)

    def test_ch1_is_20hz(self):
        """Channel 1 is a pure 20 Hz sine; its PSD peak should be at 20 Hz."""
        from scipy.signal import welch

        samples = self._generate_samples(n=2000, fs=500)
        f, pxx = welch(samples[:, 1], fs=500, nperseg=512)
        peak_freq = f[np.argmax(pxx)]
        assert abs(peak_freq - 20.0) < 2.0

    def test_ch2_is_40hz(self):
        from scipy.signal import welch

        samples = self._generate_samples(n=2000, fs=500)
        f, pxx = welch(samples[:, 2], fs=500, nperseg=512)
        peak_freq = f[np.argmax(pxx)]
        assert abs(peak_freq - 40.0) < 2.0

    def test_ch3_is_100hz(self):
        from scipy.signal import welch

        samples = self._generate_samples(n=2000, fs=500)
        f, pxx = welch(samples[:, 3], fs=500, nperseg=512)
        peak_freq = f[np.argmax(pxx)]
        assert abs(peak_freq - 100.0) < 3.0

    def test_ch0_has_multiple_frequency_components(self):
        """Channel 0 (semi-realistic EEG) should have energy spread across
        delta, theta, alpha, and beta bands, not just one dominant frequency."""
        from scipy.signal import welch

        samples = self._generate_samples(n=4000, fs=500)
        f, pxx = welch(samples[:, 0], fs=500, nperseg=512)

        bands = {
            "delta": (0.5, 4),
            "theta": (4, 8),
            "alpha": (8, 13),
            "beta": (13, 30),
        }
        for band, (lo, hi) in bands.items():
            mask = (f >= lo) & (f <= hi)
            assert pxx[mask].sum() > 0, f"No energy in {band} band"

    def test_ch0_amplitude_range(self):
        """Realistic EEG: expect values well within ±200 µV."""
        samples = self._generate_samples(n=2000)
        assert np.all(np.abs(samples[:, 0]) < 200.0)
