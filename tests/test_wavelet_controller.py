import csv
import queue
import threading

import numpy as np
import pytest

from src.wavelet import WaveletController


@pytest.fixture
def ctrl(qtbot, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    from PyQt5.QtWidgets import QWidget

    parent = QWidget()
    qtbot.addWidget(parent)
    return WaveletController(parent)


class TestDrainResults:
    def test_empty_queue_returns_empty_list(self, ctrl):
        assert ctrl.drain_results() == []

    def test_drains_all_items(self, ctrl):
        dummy = (np.zeros((4, 100)), np.array([1.0, 2.0, 3.0, 4.0]), 0.0)
        ctrl.result_q.put(dummy)
        ctrl.result_q.put(dummy)
        results = ctrl.drain_results()
        assert len(results) == 2

    def test_queue_empty_after_drain(self, ctrl):
        ctrl.result_q.put((None, None, 0.0))
        ctrl.drain_results()
        assert ctrl.drain_results() == []


class TestStopWhenNotStarted:
    def test_stop_does_not_crash(self, ctrl):
        ctrl.stop()

    def test_stop_sets_inactive(self, ctrl):
        ctrl.stop()
        assert ctrl.active is False

    def test_stop_nulls_file_and_writer(self, ctrl):
        ctrl.stop()
        assert ctrl.wavelet_file is None
        assert ctrl.wavelet_writer is None

    def test_stop_nulls_thread(self, ctrl):
        ctrl.stop()
        assert ctrl.wavelet_thread is None


class TestUpdatePlot:
    def test_update_plot_without_window_does_not_crash(self, ctrl):
        ctrl.update_plot()

    def test_update_plot_when_inactive_does_not_update(self, ctrl, qtbot):
        from src.wavelet_window import WaveletWindow

        win = WaveletWindow()
        qtbot.addWidget(win)
        ctrl.wavelet_window = win
        ctrl.active = False

        dummy_coeffs = np.zeros((4, 10))
        ctrl.result_q.put((dummy_coeffs, np.arange(4, dtype=float), 0.0))
        ctrl.update_plot()
        # Scalogram should NOT be updated since inactive
        assert win.current_coeffs is None

    def test_update_plot_uses_last_result_only(self, ctrl, qtbot):
        from src.wavelet_window import WaveletWindow

        win = WaveletWindow()
        qtbot.addWidget(win)
        ctrl.wavelet_window = win
        ctrl.active = True

        first = np.ones((4, 10)) * 1.0
        last = np.ones((4, 10)) * 2.0
        ctrl.result_q.put((first, np.arange(4, dtype=float), 0.0))
        ctrl.result_q.put((last, np.arange(4, dtype=float), 1.0))
        ctrl.update_plot()

        # Only the final result should be rendered
        assert ctrl.result_q.empty()


class TestWaveletThread:
    def test_computes_cwt_and_posts(self, tmp_path):
        from src.threads import WaveletThread

        out = tmp_path / "wav.txt"
        f = open(out, "w", newline="")
        writer = csv.writer(f, delimiter=" ")
        job_q = queue.Queue()
        result_q = queue.Queue()
        lock = threading.Lock()

        data = list(np.sin(np.linspace(0, 4 * np.pi, 100)).astype(float))
        t = WaveletThread(
            ch_idx=0,
            wavelet_name="morl",
            scales={"max_scale": 8, "num_scales": 4},
            job_q=job_q,
            result_q=result_q,
            wavelet_file=f,
            wavelet_writer=writer,
            lock=lock,
        )
        t.start()
        job_q.put((data, 2.0))
        coeffs, scales, ts = result_q.get(timeout=5.0)
        t.stop()
        t.join(timeout=1.0)
        f.close()

        assert coeffs is not None
        assert scales is not None
        assert coeffs.shape[0] == 4  # num_scales
        assert coeffs.shape[1] == len(data)
        assert ts == pytest.approx(2.0)

    def test_short_data_is_skipped(self, tmp_path):
        """A window of only 1 sample must be silently discarded."""
        from src.threads import WaveletThread

        out = tmp_path / "wav_short.txt"
        f = open(out, "w", newline="")
        writer = csv.writer(f, delimiter=" ")
        job_q = queue.Queue()
        result_q = queue.Queue()
        lock = threading.Lock()

        t = WaveletThread(
            ch_idx=0,
            wavelet_name="morl",
            scales={"max_scale": 8, "num_scales": 4},
            job_q=job_q,
            result_q=result_q,
            wavelet_file=f,
            wavelet_writer=writer,
            lock=lock,
        )
        t.start()
        job_q.put(([1.0], 0.0))
        t.stop()
        t.join(timeout=1.0)
        f.close()

        assert result_q.empty()

    def test_writes_energy_to_file(self, tmp_path):
        from src.threads import WaveletThread

        out = tmp_path / "wav_file.txt"
        f = open(out, "w", newline="")
        writer = csv.writer(f, delimiter=" ")
        job_q = queue.Queue()
        result_q = queue.Queue()
        lock = threading.Lock()

        data = list(np.sin(np.linspace(0, 2 * np.pi, 50)).astype(float))
        t = WaveletThread(
            ch_idx=0,
            wavelet_name="morl",
            scales={"max_scale": 4, "num_scales": 4},
            job_q=job_q,
            result_q=result_q,
            wavelet_file=f,
            wavelet_writer=writer,
            lock=lock,
        )
        t.start()
        job_q.put((data, 0.0))
        result_q.get(timeout=5.0)
        t.stop()
        t.join(timeout=1.0)
        f.flush()
        f.close()

        lines = open(out).readlines()
        assert len(lines) == 1
        parts = lines[0].strip().split()
        assert len(parts) == 2
        energy = float(parts[1])
        assert energy > 0.0

    def test_result_timestamp_matches_job(self, tmp_path):
        from src.threads import WaveletThread

        out = tmp_path / "wav_ts.txt"
        f = open(out, "w", newline="")
        writer = csv.writer(f, delimiter=" ")
        job_q = queue.Queue()
        result_q = queue.Queue()
        lock = threading.Lock()

        data = list(np.sin(np.linspace(0, 2 * np.pi, 50)).astype(float))
        t = WaveletThread(
            ch_idx=0,
            wavelet_name="morl",
            scales={"max_scale": 4, "num_scales": 4},
            job_q=job_q,
            result_q=result_q,
            wavelet_file=f,
            wavelet_writer=writer,
            lock=lock,
        )
        t.start()
        job_q.put((data, 77.0))
        _coeffs, _scales, ts = result_q.get(timeout=5.0)
        t.stop()
        t.join(timeout=1.0)
        f.close()

        assert ts == pytest.approx(77.0)
