import csv
import queue
import threading

import numpy as np
import pytest

from src.entropy import EntropyController


@pytest.fixture
def ctrl(qtbot, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    from PyQt5.QtWidgets import QWidget

    parent = QWidget()
    qtbot.addWidget(parent)
    return EntropyController(parent)


class TestDrainResults:
    def test_empty_queue_returns_empty_list(self, ctrl):
        assert ctrl.drain_results() == []

    def test_drains_all_items(self, ctrl):
        ctrl.result_q.put((0.5, 1.0))
        ctrl.result_q.put((0.3, 2.0))
        results = ctrl.drain_results()
        assert len(results) == 2
        assert results[0] == (0.5, 1.0)
        assert results[1] == (0.3, 2.0)

    def test_queue_empty_after_drain(self, ctrl):
        ctrl.result_q.put((0.1, 0.0))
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
        assert ctrl.entropy_file is None
        assert ctrl.entropy_writer is None

    def test_stop_nulls_thread(self, ctrl):
        ctrl.stop()
        assert ctrl.entropy_thread is None


class TestEntropyThread:
    def test_computes_sample_entropy_and_posts(self, tmp_path):
        from src.threads import EntropyThread

        out = tmp_path / "ent.txt"
        f = open(out, "w", newline="")
        writer = csv.writer(f, delimiter=" ")
        job_q = queue.Queue()
        result_q = queue.Queue()
        lock = threading.Lock()

        data = list(np.sin(np.linspace(0, 4 * np.pi, 60)).astype(float))
        t = EntropyThread(
            ch_idx=0,
            method=0,
            sample_entropy_params={"m": 2, "r": 0.2},
            job_q=job_q,
            result_q=result_q,
            entropy_file=f,
            entropy_writer=writer,
            lock=lock,
        )
        t.start()
        job_q.put((data, 1.5))
        ent, ts = result_q.get(timeout=5.0)
        t.stop()
        t.join(timeout=1.0)
        f.close()

        assert ent >= 0.0
        assert ts == pytest.approx(1.5)

    def test_constant_signal_yields_zero(self, tmp_path):
        from src.threads import EntropyThread

        out = tmp_path / "const.txt"
        f = open(out, "w", newline="")
        writer = csv.writer(f, delimiter=" ")
        job_q = queue.Queue()
        result_q = queue.Queue()
        lock = threading.Lock()

        t = EntropyThread(
            ch_idx=0,
            method=0,
            sample_entropy_params={"m": 2, "r": 0.2},
            job_q=job_q,
            result_q=result_q,
            entropy_file=f,
            entropy_writer=writer,
            lock=lock,
        )
        t.start()
        job_q.put(([42.0] * 50, 0.0))
        ent, _ = result_q.get(timeout=5.0)
        t.stop()
        t.join(timeout=1.0)
        f.close()

        assert ent == pytest.approx(0.0)

    def test_spectral_entropy_mode_returns_zero(self, tmp_path):
        """method=1 (spectral entropy) is not yet implemented; result must be 0.0."""
        from src.threads import EntropyThread

        out = tmp_path / "specent.txt"
        f = open(out, "w", newline="")
        writer = csv.writer(f, delimiter=" ")
        job_q = queue.Queue()
        result_q = queue.Queue()
        lock = threading.Lock()

        t = EntropyThread(
            ch_idx=0,
            method=1,
            sample_entropy_params={},
            job_q=job_q,
            result_q=result_q,
            entropy_file=f,
            entropy_writer=writer,
            lock=lock,
        )
        t.start()
        job_q.put((list(range(50)), 0.0))
        ent, _ = result_q.get(timeout=2.0)
        t.stop()
        t.join(timeout=1.0)
        f.close()

        assert ent == pytest.approx(0.0)

    def test_writes_result_to_file(self, tmp_path):
        from src.threads import EntropyThread

        out = tmp_path / "ent_file.txt"
        f = open(out, "w", newline="")
        writer = csv.writer(f, delimiter=" ")
        job_q = queue.Queue()
        result_q = queue.Queue()
        lock = threading.Lock()

        data = list(np.arange(50, dtype=float))
        t = EntropyThread(
            ch_idx=0,
            method=0,
            sample_entropy_params={"m": 2, "r": 0.2},
            job_q=job_q,
            result_q=result_q,
            entropy_file=f,
            entropy_writer=writer,
            lock=lock,
        )
        t.start()
        job_q.put((data, 2.0))
        result_q.get(timeout=5.0)
        t.stop()
        t.join(timeout=1.0)
        f.flush()
        f.close()

        lines = open(out).readlines()
        assert len(lines) == 1
        parts = lines[0].strip().split()
        assert len(parts) == 2
        # first col is timestamp, second is entropy
        assert float(parts[0]) == pytest.approx(2.0)
        assert float(parts[1]) >= 0.0

    def test_result_timestamp_matches_job(self, tmp_path):
        from src.threads import EntropyThread

        out = tmp_path / "ts.txt"
        f = open(out, "w", newline="")
        writer = csv.writer(f, delimiter=" ")
        job_q = queue.Queue()
        result_q = queue.Queue()
        lock = threading.Lock()

        data = list(np.random.default_rng(0).standard_normal(50))
        t = EntropyThread(
            ch_idx=0,
            method=0,
            sample_entropy_params={"m": 2, "r": 0.2},
            job_q=job_q,
            result_q=result_q,
            entropy_file=f,
            entropy_writer=writer,
            lock=lock,
        )
        t.start()
        job_q.put((data, 99.0))
        _ent, ts = result_q.get(timeout=5.0)
        t.stop()
        t.join(timeout=1.0)
        f.close()

        assert ts == pytest.approx(99.0)
