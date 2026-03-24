import time

import numpy as np
from pylsl import StreamInfo, StreamOutlet


def _pink_noise_step(state: dict, n: int = 16) -> float:
    """One sample of pink (1/f) noise via the Voss-McCartney algorithm."""
    idx = state["idx"]
    running = state["running"]
    diff = idx ^ (idx - 1) if idx > 0 else (1 << n) - 1
    for bit in range(n):
        if diff & (1 << bit):
            running[bit] = np.random.randn()
    state["idx"] = (idx + 1) % (1 << n)
    return float(np.sum(running))


def _make_pink_state(n: int = 16) -> dict:
    return {"idx": 0, "running": np.zeros(n)}


def main():
    info = StreamInfo("OscillatorStream", "EEG", 20, 500, "float32", "oscillator123")
    outlet = StreamOutlet(info)

    print("Streaming started.")
    print("  ch 0 : semi-realistic EEG (delta + theta + alpha + beta + pink noise)")
    print("  ch 1 : 20 Hz sine  (100 µV)")
    print("  ch 2 : 40 Hz sine  (100 µV, gamma)")
    print("  ch 3 : 100 Hz sine (100 µV)")
    print("  ch 4-19 : zeros")
    print("Press Ctrl+C to stop...")

    sampling_rate = 500  # Hz
    dt = 1.0 / sampling_rate
    t = 0.0

    pink_state = _make_pink_state()

    # Amplitudes in microvolts
    alpha_amp = 30.0  # 10 Hz  - dominant alpha
    beta_amp = 10.0  # 20 Hz  - beta
    theta_amp = 15.0  # 6 Hz   - theta
    delta_amp = 20.0  # 2 Hz   - delta
    noise_amp = 5.0  # pink background noise

    try:
        while True:
            sample = np.zeros(20, dtype=np.float32)

            # Channel 0: semi-realistic EEG
            alpha = alpha_amp * np.sin(2 * np.pi * 10.0 * t)
            beta = beta_amp * np.sin(2 * np.pi * 20.0 * t)
            theta = theta_amp * np.sin(2 * np.pi * 6.0 * t)
            delta = delta_amp * np.sin(2 * np.pi * 2.0 * t)
            pink = noise_amp * _pink_noise_step(pink_state)
            sample[0] = alpha + beta + theta + delta + pink

            # Channel 1: 20 Hz
            sample[1] = 100.0 * np.sin(2 * np.pi * 20.0 * t)

            # Channel 2: 40 Hz
            sample[2] = 100.0 * np.sin(2 * np.pi * 40.0 * t)

            # Channel 3: 100 Hz
            sample[3] = 100.0 * np.sin(2 * np.pi * 100.0 * t)

            # Channels 4-19 stay zero

            outlet.push_sample(sample)
            t += dt
            time.sleep(dt)

    except KeyboardInterrupt:
        print("\nStreaming stopped.")


if __name__ == "__main__":
    main()
