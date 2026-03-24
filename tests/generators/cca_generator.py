"""CCA test generator.

Streams two groups of correlated channels so that CCA can be verified
against a known cross-correlation structure.

  Channels 0-2  (group X): three correlated sine signals + noise
  Channels 3-5  (group Y): linear mixtures of group X + noise
  Channels 6-19 : zeros
"""

import time

import numpy as np
from pylsl import StreamInfo, StreamOutlet


def main():
    info = StreamInfo("CCATest", "EEG", 20, 500, "float32", "cca_test_gen")
    outlet = StreamOutlet(info)

    print("CCA test generator running.")
    print("  ch 0-2 : correlated base signals (group X)")
    print("  ch 3-5 : linear mixtures of X + noise (group Y)")
    print("  ch 6-19: zeros")
    print("Press Ctrl+C to stop...")

    fs = 500
    dt = 1.0 / fs
    t = 0.0
    rng = np.random.default_rng(0)

    # Fixed mixing matrix so canonical correlations are high but < 1
    M = np.array([[1.0, 0.2, 0.1], [0.1, 1.0, 0.3], [0.2, 0.1, 1.0]])
    noise_amp = 10.0

    try:
        while True:
            # Base signals
            x0 = 100.0 * np.sin(2 * np.pi * 5.0 * t)
            x1 = 80.0 * np.sin(2 * np.pi * 10.0 * t)
            x2 = 60.0 * np.sin(2 * np.pi * 20.0 * t)
            base = np.array([x0, x1, x2])

            y = M @ base + noise_amp * rng.standard_normal(3)

            sample = np.zeros(20, dtype=np.float32)
            sample[0:3] = base.astype(np.float32)
            sample[3:6] = y.astype(np.float32)

            outlet.push_sample(sample)
            t += dt
            time.sleep(dt)

    except KeyboardInterrupt:
        print("\nGenerator stopped.")


if __name__ == "__main__":
    main()
