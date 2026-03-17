import time
import numpy as np
from pylsl import StreamInfo, StreamOutlet

def main():
    info = StreamInfo("WaveletTest", "EEG", 20, 500, "float32", "wavelet_test")
    outlet = StreamOutlet(info)

    print("Test wavelet generator")    
    print("Press Ctrl+C to stop...")

    sampling_rate = 500
    t = 0
    pulse_counter = 0

    try:
        while True:
            t += 1/sampling_rate
            
            sine_10 = 100 * np.sin(2 * np.pi * 10 * t)
            
            noise = 100 * np.random.randn()
            
            if int(t * 10) % 20 == 0:   
                pulse = 500
            else:
                pulse = 0
           
            mixed = 70 * (np.sin(2 * np.pi * 5 * t) + 0.5 * np.sin(2 * np.pi * 20 * t))

            sample = np.zeros(20, dtype=np.float32)
            sample[0] = sine_10
            sample[1] = noise
            sample[2] = pulse
            sample[3] = mixed

            outlet.push_sample(sample)
            time.sleep(1.0 / sampling_rate)

    except KeyboardInterrupt:
        print("\nGenerator stopped")

if __name__ == "__main__":
    main()
