import time
import numpy as np
from pylsl import StreamInfo, StreamOutlet

def main():
    info = StreamInfo("EntropyTest", "EEG", 20, 500, "float32", "entropy_test")
    outlet = StreamOutlet(info)

    print("Entropy test generator")    
    print("Press Ctrl+C to stop...")

    frequency = 10  # Hz
    amplitude = 100
    sampling_rate = 500
    phase = 0
    t = 0
    np.random.seed(42)

    try:
        while True:
            phase += 2 * np.pi * frequency / sampling_rate
            if phase > 2 * np.pi:
                phase -= 2 * np.pi
            
            t += 1 / sampling_rate
                      
            sine_wave = amplitude * np.sin(phase)
            
            noise = np.random.normal(0, amplitude)
                       
            periodic_noisy = amplitude * np.sin(phase * 2) + np.random.normal(0, amplitude * 0.3)
                        
            constant = amplitude
            
            sample = np.zeros(20, dtype=np.float32)
            sample[0] = sine_wave
            sample[1] = noise
            sample[2] = periodic_noisy
            sample[3] = constant
            
            outlet.push_sample(sample)
            time.sleep(1.0 / sampling_rate)

    except KeyboardInterrupt:
        print("\nГенератор остановлен")

if __name__ == "__main__":
    main()
