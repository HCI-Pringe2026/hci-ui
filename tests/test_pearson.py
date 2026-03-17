import time
import numpy as np
from pylsl import StreamInfo, StreamOutlet

def main():
    info = StreamInfo("TestPearson", "EEG", 20, 500, "float32", "pearson_test")
    outlet = StreamOutlet(info)

    print("Pearson test generator")    
    print("Press Ctrl+C to stop...")

    frequency = 10  
    amplitude = 100  
    sampling_rate = 500  
    phase = 0
    np.random.seed(42)  

    try:
        while True:
            phase += 2 * np.pi * frequency / sampling_rate
            if phase > 2 * np.pi:
                phase -= 2 * np.pi
            
            base_signal = amplitude * np.sin(phase)
            
            noise = np.random.normal(0, amplitude * 0.3) 
            sample = np.zeros(20, dtype=np.float32)
            sample[0] = base_signal                   
            sample[1] = base_signal                    
            sample[2] = -base_signal                    
            sample[3] = np.random.normal(0, amplitude) 
            sample[4] = base_signal + noise            
            
            outlet.push_sample(sample)
            time.sleep(1.0 / sampling_rate)

    except KeyboardInterrupt:
        print("\nГенератор остановлен")

if __name__ == "__main__":
    main()