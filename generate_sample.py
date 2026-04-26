import numpy as np
import pandas as pd
import os

def generate_eeg_data(duration=30, fs=256, dominant_state='Relaxed'):
    """
    Generates synthetic EEG data with mixed frequencies.
    dominant_state: 'Relaxed' (Alpha), 'Alert' (Beta), 'Drowsy' (Theta), 'Sleep' (Delta)
    """
    t = np.linspace(0, duration, int(fs * duration), endpoint=False)
    
    # Base noise
    signal = np.random.normal(0, 0.5, size=len(t))
    
    # Frequency bands
    delta = 2 * np.sin(2 * np.pi * 2 * t)      # 2 Hz
    theta = 1.5 * np.sin(2 * np.pi * 6 * t)    # 6 Hz
    alpha = 1.5 * np.sin(2 * np.pi * 10 * t)   # 10 Hz
    beta = 1.0 * np.sin(2 * np.pi * 20 * t)    # 20 Hz
    
    # Mix based on state
    if dominant_state == 'Relaxed':
        signal += delta*0.2 + theta*0.3 + alpha*2.0 + beta*0.5
    elif dominant_state == 'Alert':
        signal += delta*0.1 + theta*0.2 + alpha*0.5 + beta*2.5
    elif dominant_state == 'Drowsy':
        signal += delta*0.5 + theta*2.0 + alpha*0.5 + beta*0.2
    elif dominant_state == 'Sleep':
        signal += delta*2.5 + theta*0.5 + alpha*0.2 + beta*0.1
    
    # Add DC offset and 50Hz powerline noise (to be filtered out)
    dc_offset = 5.0
    powerline = 1.5 * np.sin(2 * np.pi * 50 * t)
    
    signal += dc_offset + powerline
    
    return pd.DataFrame({'EEG_Voltage': signal})

if __name__ == "__main__":
    df = generate_eeg_data(dominant_state='Relaxed')
    output_path = os.path.join(os.path.dirname(__file__), 'sample_eeg.csv')
    df.to_csv(output_path, index=False, header=False)
    print(f"Generated sample EEG data to {output_path}")
