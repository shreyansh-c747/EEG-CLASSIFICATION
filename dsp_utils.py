import numpy as np
import pandas as pd
from scipy.signal import butter, filtfilt
from scipy.integrate import simpson

def load_data(file_path):
    """
    Loads EEG data from a CSV or Excel file.
    Assumes the file contains a single column of time-series voltage data.
    """
    try:
        # Check if the file is an excel file by its name attribute or string path
        file_name = file_path.name.lower() if hasattr(file_path, 'name') else str(file_path).lower()
        
        if file_name.endswith('.xlsx') or file_name.endswith('.xls'):
            df = pd.read_excel(file_path, header=None)
        else:
            # Read the CSV without a header initially
            df = pd.read_csv(file_path, header=None)
            
        # Convert first column to numeric, dropping NaNs
        signal = pd.to_numeric(df.iloc[:, 0], errors='coerce').dropna().values
        return signal
    except Exception as e:
        raise ValueError(f"Error loading data: {e}")

def preprocess_signal(signal, fs, lowcut=0.5, highcut=30.0, order=4):
    """
    Preprocesses the raw EEG signal by removing the DC offset and applying a Bandpass filter.
    
    ECE Theory (Viva Context):
    1. DC Offset Removal: The raw signal often contains a constant baseline voltage (DC offset) 
       which dominates the 0 Hz frequency. Removing the mean centers the signal around zero.
    2. Bandpass Filtering: We use a Butterworth filter because it provides a maximally flat 
       frequency response in the passband, ensuring we don't distort the EEG frequencies of interest.
       The filter removes noise below 0.5 Hz (like breathing artifacts/baseline wander) and 
       above 30 Hz (like 50/60 Hz powerline interference and high-frequency muscle noise).
    """
    # Calculate power before filtering (Signal Quality Metric)
    power_before = np.mean(signal**2)
    
    # 1. Remove DC Offset (0 Hz component)
    signal_no_dc = signal - np.mean(signal)
    
    # 2. Bandpass Filter
    nyquist = 0.5 * fs
    low = lowcut / nyquist
    high = highcut / nyquist
    
    # Design Butterworth filter
    b, a = butter(order, [low, high], btype='band')
    
    # Apply filter with zero-phase distortion (forward and backward filtering)
    filtered_signal = filtfilt(b, a, signal_no_dc)
    
    # Calculate power after filtering
    power_after = np.mean(filtered_signal**2)
    
    return filtered_signal, power_before, power_after

def compute_fft(signal, fs, use_window=True):
    """
    Computes the Fast Fourier Transform (FFT) of the signal.
    
    ECE Theory (Viva Context):
    1. FFT: Converts the signal from the time domain to the frequency domain, allowing us 
       to analyze the spectral content (frequencies present in the signal).
    2. Windowing (Hamming): When taking the FFT of a finite-length signal, the edges can 
       cause abrupt discontinuities. This leads to "spectral leakage," where energy from one 
       frequency bleeds into others. Applying a Hamming window tapers the edges to zero, 
       reducing spectral leakage and improving frequency resolution.
    """
    N = len(signal)
    
    # Apply Hamming window
    if use_window:
        window = np.hamming(N)
        signal = signal * window
        
    # Compute the one-dimensional n-point discrete Fourier Transform for real input
    fft_vals = np.fft.rfft(signal)
    
    # Compute the frequencies associated with the FFT values
    freqs = np.fft.rfftfreq(N, 1/fs)
    
    # Get magnitude spectrum (absolute value of complex FFT output)
    # Normalize by N to get true amplitude
    magnitudes = np.abs(fft_vals) / N
    
    # If windowing was used, we need to compensate for the power lost due to the window
    if use_window:
        # Hamming window coherent gain is 0.54, amplitude compensation
        magnitudes = magnitudes / 0.54
        
    return freqs, magnitudes

def extract_band_power(freqs, magnitudes):
    """
    Computes the absolute and normalized power in standard EEG frequency bands.
    
    ECE Theory (Viva Context):
    Power is calculated by integrating the magnitude squared (Power Spectral Density) 
    over the specific frequency bands using numerical integration (Simpson's rule).
    Normalizing the power gives the percentage contribution of each band, making 
    the classification robust against overall signal amplitude variations.
    """
    # Define EEG bands (in Hz)
    bands = {
        'Delta': (0.5, 4),
        'Theta': (4, 8),
        'Alpha': (8, 13),
        'Beta': (13, 30)
    }
    
    band_powers = {}
    
    # Calculate absolute power for each band
    for band_name, (low, high) in bands.items():
        # Find indices corresponding to the frequency band
        idx_band = np.logical_and(freqs >= low, freqs <= high)
        
        # Integrate the power (magnitude squared) using Simpson's rule
        if np.any(idx_band):
            # We use magnitude squared to represent power
            power = simpson(magnitudes[idx_band]**2, x=freqs[idx_band])
        else:
            power = 0.0
            
        band_powers[band_name] = power
        
    # Normalize powers (Percentage contribution)
    total_power = sum(band_powers.values())
    normalized_powers = {}
    
    if total_power > 0:
        for band, power in band_powers.items():
            normalized_powers[band] = (power / total_power) * 100
    else:
        for band in bands.keys():
            normalized_powers[band] = 0.0
            
    return band_powers, normalized_powers

def classify_signal(normalized_powers):
    """
    Classifies the brain state based on the dominant frequency band.
    """
    if not normalized_powers or sum(normalized_powers.values()) == 0:
        return "Unknown", "None"
        
    # Find the band with the highest normalized power
    dominant_band = max(normalized_powers, key=normalized_powers.get)
    
    # Classification logic
    state_mapping = {
        'Alpha': 'RELAXED',
        'Beta': 'ALERT',
        'Theta': 'DROWSY',
        'Delta': 'SLEEP'
    }
    
    brain_state = state_mapping.get(dominant_band, "Unknown")
    
    return brain_state, dominant_band

def sliding_window_analysis(signal, fs, window_sec=2.0, overlap_sec=1.0):
    """
    Performs Short-Time Fourier Transform (STFT) equivalent analysis by sliding 
    a window across the signal and computing band powers over time.
    """
    window_samples = int(window_sec * fs)
    step_samples = int((window_sec - overlap_sec) * fs)
    
    if step_samples <= 0:
        step_samples = 1 # Prevent infinite loop
        
    num_windows = (len(signal) - window_samples) // step_samples + 1
    
    time_points = []
    trend_data = {'Delta': [], 'Theta': [], 'Alpha': [], 'Beta': []}
    states = []
    
    for i in range(num_windows):
        start_idx = i * step_samples
        end_idx = start_idx + window_samples
        
        windowed_signal = signal[start_idx:end_idx]
        
        # Preprocess window
        filtered_sig, _, _ = preprocess_signal(windowed_signal, fs)
        
        # FFT and Power
        freqs, mags = compute_fft(filtered_sig, fs, use_window=True)
        _, norm_powers = extract_band_power(freqs, mags)
        
        # Classify
        state, _ = classify_signal(norm_powers)
        
        # Midpoint of the window in seconds
        t_mid = (start_idx + window_samples/2) / fs
        time_points.append(t_mid)
        states.append(state)
        
        for band in trend_data.keys():
            trend_data[band].append(norm_powers.get(band, 0))
            
    return time_points, trend_data, states
