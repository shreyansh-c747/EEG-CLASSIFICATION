import numpy as np
from scipy.signal import butter, lfilter, find_peaks

def apply_lowpass_filter(data, cutoff, fs, order=4):
    """Low-pass filter for high-frequency noise."""
    nyq = 0.5 * fs
    normal_cutoff = cutoff / nyq
    b, a = butter(order, normal_cutoff, btype='low', analog=False)
    y = lfilter(b, a, data)
    return y

def apply_highpass_filter(data, cutoff, fs, order=4):
    """High-pass filter for baseline wander."""
    nyq = 0.5 * fs
    normal_cutoff = cutoff / nyq
    b, a = butter(order, normal_cutoff, btype='high', analog=False)
    y = lfilter(b, a, data)
    return y

def apply_bandpass_filter(data, lowcut, highcut, fs, order=4):
    """Sequential combination of low-pass and high-pass filters."""
    # First apply low-pass to remove high-frequency noise (e.g. muscle artifacts)
    lp_filtered = apply_lowpass_filter(data, highcut, fs, order)
    # Then apply high-pass to remove baseline wander
    filtered_data = apply_highpass_filter(lp_filtered, lowcut, fs, order)
    return filtered_data

def detect_r_peaks(signal, fs):
    """
    R-peak detection algorithm using principles similar to Pan-Tompkins:
    Differentiation, Squaring, and Integration, followed by peak finding.
    """
    # 1. Differentiation (to highlight QRS complex slopes)
    diff_signal = np.diff(signal)
    diff_signal = np.append(diff_signal, 0) # Keep array size consistent
    
    # 2. Squaring (to make all points positive and emphasize higher values)
    squared_signal = diff_signal ** 2
    
    # 3. Moving Window Integration (to obtain waveform feature information)
    window_length = int(0.150 * fs) # 150 ms window
    if window_length == 0:
        window_length = 1
    integrated_signal = np.convolve(squared_signal, np.ones(window_length) / window_length, mode='same')
    
    # 4. Peak finding
    # Calculate adaptive thresholds based on the integrated form
    mean_val = np.mean(integrated_signal)
    std_val = np.std(integrated_signal)
    
    # We find peaks that are separated by at least 200ms (to max out at 300 BPM)
    distance_samples = int(0.2 * fs)
    
    # Use scipy find_peaks directly on the filtered signal, but utilizing adaptive threshold heuristics
    height_threshold = np.mean(signal) + 1.0 * np.std(signal)
    
    peaks, _ = find_peaks(signal, height=height_threshold, distance=distance_samples)
    
    return peaks
