import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
from dsp_utils import apply_bandpass_filter, detect_r_peaks

try:
    from scipy.datasets import electrocardiogram
except ImportError:
    from scipy.misc import electrocardiogram

st.set_page_config(page_title="ECG DSP Analyzer", page_icon="🫀", layout="wide")

st.title("🫀 ECG Signal Processing Web App")
st.markdown("Analyze ECG signals using core digital signal processing techniques like discrete-time filters and feature extraction.")

# --- Sidebar Controls ---
st.sidebar.header("Data Input")
data_source = st.sidebar.radio("Choose Data Source", ["Built-in Dataset", "Upload CSV"])

fs = 360 # Default sampling rate for scipy ECG dataset

if data_source == "Upload CSV":
    uploaded_file = st.sidebar.file_uploader("Upload an ECG CSV file (1 column containing signal values)", type=["csv"])
    if uploaded_file is not None:
        try:
            df = pd.read_csv(uploaded_file, header=None)
            raw_signal = df.iloc[:, 0].dropna().values
            fs_input = st.sidebar.number_input("Sampling Rate (Hz)", min_value=1, value=360, step=1)
            fs = fs_input
        except Exception as e:
            st.error(f"Error reading CSV: {e}")
            st.stop()
    else:
        st.info("Please upload a CSV file to begin, or switch to the Built-in Dataset.")
        st.stop()
else:
    # Use scipy's built-in electrocardiogram signal
    full_signal = electrocardiogram()
    fs = 360
    # Provide a slider to select which 10-second window to view
    max_start = int(len(full_signal)/fs) - 10
    start_time = st.sidebar.slider("Select Window Start Time (s)", min_value=0, max_value=max_start, value=15)
    
    start_idx = start_time * fs
    end_idx = (start_time + 10) * fs
    raw_signal = full_signal[start_idx:end_idx]

st.sidebar.header("DSP Filter Options")
st.sidebar.markdown("Configure discrete-time High-Pass (removes baseline wander) and Low-Pass (removes high-frequency noise) filters.")

lowcut = st.sidebar.slider("High-Pass Cutoff (Hz)", min_value=0.1, max_value=5.0, value=0.5, step=0.1)
highcut = st.sidebar.slider("Low-Pass Cutoff (Hz)", min_value=10.0, max_value=100.0, value=40.0, step=1.0)
filter_order = st.sidebar.slider("Filter Order", min_value=1, max_value=8, value=4)

# --- Processing Pipeline ---
with st.spinner("Applying digital filters..."):
    filtered_signal = apply_bandpass_filter(raw_signal, lowcut, highcut, fs, order=filter_order)
    r_peaks = detect_r_peaks(filtered_signal, fs)

# --- Feature Extraction / Metrics ---
time_axis = np.arange(len(raw_signal)) / fs
num_beats = len(r_peaks)

# Calculate Heart Rate (BPM)
duration_mins = len(raw_signal) / fs / 60.0
bpm = int(num_beats / duration_mins) if duration_mins > 0 else 0

st.sidebar.markdown("---")
st.sidebar.success("Signal Processed Successfully!")

# Display metrics
st.subheader("Physiological Metrics")
col1, col2, col3 = st.columns(3)
with col1:
    st.metric("Sampling Rate", f"{fs} Hz")
with col2:
    st.metric("Detected R-Peaks", f"{num_beats} peaks")
with col3:
    st.metric("Estimated Heart Rate", f"{bpm} BPM")

st.markdown("---")
st.subheader("Interactive Signal Visualization")

tab1, tab2 = st.tabs(["Processed Signal & Peaks", "Raw vs. Filtered Signal"])

with tab1:
    fig1 = go.Figure()
    fig1.add_trace(go.Scatter(x=time_axis, y=filtered_signal, mode='lines', 
                              name='Filtered Signal', line=dict(color='#00FF7F', width=1.5)))
    
    if len(r_peaks) > 0:
        fig1.add_trace(go.Scatter(x=time_axis[r_peaks], y=filtered_signal[r_peaks], mode='markers', 
                                  name='Detected R-Peaks', 
                                  marker=dict(color='red', size=10, symbol='cross', line=dict(width=1, color='darkred'))))
        
    fig1.update_layout(title="Band-pass Filtered ECG Signal Identifying R-Peaks", 
                       xaxis_title="Time (seconds)", yaxis_title="Amplitude (mV)", 
                       template="plotly_dark", height=500, hovermode="x unified")
    st.plotly_chart(fig1, use_container_width=True)

with tab2:
    fig2 = go.Figure()
    fig2.add_trace(go.Scatter(x=time_axis, y=raw_signal, mode='lines', 
                              name='Raw Noisy Signal', line=dict(color='rgba(255, 255, 255, 0.3)', width=1)))
    fig2.add_trace(go.Scatter(x=time_axis, y=filtered_signal, mode='lines', 
                              name='Filtered Signal', line=dict(color='#00FF7F', width=2)))
    
    fig2.update_layout(title="Noise Suppression: Raw vs Filtered Benchmark", 
                       xaxis_title="Time (seconds)", yaxis_title="Amplitude (mV)", 
                       template="plotly_dark", height=500, hovermode="x unified")
    st.plotly_chart(fig2, use_container_width=True)

st.markdown("""
### DSP Pipeline Summary:
1. **Raw ECG Capture**: Signal loaded directly mapping time series data points.
2. **Band-pass Filtering**:
   - `High-Pass Filter`: Suppresses extremely low-frequency noise (like breathing variations/baseline wander).
   - `Low-Pass Filter`: Cuts out 50/60 Hz power-line interference and high-frequency muscle artifact chatter.
3. **Peak Detection**: Algorithms threshold the integrated and squared derivative of the filtered data to robustly locate localized QRS complexes, which corresponds directly to the heart's ventricular depolarization.
""")
