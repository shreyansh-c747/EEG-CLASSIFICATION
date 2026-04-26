import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import os

from dsp_utils import (
    load_data, preprocess_signal, compute_fft, 
    extract_band_power, classify_signal, sliding_window_analysis
)

st.set_page_config(page_title="EEG Signal Classifier", page_icon="🧠", layout="wide")

st.title("🧠 EEG Signal Classification")
st.markdown("""
This application analyzes EEG (brain wave) signals using core **Digital Signal Processing (DSP)** techniques. 
It filters the data, applies Fast Fourier Transform (FFT) with windowing, and classifies the user's brain state based on standard frequency bands.
""")

# --- Sidebar Configuration ---
st.sidebar.header("⚙️ Configuration")

data_source = st.sidebar.radio("Data Source", ["Use Synthetic Data (Default)", "Upload Data"])

# Default values
fs = 256
signal = None

if data_source == "Upload Data":
    uploaded_file = st.sidebar.file_uploader("Upload EEG CSV/Excel file (1 column of voltage data)", type=["csv", "xlsx", "xls"])
    if uploaded_file is not None:
        signal = load_data(uploaded_file)
        fs = st.sidebar.number_input("Sampling Frequency (Hz)", min_value=1, value=256, step=1)
    else:
        st.info("Please upload a CSV or Excel file or switch to Synthetic Data.")
        st.stop()
else:
    # Use synthetic data
    sample_path = os.path.join(os.path.dirname(__file__), 'sample_eeg.csv')
    if not os.path.exists(sample_path):
        st.error("Sample data not found. Please generate it using generate_sample.py")
        st.stop()
    signal = load_data(sample_path)
    fs = 256
    st.sidebar.info("Using built-in sample data (Mixed frequencies, Alpha dominant).")

st.sidebar.markdown("---")
view_mode = st.sidebar.radio("Analysis Mode", ["Full Signal View", "Sliding Window View"])

# Filter settings
lowcut = 0.5
highcut = 30.0

# --- Process Signal ---
# 1. Preprocess (Bandpass filter & DC removal)
filtered_sig, power_before, power_after = preprocess_signal(signal, fs, lowcut, highcut)

# Calculate naive SNR metric (Signal Power / Out-of-band Noise Power removed)
noise_removed = power_before - power_after
snr_db = 10 * np.log10(power_after / noise_removed) if noise_removed > 0 else 0

if view_mode == "Full Signal View":
    # 2. Compute FFT
    freqs, mags = compute_fft(filtered_sig, fs, use_window=True)
    
    # 3. Extract Band Powers
    abs_powers, norm_powers = extract_band_power(freqs, mags)
    
    # 4. Classify State
    state, dominant_band = classify_signal(norm_powers)
    
    # --- UI Display ---
    st.markdown("---")
    
    # Color-coded result box
    state_colors = {
        'RELAXED': '#81C784', # Soft Green
        'ALERT': '#E57373',   # Soft Red
        'DROWSY': '#FFD54F',  # Soft Yellow
        'SLEEP': '#64B5F6'    # Soft Blue
    }
    color = state_colors.get(state, '#6c757d')
    
    st.markdown(f"""
    <div style="background-color: {color}; padding: 20px; border-radius: 10px; text-align: center; color: white;">
        <h2>Brain State: <b>{state}</b></h2>
        <h4>Dominant Frequency Band: <b>{dominant_band}</b></h4>
    </div>
    """, unsafe_allow_html=True)
    
    # Educational Context
    band_explanations = {
        'Delta': "Delta waves (0.5–4 Hz) are the slowest brain waves and indicate deep, dreamless sleep.",
        'Theta': "Theta waves (4–8 Hz) indicate a state of drowsiness, deep meditation, or the early stages of sleep.",
        'Alpha': "Alpha waves (8–13 Hz) indicate a relaxed, calm, and lucid mental state (often with eyes closed).",
        'Beta':  "Beta waves (13–30 Hz) indicate an active, alert, and focused state of mind."
    }
    st.info(f"💡 **ECE Insight:** {band_explanations.get(dominant_band, '')} By analyzing the frequency domain via FFT, we can isolate this dominant rhythm.")
    
    st.markdown("---")
    
    # Signal Quality Metrics
    col1, col2, col3 = st.columns(3)
    col1.metric("Sampling Frequency", f"{fs} Hz")
    col2.metric("Filtered Power Contribution", f"{(power_after/power_before)*100:.1f}%")
    col3.metric("Estimated SNR", f"{snr_db:.2f} dB")
    
    # Visualizations
    tab1, tab2, tab3 = st.tabs(["Time Domain", "Frequency Spectrum (FFT)", "Band Powers"])
    
    time_axis = np.arange(len(signal)) / fs
    
    with tab1:
        st.subheader("Time Domain Signal")
        st.markdown("**Concept:** The raw signal contains DC offsets and high-frequency noise. The Butterworth bandpass filter isolates the 0.5-30 Hz region.")
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=time_axis, y=signal, name="Raw Signal", line=dict(color='rgba(0,0,0,0.1)')))
        fig.add_trace(go.Scatter(x=time_axis, y=filtered_sig, name="Filtered Signal", line=dict(color='#4DB6AC')))
        fig.update_layout(xaxis_title="Time (s)", yaxis_title="Amplitude (uV)", template="simple_white", height=400)
        st.plotly_chart(fig, use_container_width=True)
        
    with tab2:
        st.subheader("Frequency Spectrum")
        st.markdown("**Concept:** FFT with a Hamming window converts time-series to frequency components while minimizing spectral leakage.")
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=freqs, y=mags, name="Magnitude", fill='tozeroy', line=dict(color='#7986CB')))
        # Restrict x-axis to our bands of interest
        fig.update_layout(xaxis_title="Frequency (Hz)", yaxis_title="Magnitude", xaxis=dict(range=[0, 35]), template="simple_white", height=400)
        st.plotly_chart(fig, use_container_width=True)
        
    with tab3:
        st.subheader("Normalized Band Power (%)")
        st.markdown("**Concept:** Integrating the area under the FFT spectrum for specific bands gives the relative power distribution.")
        bands = list(norm_powers.keys())
        powers = list(norm_powers.values())
        
        # Display text values
        val_str = ", ".join([f"{b}: {p:.1f}%" for b, p in norm_powers.items()])
        st.write(f"**Values:** {val_str}")
        
        fig = go.Figure([go.Bar(x=bands, y=powers, marker_color=['#64B5F6', '#FFD54F', '#81C784', '#E57373'])])
        fig.update_layout(xaxis_title="Frequency Band", yaxis_title="Normalized Power (%)", template="simple_white", height=400)
        st.plotly_chart(fig, use_container_width=True)

else:
    # --- Sliding Window View ---
    st.subheader("Sliding Window Analysis (STFT Concept)")
    st.markdown("**Concept:** The Short-Time Fourier Transform (STFT) analyzes how frequency content changes over time by sliding a window across the signal.")
    
    with st.spinner("Computing STFT across sliding windows..."):
        time_points, trend_data, states = sliding_window_analysis(signal, fs, window_sec=2.0, overlap_sec=1.0)
    
    fig = go.Figure()
    colors = {'Delta': '#64B5F6', 'Theta': '#FFD54F', 'Alpha': '#81C784', 'Beta': '#E57373'}
    
    for band in trend_data.keys():
        fig.add_trace(go.Scatter(x=time_points, y=trend_data[band], name=f"{band} (%)", line=dict(color=colors[band], width=2)))
        
    fig.update_layout(
        title="Band Power Trends over Time",
        xaxis_title="Time (s)",
        yaxis_title="Normalized Power (%)",
        template="simple_white",
        height=500,
        hovermode="x unified"
    )
    st.plotly_chart(fig, use_container_width=True)
    
    # State Timeline
    st.subheader("Brain State Timeline")
    timeline_df = pd.DataFrame({"Time (s)": time_points, "Detected State": states})
    st.dataframe(timeline_df.T, use_container_width=True)
