# EEG Signal Classification Web Application (ECE Focus)

This project is a complete, modular Streamlit web application designed to demonstrate the real-time processing and classification of EEG (Electroencephalogram) brain signals. It focuses heavily on **Digital Signal Processing (DSP)** concepts commonly taught in Electronics and Communication Engineering (ECE).

## 🚀 How to Run

1. **Install Dependencies**
   Ensure you have Python installed. Install the required packages by running:
   ```bash
   pip install -r requirements.txt
   ```

2. **Run the Application**
   Start the Streamlit web server:
   ```bash
   streamlit run app.py
   ```

3. **Data Source**
   - By default, the app will load a pre-generated `sample_eeg.csv` dataset.
   - If you want to generate a new sample, run `python generate_sample.py` in your terminal.
   - Alternatively, you can upload your own single-column CSV containing EEG voltage data.

---

## 🧠 ECE Theory & DSP Concepts (Viva Guide)

This application uses a standard 4-step DSP pipeline to classify brain state. Here is the theoretical breakdown of each module for your academic Viva explanation.

### 1. Preprocessing: DC Removal & Bandpass Filtering
* **DC Offset Removal**: The raw signal ($x[n]$) is centered around zero by subtracting its mean. In the frequency domain, the DC offset represents the 0 Hz component. Removing it prevents this large spike from masking the ultra-low frequency Delta waves (0.5 - 4 Hz).
* **Bandpass Filtering**: A Butterworth IIR Filter is applied using `scipy.signal.butter`.
  * *Why Butterworth?* It provides a maximally flat magnitude response in the passband (no ripples), meaning it won't distort the actual amplitudes of our EEG waves.
  * *Cutoff Frequencies*: The filter passes signals between 0.5 Hz and 30 Hz. Frequencies below 0.5 Hz (respiration artifacts, baseline wander) and above 30 Hz (muscle artifacts, 50/60 Hz AC power line interference) are sharply attenuated.

### 2. Time-to-Frequency Conversion: FFT and Windowing
* **Windowing (Hamming Window)**: Because we take chunks of the signal, abruptly chopping the ends introduces high-frequency artifacts (sharp edges). This leads to **Spectral Leakage** in the frequency domain. Applying a Hamming Window smoothly tapers the edges of the signal to zero, minimizing this leakage.
* **Fast Fourier Transform (FFT)**: The filtered time-domain signal is converted into the frequency domain. This reveals the amplitude (magnitude spectrum) of individual sine wave frequencies that make up the complex EEG signal. 

### 3. Feature Extraction: Spectral Power Integration
* **Power Spectral Density**: Power is proportional to the square of the magnitude from the FFT. 
* **Numerical Integration**: Using Simpson's rule, we integrate the power across 4 distinct frequency bands:
  * **Delta ($\delta$)**: 0.5 - 4 Hz
  * **Theta ($\theta$)**: 4 - 8 Hz
  * **Alpha ($\alpha$)**: 8 - 13 Hz
  * **Beta ($\beta$)**: 13 - 30 Hz
* **Normalization**: The absolute power is divided by the total power across all bands. This gives a percentage contribution (e.g., 60% Alpha, 20% Beta) which makes classification robust against varying signal amplitudes caused by electrode impedance differences.

### 4. Short-Time Fourier Transform (STFT) / Sliding Window
* In "Sliding Window View," we process 2-second chunks of data at a time (epochs) with a 1-second overlap. 
* *Why?* Standard FFT loses all time information. A sliding window acts as an STFT, allowing us to see how the frequency content (and thus the brain state) evolves over time (non-stationary signal analysis).

---

## ❓ Common Viva Questions

**Q: Why don't we use Machine Learning for this classification?**
*A:* While ML (like CNNs or SVMs) can learn complex non-linear patterns, this project demonstrates deterministic DSP feature extraction. Brain rhythms have well-defined frequency bounds, so classical frequency-domain analysis (filtering + FFT) is highly interpretable, requires less computational power, and is a prerequisite preprocessing step even in advanced ML pipelines.

**Q: What is the significance of the Nyquist rate here?**
*A:* The Nyquist-Shannon sampling theorem states that $F_s$ must be at least $2 \times F_{max}$. Our maximum frequency of interest is 30 Hz (Beta band). Therefore, an $F_s$ of at least 60 Hz is required. We default to 256 Hz to prevent aliasing and provide a high-resolution time-domain wave.

**Q: Why did you use `filtfilt` instead of `lfilter`?**
*A:* `filtfilt` performs zero-phase filtering by applying the filter forwards and then backwards. Standard IIR filters (like `lfilter`) introduce non-linear phase shifts, which distort the time-domain waveform. Zero-phase filtering preserves the exact timing of the peaks in the EEG signal.
