# CoughSense — Cough Signal Analysis & Classification

> **Signal Processing (DSP) & Machine Learning for Experimental Respiratory Screening**  
> **Academic Context:** Master S3 — *FPGA, VHDL & Signal Processing*  
> **Status:** Reproducible end-to-end pipeline evaluated on real-world acoustic recordings.

[![Python](https://img.shields.io/badge/Python-3.9%2B-3776AB)](https://www.python.org/)
[![Streamlit](https://img.shields.io/badge/Streamlit-Web%20App-FF4B4B)](https://streamlit.io/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2D%20CNN-EE4C2C)](https://pytorch.org/)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-SVM%20%7C%20RF%20%7C%20KNN-F7931E)](https://scikit-learn.org/)

> [!WARNING]
> **Academic & Research Disclaimer**  
> This software was developed **strictly for educational and academic research purposes**. It analyzes the biomechanical and spectral properties of forced expiration audio signals. **It is not a medical device and does not provide any clinical diagnosis.** Never use model outputs to make medical decisions or replace professional medical advice.

---

## 1. What Is CoughSense?

**CoughSense** is an end-to-end Digital Signal Processing (DSP) and Machine Learning platform that:
1. **Ingests real-world cough audio** from open biomedical cohorts: **Coswara** (IISc Bangalore) and **COUGHVID** (EPFL).
2. **Cleans and segments** each recording using spectral denoising, zero-phase Butterworth bandpass filtering, and adaptive RMS energy thresholding.
3. **Transforms signals into the frequency and time-frequency domains** using the **Fast Fourier Transform (FFT)**, **Power Spectral Density (PSD)**, **Short-Time Fourier Transform (STFT)**, and **Mel-Spectrograms**.
4. **Extracts 91 physical & cepstral features** (FFT spectral descriptors, STFT/Mel-spectrogram statistics, and 13 MFCCs with $\Delta$ and $\Delta\Delta$ derivatives).
5. **Trains & compares 4 classifiers** (SVM with RBF kernel, Random Forest, KNN, and a 2D PyTorch CNN) under strict **participant-level splitting** ($\text{Train} \cap \text{Test} = \emptyset$) to prevent data leakage.
6. **Provides an interactive Streamlit web app** for uploading audio, recording live via microphone, inspecting DSP plots in real time, and running inference.

---

## 2. System Diagrams (Simply Explained)

### 2.1 End-to-End Pipeline Overview

```mermaid
flowchart LR
    A["Raw Cough Audio<br/>(Coswara / COUGHVID / Mic)"] --> B["DSP Preprocessing<br/>16 kHz Mono · Denoise · Bandpass"]
    B --> C["Cough Segmentation<br/>Adaptive RMS Envelope"]
    C --> D["Fourier & Feature Extraction<br/>FFT · STFT · Mel · 91 Features"]
    D --> E["ML / DL Inference<br/>SVM · RF · KNN · 2D CNN"]
    E --> F["Streamlit Dashboard<br/>Spectra · Probabilities · Metrics"]
```

**How it works in plain words:**  
Raw audio enters the pipeline at any sample rate. It is standardized to **16 kHz mono**, cleaned of background noise, and sliced to isolate the actual cough burst. The **Fourier Transform** converts the cleaned time-domain signal into its frequency components, from which **91 numerical descriptors** are computed and fed into trained classifiers.

---

### 2.2 Digital Signal Processing (DSP) Chain

```mermaid
flowchart TD
    S1["1. Load & Standardize<br/>Resample to 16 kHz, Mono, Integrity Check"] --> S2["2. Spectral Denoising<br/>Non-linear Spectral Gating"]
    S2 --> S3["3. Bandpass Filter<br/>4th-Order Butterworth 80 Hz - 4000 Hz<br/>(Zero-Phase filtfilt)"]
    S3 --> S4["4. Adaptive Segmentation<br/>Short-Term RMS Energy Envelope"]
    S4 --> S5["5. Fourier & Time-Frequency Analysis<br/>FFT · PSD · STFT · Mel-Spectrogram"]
    S5 --> S6["6. Feature Vector (91-D)<br/>Spectral Stats + 13 MFCCs + Delta + Delta-Delta"]
```

**Why each step matters:**
- **16 kHz Mono:** Cough energy is concentrated below 4 kHz (Nyquist = 8 kHz), so 16 kHz captures all relevant acoustics without wasted bandwidth.
- **Spectral Gating:** Suppresses stationary room/microphone hiss before filtering.
- **Butterworth 80–4000 Hz (Zero-Phase):** Removes low-frequency rumble (< 80 Hz) and high-frequency artifacts (> 4 kHz) without distorting phase.
- **Adaptive RMS Segmentation:** Automatically finds where the cough starts and ends, ignoring leading/trailing silence.
- **91-D Feature Vector:** Combines global spectral shape with local vocal-tract dynamics (MFCCs + velocity $\Delta$ + acceleration $\Delta\Delta$).

---

### 2.3 Fourier Transform & Spectral Analysis

Because a cough is a short, non-stationary acoustic event, looking only at the raw waveform (amplitude vs. time) is not enough. We use three complementary Fourier-based representations in `src/signal_analysis.py`:

1. **Real Fast Fourier Transform (FFT) & Power Spectral Density (PSD):**  
   Converts the entire cough segment from time into frequency:
   $$X[k] = \sum_{n=0}^{N-1} x[n] \, e^{-j 2\pi k n / N}$$
   From the magnitude spectrum $|X[k]|$ and PSD, we extract:
   - **Dominant Peak Frequency:** The strongest resonant frequency of the cough.
   - **Spectral Centroid:** The "center of mass" of the spectrum (perceived brightness/sharpness).
   - **Spectral Bandwidth & Rolloff:** How spread out the energy is across frequencies.
   - **Spectral Entropy & Flatness:** Measures whether the cough is tonal/voiced or noisy/turbulent.

2. **Short-Time Fourier Transform (STFT):**  
   A standard FFT loses *when* each frequency occurred. The **STFT** slides a short Hann window across the signal and computes the FFT on each window, producing a 2D **Time-Frequency Spectrogram** that reveals how the cough evolves from its explosive onset to its decay.

3. **Mel-Spectrogram & MFCCs:**  
   Maps STFT frequencies onto the **Mel scale** (which mimics human auditory perception, giving finer resolution at lower frequencies). Applying a Discrete Cosine Transform (DCT) yields **13 Mel-Frequency Cepstral Coefficients (MFCCs)**, plus their first ($\Delta$) and second ($\Delta\Delta$) time derivatives.

---

### 2.4 Anti-Data-Leakage Splitting Strategy

```mermaid
flowchart LR
    DS["Full Cohort<br/>(Multiple recordings per participant)"] --> G["Group by Participant ID"]
    G --> TR["Train Set<br/>Fit StandardScaler + Train Models"]
    G --> VA["Validation Set<br/>Hyperparameter Tuning"]
    G --> TE["Held-Out Test Set<br/>Final Unbiased Evaluation"]
```

**Why this matters:**  
If two coughs from the *same person* ended up in both Train and Test, the model could memorize the person's voice instead of learning cough acoustics. Grouping strictly by **Participant ID** guarantees $\text{Train} \cap \text{Test} = \emptyset$.

---

## 3. Application Preview

The Streamlit web application (`app.py`) provides four main interactive views:

1. **Home & Scientific Framework** — Overview of the academic project, DSP pipeline, and mathematical foundations.
2. **Cough Analysis & Screening** — Upload `.wav`, `.mp3`, `.ogg`, or `.flac` files, record live via microphone (`st.audio_input`), or pick pre-loaded cohort samples to run end-to-end inference with class probabilities and confidence levels.
3. **Interactive DSP Lab** — Inspect raw vs. cleaned waveforms, adaptive RMS segmentation boundaries, FFT amplitude spectra, STFT, Mel-spectrograms, and MFCC matrices.
4. **Model Comparison & Metrics** — Compare SVM, KNN, Random Forest, and 2D CNN on the held-out test set with confusion matrices and latency benchmarks.

> [!TIP]
> **Want to see the live UI?** Run `streamlit run app.py` and open `http://localhost:8501` in your browser.

![CoughSense Application — View 1](screenshots/screencapture-localhost-8501-2026-12-19-12_57_14.jpg)

![CoughSense Application — View 2](screenshots/screencapture-localhost-8501-2026-12-19-12_57_33.jpg)

![CoughSense Application — View 3](screenshots/screencapture-localhost-8501-2026-12-19-12_57_50.jpg)

![CoughSense Application — View 4](screenshots/screencapture-localhost-8501-2026-12-19-12_58_16.jpg)

![CoughSense Application — View 5](screenshots/screencapture-localhost-8501-2026-12-19-12_59_12.jpg)

---

## 4. Project Structure

```text
Project/
├── app.py                     # Interactive Streamlit web application
├── requirements.txt           # Pinned Python dependencies
├── config/
│   └── config.yaml            # DSP parameters & ML hyperparameters
├── data/
│   ├── raw/                   # Raw .wav files (coswara/, coughvid/)
│   └── processed/             # features_train.csv, features_val.csv, features_test.csv
├── src/
│   ├── audio_loader.py        # Multi-format loading, mono conversion, 16 kHz resampling
│   ├── preprocessing.py       # Spectral gating, Butterworth bandpass, normalization
│   ├── cough_detection.py     # Adaptive RMS envelope segmentation
│   ├── signal_analysis.py     # Time-domain metrics, FFT, PSD, STFT, Mel-spectrogram
│   ├── features.py            # 91-dimensional acoustic & MFCC feature extractor
│   ├── inference.py           # End-to-end inference engine
│   └── visualization.py       # Scientific plots (Matplotlib / Seaborn)
├── training/
│   ├── prepare_dataset.py     # Participant-grouped split & DSP feature extraction
│   ├── train.py               # Train & evaluate SVM, Random Forest, KNN
│   ├── train_cnn.py           # Train 2D PyTorch CNN on Mel-spectrograms
│   ├── evaluate.py            # Standalone model evaluation
│   └── model_comparison.py    # Summary comparison table
├── models/                    # Saved models (.joblib, .pt), scaler, & model_metrics.json
├── notebooks/                 # Jupyter notebooks (exploration, DSP, training)
├── tests/                     # 17 unit & integration tests (pytest)
├── docs/
│   └── methodology.md         # Theoretical & mathematical DSP/ML foundations
└── scripts/
    ├── download_dataset.py    # Automated dataset downloader (Coswara & COUGHVID)
    └── generate_notebooks.py  # Notebook generator
```

---

## 5. Quick Start & Reproduction

### 5.1 Environment Setup
```powershell
cd "d:\School\School program\Master\S3\FPGA VHDL ET Traitement de signal\Project"
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

### 5.2 Full Pipeline Execution
```powershell
# 1. Download real audio recordings & metadata
python scripts/download_dataset.py --source all --batches 20200911 20200505 20200824

# 2. Run DSP chain & participant-grouped feature extraction
python training/prepare_dataset.py

# 3. Train & evaluate classical ML models (SVM, Random Forest, KNN)
python training/train.py

# 4. (Optional) Train 2D CNN on Mel-spectrograms
python training/train_cnn.py

# 5. Compare all models
python training/model_comparison.py

# 6. Launch the Streamlit web application
streamlit run app.py
```

### 5.3 Run Automated Tests
```powershell
pytest -v
```
The test suite includes **17 unit and integration tests** covering audio loading, filtering, segmentation, FFT/STFT/MFCC dimensions, and the end-to-end inference engine.

---

## 6. Evaluation Results (Held-Out Test Set)

| Model | Accuracy | Balanced Acc. | Macro Precision | Macro Recall | Macro F1 | ROC-AUC | Inference Latency |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **SVM (RBF Kernel)** (Best) | **56.25%** | **56.25%** | **0.5635** | **0.5625** | **0.5608** | **0.6250** | **0.048 ms** |
| **KNN (k=5)** | 56.25% | 56.25% | 0.5635 | 0.5625 | 0.5608 | 0.6094 | 89.015 ms |
| **Random Forest** | 50.00% | 50.00% | 0.5000 | 0.5000 | 0.4921 | 0.4844 | 1.220 ms |
| **CNN 2D (Mel-Spec)** | 43.75% | 43.75% | 0.4365 | 0.4375 | 0.4353 | 0.6094 | 1.687 ms |

> **Key Takeaway:** On real-world *in-the-wild* recordings with strict participant-level separation, engineered DSP features paired with a calibrated **SVM (RBF)** outperform deeper architectures on small sample sizes while achieving sub-millisecond inference latency (**0.048 ms**).
