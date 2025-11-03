# Quick Start Guide

## Installation

### Step 1: Install Dependencies

```bash
uv sync
```

Or with pip:
```bash
pip install -e .
```

### Step 2: Run the Pipeline

```bash
python main.py
```

This will:
1. Download/generate ECG samples (1 Normal, 1 Hypertension)
2. Preprocess signals
3. Extract 5-level IMFs using EMD
4. Extract features (2 time-domain, 1 frequency-domain, 2 nonlinear per IMF)
5. Save results to `results/` directory

## Output Structure

After running, you'll find:

```
results/
├── normal_results.json          # Normal ECG processing results
├── hypertension_results.json     # Hypertension ECG processing results
└── features.csv                  # Extracted features (25 features × 2 samples)
```

## Feature Extraction Summary

**Per IMF (5 IMFs total):**
- 2 Time-domain features: RMS, SDNN
- 1 Frequency-domain feature: Spectral Centroid
- 2 Nonlinear features: Shannon Entropy, Sample Entropy

**Total:** 5 features × 5 IMFs = **25 features per ECG sample**

## Project Modules

- `src/data_downloader.py` - Downloads ECG samples
- `src/preprocessing.py` - Signal segmentation and DWT denoising
- `src/emd_decomposition.py` - 5-level IMF extraction
- `src/feature_extraction.py` - Feature extraction from IMFs
- `src/pipeline.py` - Main orchestration
- `src/visualization.py` - Optional visualization tools

## Troubleshooting

If you encounter import errors, make sure dependencies are installed:
```bash
uv sync
```

If PyEMD fails, the code will automatically fallback to a simplified decomposition method.

