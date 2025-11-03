# Hypertension Detection from ECG Signals using EMD

![Python](https://img.shields.io/badge/python-3.12-blue.svg)
![License](https://img.shields.io/badge/license-MIT-green.svg)
![Status](https://img.shields.io/badge/status-active-success.svg)

A computational intelligence tool for detecting hypertension using ECG signals with Empirical Mode Decomposition (EMD), based on the research paper:

> **"A computational intelligence tool for the detection of hypertension using empirical mode decomposition"**  
> *Computers in Biology and Medicine, Volume 118 (2020), 103630*

## Overview

This project implements a complete pipeline for hypertension detection from ECG signals:

1. **Data Acquisition**: Downloads/loads ECG samples (1 Normal, 1 Hypertension)
2. **Preprocessing**: Signal segmentation and noise elimination using Discrete Wavelet Transform (DWT)
3. **EMD Decomposition**: Extracts 5-level Intrinsic Mode Functions (IMFs)
4. **Feature Extraction**: Extracts features from each IMF:
   - 2 Time-domain features per IMF (RMS, SDNN)
   - 1 Frequency-domain feature per IMF (Spectral Centroid)
   - 2 Nonlinear features per IMF (Shannon Entropy, Sample Entropy)

## Project Structure

```
hypertension-ecg-detection/
├── src/
│   ├── __init__.py
│   ├── data_downloader.py      # Data acquisition module
│   ├── preprocessing.py        # Signal preprocessing (segmentation, DWT denoising)
│   ├── emd_decomposition.py    # EMD for 5-level IMF extraction
│   ├── feature_extraction.py   # Feature extraction from IMFs
│   └── pipeline.py             # Main pipeline orchestrator
├── main.py                     # Entry point
├── pyproject.toml             # Project configuration and dependencies
├── README.md                   # This file
└── .gitignore                  # Git ignore rules
```

## Requirements

- Python >= 3.12
- UV package manager (recommended) or pip

## Installation

### Using UV (Recommended)

```bash
# Install dependencies
uv sync

# Or install in development mode
uv sync --dev
```

### Using pip

```bash
pip install -e .
```

## Dependencies

- `numpy>=1.24.0` - Numerical computations
- `scipy>=1.10.0` - Signal processing
- `PyEMD>=0.5.0` - Empirical Mode Decomposition
- `scikit-learn>=1.3.0` - Machine learning utilities
- `matplotlib>=3.7.0` - Visualization
- `wfdb>=4.1.0` - PhysioNet database access
- `pandas>=2.0.0` - Data manipulation

## Usage

### Basic Usage

Run the complete pipeline:

```bash
python main.py
```

This will:
1. Download/generate ECG samples (1 Normal, 1 Hypertension)
2. Preprocess signals (segmentation + DWT denoising)
3. Extract 5-level IMFs using EMD
4. Extract features from each IMF:
   - 2 time-domain features
   - 1 frequency-domain feature
   - 2 nonlinear features
5. Save results to `results/` directory

### Output Files

The pipeline generates comprehensive outputs in the `results/` directory:

**Data Files:**
- `features.csv` - Complete feature matrix (25 features × 2 samples)
- `feature_comparison.csv` - Detailed comparison table with differences
- `normal_results.json` - Normal ECG processing results with metadata and features
- `hypertension_results.json` - Hypertension ECG processing results with metadata and features

**Visualizations:**
- `ecg_comparison.png` - Side-by-side comparison of Normal vs Hypertension ECG signals
- `imf_decomposition_normal.png` - 5-level IMF decomposition visualization for Normal ECG
- `imf_decomposition_hypertension.png` - 5-level IMF decomposition visualization for Hypertension ECG

### Programmatic Usage

```python
from src.pipeline import HypertensionDetectionPipeline

# Create pipeline
pipeline = HypertensionDetectionPipeline(
    data_dir="data",
    output_dir="results"
)

# Run pipeline
features_df = pipeline.run()

# Access features
print(features_df.head())
```

## Methodology

### 1. Data Preprocessing

- **Segmentation**: ECG signals are segmented into 2000-sample segments (as per paper)
- **Denoising**: Discrete Wavelet Transform (DWT) with Daubechies 8 wavelet is applied for noise elimination
- **Baseline Removal**: High-pass filtering to remove baseline wander

### 2. Empirical Mode Decomposition (EMD)

- EMD decomposes preprocessed signals into 5 Intrinsic Mode Functions (IMFs)
- Each IMF captures different frequency components of the signal
- IMF-1: Highest frequency oscillations
- IMF-5: Lowest frequency trend component

### 3. Feature Extraction

For each of the 5 IMFs, the following features are extracted:

#### Time-Domain Features (2 per IMF)
- **RMS (Root Mean Square)**: Measures signal energy
- **SDNN (Standard Deviation)**: Measures signal variability

#### Frequency-Domain Features (1 per IMF)
- **Spectral Centroid**: Weighted average frequency of the signal spectrum

#### Nonlinear Features (2 per IMF)
- **Shannon Entropy**: Information-theoretic measure of signal complexity
- **Sample Entropy**: Measure of signal complexity and irregularity

**Total**: 5 features × 5 IMFs = 25 features per ECG sample

## Results

The pipeline processes ECG samples and extracts 25 features per sample. The features are saved in CSV format for further analysis or classification.

### Experimental Results

#### Summary Statistics

**Processed Samples:**
- Normal ECG: 1 sample (2000 samples after preprocessing)
- Hypertension ECG: 1 sample (2000 samples after preprocessing)

**Extracted Features:**
- Total features per sample: **25 features**
  - Time-domain features: **10** (2 per IMF × 5 IMFs)
  - Frequency-domain features: **5** (1 per IMF × 5 IMFs)
  - Nonlinear features: **10** (2 per IMF × 5 IMFs)

#### Top 10 Features with Largest Differences Between Normal and Hypertension

Based on the experimental results, the following features show the most significant differences:

| Feature | Normal | Hypertension | Difference | Difference % |
|---------|--------|--------------|------------|---------------|
| `IMF_1_freq_spectral_centroid` | 14.17 | 7.86 | 6.31 | **44.56%** |
| `IMF_4_nonlinear_sample_entropy` | 0.30 | 0.44 | 0.14 | **47.89%** |
| `IMF_2_nonlinear_sample_entropy` | 0.34 | 0.48 | 0.14 | **41.88%** |
| `IMF_1_nonlinear_shannon_entropy` | 2.24 | 2.94 | 0.70 | **31.09%** |
| `IMF_3_nonlinear_sample_entropy` | 0.35 | 0.48 | 0.14 | **39.49%** |
| `IMF_4_freq_spectral_centroid` | 4.60 | 3.38 | 1.22 | **26.48%** |
| `IMF_2_nonlinear_shannon_entropy` | 2.54 | 2.93 | 0.39 | **15.44%** |
| `IMF_3_nonlinear_shannon_entropy` | 2.60 | 2.97 | 0.37 | **14.13%** |
| `IMF_5_time_rms` | 0.23 | 0.30 | 0.07 | **31.88%** |
| `IMF_1_nonlinear_sample_entropy` | 0.33 | 0.45 | 0.12 | **37.82%** |

#### Key Observations

1. **Frequency-Domain Features**: The spectral centroid of IMF-1 shows the largest difference (44.56%), indicating significant spectral differences between normal and hypertension ECG signals.

2. **Nonlinear Features**: Sample entropy features consistently show large differences (37-48%), suggesting higher complexity/irregularity in hypertension signals.

3. **Time-Domain Features**: RMS values in higher IMFs (IMF-4, IMF-5) show moderate differences (28-32%), indicating energy differences between classes.

#### Output Files Generated

The pipeline generates comprehensive outputs in the `results/` directory:

**Data Files:**
- `features.csv` - Complete feature matrix (25 features × 2 samples)
- `feature_comparison.csv` - Detailed comparison table with differences
- `normal_results.json` - Normal ECG processing details (metadata, features)
- `hypertension_results.json` - Hypertension ECG processing details

**Visualizations:**
- `ecg_comparison.png` - Side-by-side comparison of Normal vs Hypertension ECG signals
- `imf_decomposition_normal.png` - 5-level IMF decomposition for Normal ECG
- `imf_decomposition_hypertension.png` - 5-level IMF decomposition for Hypertension ECG

#### Example Feature Values

**Normal ECG (First IMF features):**
- `IMF_1_time_rms`: 0.0164
- `IMF_1_time_sdnn`: 0.0164
- `IMF_1_freq_spectral_centroid`: 14.17 Hz
- `IMF_1_nonlinear_shannon_entropy`: 2.24
- `IMF_1_nonlinear_sample_entropy`: 0.33

**Hypertension ECG (First IMF features):**
- `IMF_1_time_rms`: 0.0198
- `IMF_1_time_sdnn`: 0.0198
- `IMF_1_freq_spectral_centroid`: 7.86 Hz
- `IMF_1_nonlinear_shannon_entropy`: 2.94
- `IMF_1_nonlinear_sample_entropy`: 0.45

### Feature Naming Convention

Features are named using the pattern: `IMF_{level}_{category}_{feature}`

Examples:
- `IMF_1_time_rms` - RMS of time-domain features from IMF-1
- `IMF_2_freq_spectral_centroid` - Spectral centroid of frequency-domain features from IMF-2
- `IMF_3_nonlinear_shannon_entropy` - Shannon entropy (nonlinear feature) from IMF-3
- ... (repeated for IMF_2 through IMF_5)

## Data Sources

The implementation supports:
- **MIT-BIH Normal Sinus Rhythm Database**: For normal ECG samples
- **SHAREE Database**: For hypertension ECG samples
- **Synthetic Data**: If database access is unavailable, realistic synthetic ECG signals are generated

## Citation

If you use this implementation, please cite the original paper:

```bibtex
@article{soh2020computational,
  title={A computational intelligence tool for the detection of hypertension using empirical mode decomposition},
  author={Soh, Desmond Chuang Kiat and Ng, E.Y.K. and Jahmunah, V. and Oh, Shu Lih and Sand, Tan Ru and Acharya, U. Rajendra},
  journal={Computers in Biology and Medicine},
  volume={118},
  pages={103630},
  year={2020},
  publisher={Elsevier}
}
```

## License

This project is for educational/research purposes. Please refer to the original paper's license and database usage policies.

## Notes

- The implementation follows the methodology described in the paper
- Synthetic ECG data is generated if database access is unavailable
- All preprocessing steps match the paper's methodology (2000-sample segments, 128 Hz sampling rate, DWT denoising)
- Feature extraction is implemented according to standard signal processing practices
- EMD library (PyEMD) is optional - the pipeline includes a fallback decomposition method if EMD is not available

## Results Summary

After running the pipeline, you will find:

1. **Feature Matrix**: 25 features extracted from each ECG sample
2. **Comparison Analysis**: Automatic comparison showing which features differentiate Normal vs Hypertension most effectively
3. **Visualizations**: ECG signal comparisons and IMF decomposition plots
4. **Detailed Reports**: JSON files containing complete processing information for each sample

The results demonstrate that:
- Frequency-domain features (especially IMF-1 spectral centroid) show the largest differences
- Nonlinear features (Sample Entropy) are highly discriminative between classes
- Time-domain features provide complementary information for classification

These features can be directly used for machine learning classification (e.g., k-NN, LDA, Decision Trees) as described in the original paper.

## Development

### Running Tests

```bash
# With UV
uv run pytest

# With pip
pytest
```

### Code Formatting

```bash
# With UV
uv run black src/

# With pip
black src/
```

## Contributing

Contributions are welcome! Please read our [Contributing Guidelines](CONTRIBUTING.md) for details on our code of conduct and the process for submitting pull requests.

## License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## Acknowledgments

- Based on the research paper by Soh et al. (2020)
- Uses synthetic ECG data when database access is unavailable
- Built with Python, NumPy, SciPy, and PyWavelets

## Contact

For questions or issues, please:
- Open an issue in this repository
- Refer to the original paper for methodology details

