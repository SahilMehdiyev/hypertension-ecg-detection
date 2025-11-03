"""
Preprocessing Module
Contains preprocessing steps for ECG signals:
- Data segmentation
- Noise elimination using Discrete Wavelet Transform
"""

import numpy as np
import pywt
from scipy import signal as scipy_signal
from typing import Tuple


class ECGPreprocessor:
    """Class for preprocessing ECG signals"""
    
    def __init__(self, segment_length: int = 2000, sampling_rate: int = 128):
        """
        Initialize preprocessor
        
        Args:
            segment_length: Number of samples per segment (paper: 2000)
            sampling_rate: Sampling frequency (Hz) - paper: 128 Hz
        """
        self.segment_length = segment_length
        self.sampling_rate = sampling_rate
        
    def segment_signal(self, ecg_signal: np.ndarray) -> np.ndarray:
        """
        Segments ECG signal into segments of specified length
        Paper uses: 2000-sample segments
        
        Args:
            ecg_signal: Raw ECG signal
            
        Returns:
            Segmented signal (2000 samples)
        """
        signal_length = len(ecg_signal)
        
        # If signal is already less than or equal to segment_length
        if signal_length <= self.segment_length:
            # Pad or truncate
            if signal_length < self.segment_length:
                # Complete with padding
                padding = self.segment_length - signal_length
                padded_signal = np.pad(ecg_signal, (0, padding), mode='constant', constant_values=ecg_signal[-1])
                return padded_signal
            else:
                return ecg_signal[:self.segment_length]
        
        # Divide by segment length
        num_segments = signal_length // self.segment_length
        
        # Take first segment (according to paper methodology)
        segmented = ecg_signal[:self.segment_length]
        
        return segmented
    
    def denoise_dwt(self, ecg_signal: np.ndarray, wavelet: str = 'db8', mode: str = 'symmetric') -> np.ndarray:
        """
        Removes noise using Discrete Wavelet Transform (DWT)
        Paper uses DWT [23]
        
        Args:
            ecg_signal: Raw ECG signal
            wavelet: Wavelet type (default: 'db8' - Daubechies 8)
            mode: Padding mode
            
        Returns:
            Denoised ECG signal
        """
        try:
            # Wavelet decomposition
            coeffs = pywt.wavedec(ecg_signal, wavelet, mode=mode)
            
            # Calculate threshold value (Universal threshold)
            sigma = np.median(np.abs(coeffs[-1])) / 0.6745  # Noise standard deviation estimator
            threshold = sigma * np.sqrt(2 * np.log(len(ecg_signal)))
            
            # Soft thresholding uygula
            coeffs_thresh = list(coeffs)
            coeffs_thresh[1:] = [pywt.threshold(i, threshold, mode='soft') for i in coeffs_thresh[1:]]
            
            # Wavelet reconstruction
            denoised_signal = pywt.waverec(coeffs_thresh, wavelet, mode=mode)
            
            # Length check (may differ in some cases)
            if len(denoised_signal) != len(ecg_signal):
                # Adjust length
                if len(denoised_signal) > len(ecg_signal):
                    denoised_signal = denoised_signal[:len(ecg_signal)]
                else:
                    denoised_signal = np.pad(denoised_signal, (0, len(ecg_signal) - len(denoised_signal)), 
                                           mode='constant', constant_values=denoised_signal[-1])
            
            return denoised_signal.astype(ecg_signal.dtype)
            
        except Exception as e:
            print(f"DWT denoising error: {e}, returning original signal")
            return ecg_signal
    
    def remove_baseline_wander(self, ecg_signal: np.ndarray, cutoff: float = 0.5) -> np.ndarray:
        """
        Removes baseline wander (low-frequency drift)
        
        Args:
            ecg_signal: ECG signal
            cutoff: High-pass filter cutoff frequency (Hz)
            
        Returns:
            Signal with baseline wander removed
        """
        # Butterworth high-pass filter
        nyquist = self.sampling_rate / 2
        normal_cutoff = cutoff / nyquist
        b, a = scipy_signal.butter(4, normal_cutoff, btype='high', analog=False)
        filtered_signal = scipy_signal.filtfilt(b, a, ecg_signal)
        
        return filtered_signal
    
    def preprocess(self, ecg_signal: np.ndarray) -> Tuple[np.ndarray, dict]:
        """
        Applies full preprocessing pipeline
        
        Args:
            ecg_signal: Raw ECG signal
            
        Returns:
            (preprocessed_signal, preprocessing_info): Processed signal and info
        """
        preprocessing_info = {
            'original_length': len(ecg_signal),
            'sampling_rate': self.sampling_rate
        }
        
        # 1. Baseline wander removal
        signal_no_baseline = self.remove_baseline_wander(ecg_signal)
        preprocessing_info['baseline_removed'] = True
        
        # 2. Denoising with DWT
        denoised_signal = self.denoise_dwt(signal_no_baseline)
        preprocessing_info['denoised'] = True
        
        # 3. Segmentation
        segmented_signal = self.segment_signal(denoised_signal)
        preprocessing_info['segment_length'] = len(segmented_signal)
        preprocessing_info['segmented'] = True
        
        return segmented_signal, preprocessing_info


if __name__ == "__main__":
    # Test preprocessing
    print("Testing preprocessing module...")
    
    # Create sample signal
    fs = 128
    t = np.linspace(0, 30, fs * 30)
    test_signal = np.sin(2 * np.pi * 1 * t) + 0.5 * np.sin(2 * np.pi * 0.5 * t) + np.random.normal(0, 0.1, len(t))
    
    preprocessor = ECGPreprocessor(segment_length=2000, sampling_rate=fs)
    processed_signal, info = preprocessor.preprocess(test_signal)
    
    print(f"Original length: {info['original_length']}")
    print(f"Processed length: {info['segment_length']}")
    print("✓ Preprocessing successful!")

