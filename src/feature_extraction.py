"""
Feature Extraction Module
Extracts features from IMFs:
- 2 time-domain features
- 1 frequency-domain feature
- 2 nonlinear features

Implementation according to paper references.
"""

import numpy as np
from scipy import stats
from scipy.fft import fft, fftfreq
from scipy.signal import find_peaks
from typing import List, Dict


class FeatureExtractor:
    """Feature extraction class"""
    
    def __init__(self, sampling_rate: int = 128):
        """
        Initialize feature extractor
        
        Args:
            sampling_rate: Örnekleme frekansı (Hz)
        """
        self.sampling_rate = sampling_rate
        
    def extract_time_domain_features(self, signal: np.ndarray) -> Dict[str, float]:
        """
        Extracts 2 time-domain features
        
        Selected features:
        1. Root Mean Square (RMS) - Measures signal energy
        2. Standard Deviation (SDNN) - Measures signal variability
        
        Args:
            signal: Time series signal
            
        Returns:
            Dictionary of time-domain features
        """
        # 1. Root Mean Square (RMS) - Time-domain feature 1
        rms = np.sqrt(np.mean(signal ** 2))
        
        # 2. Standard Deviation (SDNN) - Time-domain feature 2
        # SDNN commonly used in HRV analysis (Standard Deviation of NN intervals)
        sdnn = np.std(signal)
        
        features = {
            'time_rms': rms,
            'time_sdnn': sdnn
        }
        
        return features
    
    def extract_frequency_domain_features(self, signal: np.ndarray) -> Dict[str, float]:
        """
        Extracts 1 frequency-domain feature
        
        Selected feature:
        - Spectral Centroid (Weighted average frequency)
        
        Args:
            signal: Time series signal
            
        Returns:
            Dictionary of frequency-domain feature
        """
        # Calculate FFT
        fft_vals = fft(signal)
        fft_magnitude = np.abs(fft_vals)
        freqs = fftfreq(len(signal), 1 / self.sampling_rate)
        
        # Take only positive frequencies
        positive_freq_idx = freqs >= 0
        freqs = freqs[positive_freq_idx]
        fft_magnitude = fft_magnitude[positive_freq_idx]
        
        # Calculate Spectral Centroid (frequency-domain feature)
        # Weighted average frequency
        if np.sum(fft_magnitude) > 0:
            spectral_centroid = np.sum(freqs * fft_magnitude) / np.sum(fft_magnitude)
        else:
            spectral_centroid = 0.0
        
        features = {
            'freq_spectral_centroid': spectral_centroid
        }
        
        return features
    
    def shannon_entropy(self, signal: np.ndarray, bins: int = 10) -> float:
        """
        Calculates Shannon Entropy [37]
        Nonlinear feature - information-theoretic entropy
        
        Args:
            signal: Time series signal
            bins: Histogram bin count
            
        Returns:
            Shannon entropy value
        """
        # Create histogram
        hist, _ = np.histogram(signal, bins=bins)
        hist = hist.astype(float)
        
        # Normalize
        hist_sum = np.sum(hist)
        if hist_sum > 0:
            prob = hist / hist_sum
            # Filter zero probabilities (to avoid log(0) error)
            prob = prob[prob > 0]
            entropy = -np.sum(prob * np.log2(prob))
        else:
            entropy = 0.0
        
        return entropy
    
    def sample_entropy(self, signal: np.ndarray, m: int = 2, r: float = 0.2) -> float:
        """
        Calculates Sample Entropy [33]
        Nonlinear feature - measures signal complexity
        
        Args:
            signal: Time series signal
            m: Template length (pattern length)
            r: Tolerance (usually a multiple of std)
            
        Returns:
            Sample entropy value
        """
        N = len(signal)
        if N < m + 1:
            return 0.0
        
        # Adjust tolerance according to signal std
        r = r * np.std(signal)
        
        def _maxdist(xi, xj, m):
            """Maximum distance"""
            return max([abs(ua - va) for ua, va in zip(xi, xj)])
        
        def _phi(m):
            """Calculate phi value"""
            patterns = np.array([signal[i:i + m] for i in range(N - m + 1)])
            C = 0
            for i in range(len(patterns)):
                template_i = patterns[i]
                matches = sum([1 for j in range(len(patterns)) if i != j and 
                             _maxdist(template_i, patterns[j], m) <= r])
                C += matches
            return C / (N - m + 1)
        
        try:
            phi_m = _phi(m)
            phi_m1 = _phi(m + 1)
            
            if phi_m > 0 and phi_m1 > 0:
                sampen = -np.log(phi_m1 / phi_m)
            else:
                sampen = 0.0
        except:
            sampen = 0.0
        
        return sampen
    
    def extract_nonlinear_features(self, signal: np.ndarray) -> Dict[str, float]:
        """
        2 adet nonlinear özellik çıkarır
        
        Seçilen özellikler:
        1. Shannon Entropy - Bilgi teorisi entropisi
        2. Sample Entropy - Sinyal kompleksliği
        
        Args:
            signal: Zaman serisi sinyal
            
        Returns:
            Nonlinear özellikler sözlüğü
        """
        # 1. Shannon Entropy - Nonlinear özellik 1
        shannon = self.shannon_entropy(signal)
        
        # 2. Sample Entropy - Nonlinear özellik 2
        sampen = self.sample_entropy(signal)
        
        features = {
            'nonlinear_shannon_entropy': shannon,
            'nonlinear_sample_entropy': sampen
        }
        
        return features
    
    def extract_all_features_from_imfs(self, imfs: List[np.ndarray]) -> Dict[str, float]:
        """
        Tüm IMF'lerden özellik çıkarır
        
        Her IMF için:
        - 2 zaman alanı özelliği
        - 1 frekans alanı özelliği
        - 2 nonlinear özellik
        
        Args:
            imfs: IMF listesi (5 seviye)
            
        Returns:
            Tüm özellikler sözlüğü (IMF bazında)
        """
        all_features = {}
        
        for i, imf in enumerate(imfs, 1):
            prefix = f'IMF_{i}_'
            
            # Zaman alanı özellikleri
            time_features = self.extract_time_domain_features(imf)
            for key, value in time_features.items():
                all_features[prefix + key] = value
            
            # Frekans alanı özellikleri
            freq_features = self.extract_frequency_domain_features(imf)
            for key, value in freq_features.items():
                all_features[prefix + key] = value
            
            # Nonlinear özellikler
            nonlinear_features = self.extract_nonlinear_features(imf)
            for key, value in nonlinear_features.items():
                all_features[prefix + key] = value
        
        return all_features
    
    def extract_summary_features(self, imfs: List[np.ndarray]) -> Dict[str, float]:
        """
        Özet özellikler çıkarır (makale metodolojisine uygun)
        Her kategori için 2 + 1 + 2 = 5 özellik × 5 IMF = 25 özellik
        
        Args:
            imfs: IMF listesi
            
        Returns:
            Özet özellikler sözlüğü
        """
        # Tüm IMF'lerden özellik çıkar
        all_features = self.extract_all_features_from_imfs(imfs)
        
        # Kategori bazında özet
        summary = {
            'total_features': len(all_features),
            'time_domain_count': sum(1 for k in all_features.keys() if 'time' in k),
            'freq_domain_count': sum(1 for k in all_features.keys() if 'freq' in k),
            'nonlinear_count': sum(1 for k in all_features.keys() if 'nonlinear' in k)
        }
        
        return {**all_features, **summary}


if __name__ == "__main__":
    # Test feature extraction
    print("Feature extraction modülü test ediliyor...")
    
    # Örnek sinyal
    t = np.linspace(0, 15.625, 2000)
    test_signal = np.sin(2 * np.pi * 5 * t) + np.random.normal(0, 0.1, len(t))
    
    extractor = FeatureExtractor(sampling_rate=128)
    
    # Test zaman alanı özellikleri
    time_features = extractor.extract_time_domain_features(test_signal)
    print(f"\nZaman Alanı Özellikleri:")
    for key, value in time_features.items():
        print(f"  {key}: {value:.4f}")
    
    # Test frekans alanı özellikleri
    freq_features = extractor.extract_frequency_domain_features(test_signal)
    print(f"\nFrekans Alanı Özellikleri:")
    for key, value in freq_features.items():
        print(f"  {key}: {value:.4f}")
    
    # Test nonlinear özellikler
    nonlinear_features = extractor.extract_nonlinear_features(test_signal)
    print(f"\nNonlinear Özellikler:")
    for key, value in nonlinear_features.items():
        print(f"  {key}: {value:.4f}")
    
    print("\n✓ Feature extraction başarılı!")

