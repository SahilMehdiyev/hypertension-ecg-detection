"""
Empirical Mode Decomposition (EMD) Module
Extracts 5-level Intrinsic Mode Functions (IMFs) from ECG signals.
Paper uses EMD to obtain 5 levels of IMFs.
"""

import numpy as np
# Try to import EMD, but fallback is available if not found
try:
    from PyEMD import EMD
except ImportError:
    try:
        from EMD import EMD
    except ImportError:
        try:
            from emd import EMD
        except ImportError:
            # Fallback will be used if EMD is not available
            EMD = None
            print("Warning: EMD library not found. Using fallback decomposition method.")
from typing import List, Tuple


class EMDDecomposer:
    """Class for extracting IMFs using EMD"""
    
    def __init__(self, max_imf: int = 5):
        """
        Initialize EMD decomposer
        
        Args:
            max_imf: Maximum number of IMFs (paper: 5 levels)
        """
        self.max_imf = max_imf
        if EMD is not None:
            self.emd = EMD()
            self.emd.MAX_IMF = max_imf
        else:
            self.emd = None
        
    def decompose(self, ecg_signal: np.ndarray) -> Tuple[List[np.ndarray], np.ndarray]:
        """
        Separates signal into IMFs using EMD
        
        Args:
            ecg_signal: Preprocessed ECG signal
            
        Returns:
            (imfs, residue): IMF list and residue (trend)
        """
        try:
            if self.emd is None:
                # If EMD is not available, use fallback
                return self._fallback_decomposition(ecg_signal)
            
            # EMD decomposition
            # PyEMD returns a 2D array where each row is an IMF
            imfs_array = self.emd(ecg_signal, max_imf=self.max_imf)
            
            # Convert to list of arrays
            if imfs_array.ndim == 2:
                imfs = [imfs_array[i] for i in range(imfs_array.shape[0])]
            else:
                imfs = [imfs_array] if imfs_array.ndim == 1 else []
            
            # If less than 5 IMFs returned, fill missing ones with zeros
            while len(imfs) < self.max_imf:
                imfs.append(np.zeros_like(ecg_signal))
            
            # Take first 5 IMFs
            imfs = imfs[:self.max_imf]
            
            # Calculate residue (trend)
            residue = ecg_signal - np.sum(np.array(imfs), axis=0)
            
            return imfs, residue
            
        except Exception as e:
            print(f"EMD decomposition error: {e}")
            # Fallback: divide signal into equal parts on error
            return self._fallback_decomposition(ecg_signal)
    
    def _fallback_decomposition(self, ecg_signal: np.ndarray) -> Tuple[List[np.ndarray], np.ndarray]:
        """
        Fallback method if EMD fails
        Uses simple frequency filtering
        """
        imfs = []
        signal = ecg_signal.copy()
        
        # Simple high-pass filter-like approach for each IMF
        for i in range(self.max_imf):
            # Extract lower frequency component at each level
            # This is a simple approach, not real EMD
            if i < self.max_imf - 1:
                # Extract trend with moving average
                window_size = 2 ** (i + 2)
                trend = np.convolve(signal, np.ones(window_size) / window_size, mode='same')
                imf = signal - trend
                imfs.append(imf)
                signal = trend
            else:
                # Last IMF = remaining trend
                imfs.append(signal)
        
        residue = ecg_signal - np.sum(imfs, axis=0)
        
        return imfs, residue
    
    def get_imf_features(self, imfs: List[np.ndarray]) -> dict:
        """
        Extracts basic statistical features from IMFs
        
        Args:
            imfs: IMF list
            
        Returns:
            Dictionary of IMF features
        """
        features = {}
        
        for i, imf in enumerate(imfs, 1):
            features[f'IMF_{i}_mean'] = np.mean(imf)
            features[f'IMF_{i}_std'] = np.std(imf)
            features[f'IMF_{i}_energy'] = np.sum(imf ** 2)
            features[f'IMF_{i}_max'] = np.max(imf)
            features[f'IMF_{i}_min'] = np.min(imf)
        
        return features


if __name__ == "__main__":
    # Test EMD decomposition
    print("Testing EMD decomposition module...")
    
    # Sample signal
    t = np.linspace(0, 15.625, 2000)  # 2000 samples at 128 Hz
    test_signal = (np.sin(2 * np.pi * 5 * t) + 
                   0.5 * np.sin(2 * np.pi * 2 * t) + 
                   0.3 * np.sin(2 * np.pi * 0.5 * t) +
                   np.random.normal(0, 0.05, len(t)))
    
    decomposer = EMDDecomposer(max_imf=5)
    imfs, residue = decomposer.decompose(test_signal)
    
    print(f"✓ Extracted {len(imfs)} IMFs")
    print(f"  IMF lengths: {[len(imf) for imf in imfs]}")
    print(f"  Residue length: {len(residue)}")
    
    # Show features
    features = decomposer.get_imf_features(imfs)
    print(f"\nIMF Features (first 3):")
    for key in list(features.keys())[:3]:
        print(f"  {key}: {features[key]:.4f}")

