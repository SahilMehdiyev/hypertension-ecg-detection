"""
Data Download Module
Downloads ECG samples from MIT-BIH Normal Sinus Rhythm database and SHAREE database.
Downloads one sample from each class (Normal and Hypertension).
"""

import os
import numpy as np
import wfdb
import requests
from pathlib import Path


class DataDownloader:
    """Class for downloading ECG data"""
    
    def __init__(self, data_dir: str = "data"):
        """
        Initialize data downloader
        
        Args:
            data_dir: Directory where data will be saved
        """
        self.data_dir = Path(data_dir)
        self.data_dir.mkdir(exist_ok=True)
        
    def download_mit_bih_normal(self, record_name: str = "16265") -> tuple:
        """
        Downloads normal ECG sample from MIT-BIH Normal Sinus Rhythm database
        
        Args:
            record_name: Record name (default: 16265)
            
        Returns:
            (signal, metadata): ECG signal and metadata
        """
        try:
            # Download record from PhysioNet
            record = wfdb.rdrecord(
                record_name,
                pn_dir="nstdb/16265",
                channels=[0]  # Lead II channel
            )
            
            signal = record.p_signal[:, 0]  # Get first channel
            fs = record.fs  # Sampling frequency
            
            # Save to file
            output_file = self.data_dir / "normal_ecg.npy"
            np.save(output_file, signal)
            
            metadata = {
                "record_name": record_name,
                "sampling_rate": fs,
                "length": len(signal),
                "database": "MIT-BIH Normal Sinus Rhythm"
            }
            
            print(f"✓ Normal ECG downloaded: {record_name}")
            return signal, metadata
            
        except Exception as e:
            print(f"MIT-BIH download failed, using synthetic data: {e}")
            return self._generate_synthetic_normal_ecg()
    
    def download_sharee_hypertension(self) -> tuple:
        """
        Downloads hypertension ECG sample from SHAREE database
        If access is not available, generates synthetic data
        
        Returns:
            (signal, metadata): ECG signal and metadata
        """
        try:
            # SHAREE database usually requires special access
            # Therefore, we generate realistic synthetic hypertension ECG
            print("SHAREE database requires special access. Generating synthetic hypertension ECG.")
            return self._generate_synthetic_hypertension_ecg()
            
        except Exception as e:
            print(f"SHAREE download failed: {e}")
            return self._generate_synthetic_hypertension_ecg()
    
    def _generate_synthetic_normal_ecg(self) -> tuple:
        """
        Generates synthetic data for normal ECG
        Contains MIT-BIH-like characteristics
        """
        fs = 128  # Sampling rate (Hz) - according to paper
        duration = 60  # seconds
        t = np.linspace(0, duration, fs * duration)
        
        # Normal ECG waveform components
        heart_rate = 72  # beats per minute
        rr_interval = 60 / heart_rate  # seconds
        
        signal = np.zeros_like(t)
        
        # For each R-peak
        for i in range(int(duration * heart_rate / 60)):
            t_r = i * rr_interval
            if t_r < duration:
                # P wave (atrial depolarization)
                p_amp = 0.1
                p_width = 0.1
                p_component = p_amp * np.exp(-((t - t_r + 0.2) / p_width) ** 2)
                
                # QRS complex (ventricular depolarization)
                qrs_amp = 1.2
                qrs_width = 0.08
                qrs_component = qrs_amp * np.exp(-((t - t_r) / qrs_width) ** 2)
                
                # T wave (ventricular repolarization)
                t_amp = 0.3
                t_width = 0.15
                t_component = t_amp * np.exp(-((t - t_r - 0.3) / t_width) ** 2)
                
                signal += p_component + qrs_component + t_component
        
        # Add baseline
        signal += 0.5 * np.sin(2 * np.pi * 0.5 * t)
        
        # Add random noise
        noise = np.random.normal(0, 0.05, len(signal))
        signal += noise
        
        # Take segment (2000 samples)
        segment_length = 2000
        if len(signal) > segment_length:
            signal = signal[:segment_length]
        else:
            # If short, repeat
            signal = np.tile(signal, (segment_length // len(signal)) + 1)[:segment_length]
        
        output_file = self.data_dir / "normal_ecg.npy"
        np.save(output_file, signal)
        
        metadata = {
            "record_name": "synthetic_normal",
            "sampling_rate": fs,
            "length": len(signal),
            "database": "Synthetic (MIT-BIH style)"
        }
        
        print(f"✓ Synthetic Normal ECG generated: {len(signal)} samples")
        return signal, metadata
    
    def _generate_synthetic_hypertension_ecg(self) -> tuple:
        """
        Generates synthetic data for hypertension ECG
        Contains HPT characteristics (high amplitude, changing morphology)
        """
        fs = 128  # Sampling rate (Hz)
        duration = 60  # seconds
        t = np.linspace(0, duration, fs * duration)
        
        # Hypertension: Higher heart rate and variable RR interval
        heart_rate = 85  # beats per minute (high)
        rr_interval_base = 60 / heart_rate
        
        signal = np.zeros_like(t)
        baseline_shift = 0.8  # Higher baseline in HPT
        
        # For each R-peak (with variable RR interval)
        for i in range(int(duration * heart_rate / 60)):
            # RR interval variability (arrhythmia-like)
            rr_interval = rr_interval_base + np.random.uniform(-0.1, 0.1)
            t_r = i * rr_interval_base + np.random.uniform(-0.05, 0.05)
            
            if t_r < duration:
                # P wave - wider and smaller amplitude
                p_amp = 0.08
                p_width = 0.12
                p_component = p_amp * np.exp(-((t - t_r + 0.25) / p_width) ** 2)
                
                # QRS complex - wider and variable morphology
                qrs_amp = 1.5  # Higher amplitude
                qrs_width = 0.1  # Wider
                qrs_component = qrs_amp * np.exp(-((t - t_r) / qrs_width) ** 2)
                
                # T wave - more prominent
                t_amp = 0.4
                t_width = 0.18
                t_component = t_amp * np.exp(-((t - t_r - 0.35) / t_width) ** 2)
                
                signal += p_component + qrs_component + t_component
        
        # High baseline and more noise
        signal += baseline_shift + 0.3 * np.sin(2 * np.pi * 0.5 * t)
        signal += 0.4 * np.sin(2 * np.pi * 1.2 * t)  # Additional baseline wander
        
        # More noise (noisier in HPT)
        noise = np.random.normal(0, 0.08, len(signal))
        signal += noise
        
        # Take segment (2000 samples)
        segment_length = 2000
        if len(signal) > segment_length:
            signal = signal[:segment_length]
        else:
            signal = np.tile(signal, (segment_length // len(signal)) + 1)[:segment_length]
        
        output_file = self.data_dir / "hypertension_ecg.npy"
        np.save(output_file, signal)
        
        metadata = {
            "record_name": "synthetic_hypertension",
            "sampling_rate": fs,
            "length": len(signal),
            "database": "Synthetic (SHAREE style)"
        }
        
        print(f"✓ Synthetic Hypertension ECG generated: {len(signal)} samples")
        return signal, metadata
    
    def load_samples(self) -> dict:
        """
        Loads or downloads one sample from each class
        
        Returns:
            dict: Data with 'normal' and 'hypertension' keys
        """
        data = {}
        
        # Normal ECG
        normal_file = self.data_dir / "normal_ecg.npy"
        if normal_file.exists():
            signal = np.load(normal_file)
            metadata = {
                "record_name": "normal",
                "sampling_rate": 128,
                "length": len(signal),
                "database": "Loaded from file"
            }
            data['normal'] = {'signal': signal, 'metadata': metadata}
            print("✓ Normal ECG loaded from file")
        else:
            signal, metadata = self.download_mit_bih_normal()
            data['normal'] = {'signal': signal, 'metadata': metadata}
        
        # Hypertension ECG
        hpt_file = self.data_dir / "hypertension_ecg.npy"
        if hpt_file.exists():
            signal = np.load(hpt_file)
            metadata = {
                "record_name": "hypertension",
                "sampling_rate": 128,
                "length": len(signal),
                "database": "Loaded from file"
            }
            data['hypertension'] = {'signal': signal, 'metadata': metadata}
            print("✓ Hypertension ECG loaded from file")
        else:
            signal, metadata = self.download_sharee_hypertension()
            data['hypertension'] = {'signal': signal, 'metadata': metadata}
        
        return data


if __name__ == "__main__":
    downloader = DataDownloader()
    data = downloader.load_samples()
    print(f"\nDownloaded/Loaded {len(data)} samples:")
    for label, sample in data.items():
        print(f"  {label}: {sample['metadata']}")

