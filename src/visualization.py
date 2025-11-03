"""
Visualization Module
ECG sinyalleri ve IMF'leri görselleştirmek için
"""

import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
from typing import List, Optional


class ECGVisualizer:
    
    def __init__(self, output_dir: str = "results"):
        """
        Initialize visualizer
        
        Args:
        """
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(exist_ok=True)
        
    def plot_ecg_comparison(self, normal_signal: np.ndarray, hpt_signal: np.ndarray,
                           sampling_rate: int = 128, save_path: Optional[str] = None):

        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 8))
        
        # Zaman ekseni
        t_normal = np.arange(len(normal_signal)) / sampling_rate
        t_hpt = np.arange(len(hpt_signal)) / sampling_rate
        
        # Normal ECG
        ax1.plot(t_normal, normal_signal, 'b-', linewidth=1.5, label='Normal ECG')
        ax1.set_xlabel('Time (seconds)', fontsize=12)
        ax1.set_ylabel('Amplitude (mV)', fontsize=12)
        ax1.set_title('Normal ECG Signal', fontsize=14, fontweight='bold')
        ax1.grid(True, alpha=0.3)
        ax1.legend()
        
        # Hypertension ECG
        ax2.plot(t_hpt, hpt_signal, 'r-', linewidth=1.5, label='Hypertension ECG')
        ax2.set_xlabel('Time (seconds)', fontsize=12)
        ax2.set_ylabel('Amplitude (mV)', fontsize=12)
        ax2.set_title('Hypertension ECG Signal', fontsize=14, fontweight='bold')
        ax2.grid(True, alpha=0.3)
        ax2.legend()
        
        plt.tight_layout()
        
        if save_path is None:
            save_path = self.output_dir / "ecg_comparison.png"
        else:
            save_path = Path(save_path)
            
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"✓ ECG comparison saved to: {save_path}")
        plt.close()
    
    def plot_imf_decomposition(self, imfs: List[np.ndarray], residue: np.ndarray,
                              label: str, sampling_rate: int = 128,
                              save_path: Optional[str] = None):

        

        fig, axes = plt.subplots(len(imfs) + 1, 1, figsize=(14, 10))
        
        t = np.arange(len(imfs[0])) / sampling_rate
        
        # Her IMF'i çiz
        for i, imf in enumerate(imfs):
            axes[i].plot(t, imf, 'b-', linewidth=1)
            axes[i].set_ylabel(f'IMF-{i+1}', fontsize=10, fontweight='bold')
            axes[i].grid(True, alpha=0.3)
            axes[i].set_xlim([t[0], t[-1]])
        
        # Residue
        axes[-1].plot(t, residue, 'g-', linewidth=1)
        axes[-1].set_ylabel('Residue', fontsize=10, fontweight='bold')
        axes[-1].set_xlabel('Time (seconds)', fontsize=12)
        axes[-1].grid(True, alpha=0.3)
        axes[-1].set_xlim([t[0], t[-1]])
        
        plt.suptitle(f'EMD Decomposition - {label.capitalize()} ECG', 
                    fontsize=14, fontweight='bold', y=0.995)
        plt.tight_layout()
        
        if save_path is None:
            save_path = self.output_dir / f"imf_decomposition_{label}.png"
        else:
            save_path = Path(save_path)
            
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"✓ IMF decomposition saved to: {save_path}")
        plt.close()
    
    def plot_preprocessing_steps(self, original: np.ndarray, denoised: np.ndarray,
                                 preprocessed: np.ndarray, label: str,
                                 sampling_rate: int = 128,
                                 save_path: Optional[str] = None):

        fig, axes = plt.subplots(3, 1, figsize=(12, 8))
        
        # Segment seç (gösterim için ilk 5 saniye)
        max_samples = min(5 * sampling_rate, len(original))
        
        t_orig = np.arange(len(original[:max_samples])) / sampling_rate
        t_den = np.arange(len(denoised[:max_samples])) / sampling_rate
        t_prep = np.arange(len(preprocessed[:max_samples])) / sampling_rate
        
        # Orijinal
        axes[0].plot(t_orig, original[:max_samples], 'b-', linewidth=1)
        axes[0].set_ylabel('Amplitude (mV)', fontsize=10)
        axes[0].set_title('Original Signal', fontsize=12, fontweight='bold')
        axes[0].grid(True, alpha=0.3)
        
        # Denoised
        axes[1].plot(t_den, denoised[:max_samples], 'g-', linewidth=1)
        axes[1].set_ylabel('Amplitude (mV)', fontsize=10)
        axes[1].set_title('Denoised Signal (DWT)', fontsize=12, fontweight='bold')
        axes[1].grid(True, alpha=0.3)
        
        # Preprocessed
        axes[2].plot(t_prep, preprocessed[:max_samples], 'r-', linewidth=1)
        axes[2].set_ylabel('Amplitude (mV)', fontsize=10)
        axes[2].set_xlabel('Time (seconds)', fontsize=12)
        axes[2].set_title('Preprocessed Signal (Segmented)', fontsize=12, fontweight='bold')
        axes[2].grid(True, alpha=0.3)
        
        plt.suptitle(f'Preprocessing Steps - {label.capitalize()} ECG',
                    fontsize=14, fontweight='bold')
        plt.tight_layout()
        
        if save_path is None:
            save_path = self.output_dir / f"preprocessing_{label}.png"
        else:
            save_path = Path(save_path)
            
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"✓ Preprocessing visualization saved to: {save_path}")
        plt.close()


if __name__ == "__main__":
    
    t = np.linspace(0, 15.625, 2000)
    normal_signal = np.sin(2 * np.pi * 1 * t) + np.random.normal(0, 0.05, len(t))
    hpt_signal = 0.8 + np.sin(2 * np.pi * 1.2 * t) + np.random.normal(0, 0.08, len(t))
    
    visualizer = ECGVisualizer()
    
    visualizer.plot_ecg_comparison(normal_signal, hpt_signal)

