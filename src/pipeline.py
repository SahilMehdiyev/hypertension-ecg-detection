"""
Main Pipeline
Tüm işlemleri birleştiren ana pipeline:
1. Veri indirme/yükleme
2. Ön işleme
3. EMD decomposition (5 seviye IMF)
4. Özellik çıkarımı (2 zaman, 1 frekans, 2 nonlinear)
"""

import numpy as np
import pandas as pd
from pathlib import Path
import json

from .data_downloader import DataDownloader
from .preprocessing import ECGPreprocessor
from .emd_decomposition import EMDDecomposer
from .feature_extraction import FeatureExtractor
from .visualization import ECGVisualizer


class HypertensionDetectionPipeline:
    """Hypertension detection için tam pipeline"""
    
    def __init__(self, data_dir: str = "data", output_dir: str = "results"):
        """
        Initialize pipeline
        
        Args:
            data_dir: Veri dizini
            output_dir: Sonuç dizini
        """
        self.data_dir = Path(data_dir)
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(exist_ok=True)
        
        # Modülleri initialize et
        self.downloader = DataDownloader(data_dir=data_dir)
        self.preprocessor = ECGPreprocessor(segment_length=2000, sampling_rate=128)
        self.decomposer = EMDDecomposer(max_imf=5)
        self.extractor = FeatureExtractor(sampling_rate=128)
        self.visualizer = ECGVisualizer(output_dir=str(self.output_dir))
        
    def process_sample(self, label: str, signal: np.ndarray, metadata: dict) -> dict:
        """
        Tek bir örneği işler
        
        Args:
            label: Sınıf etiketi ('normal' veya 'hypertension')
            signal: Ham ECG sinyali
            metadata: Metadata bilgileri
            
        Returns:
            İşleme sonuçları sözlüğü
        """
        print(f"\n{'='*60}")
        print(f"Processing {label.upper()} sample...")
        print(f"{'='*60}")
        
        results = {
            'label': label,
            'metadata': metadata,
            'original_length': len(signal)
        }
        
        # 1. Ön işleme
        print("\n[1/4] Preprocessing (segmentation + denoising)...")
        preprocessed_signal, preprocess_info = self.preprocessor.preprocess(signal)
        results['preprocessing'] = preprocess_info
        results['preprocessed_length'] = len(preprocessed_signal)
        print(f"  ✓ Preprocessed signal length: {len(preprocessed_signal)} samples")
        
        # 2. EMD Decomposition
        print("\n[2/4] EMD Decomposition (5-level IMF extraction)...")
        imfs, residue = self.decomposer.decompose(preprocessed_signal)
        results['num_imfs'] = len(imfs)
        results['imf_lengths'] = [len(imf) for imf in imfs]
        print(f"  ✓ Extracted {len(imfs)} IMFs")
        for i, imf in enumerate(imfs, 1):
            print(f"    IMF-{i}: mean={np.mean(imf):.4f}, std={np.std(imf):.4f}")
        
        # 3. Feature Extraction
        print("\n[3/4] Feature Extraction...")
        print("  Extracting features from each IMF:")
        print("    - 2 Time-domain features per IMF")
        print("    - 1 Frequency-domain feature per IMF")
        print("    - 2 Nonlinear features per IMF")
        
        all_features = self.extractor.extract_all_features_from_imfs(imfs)
        results['features'] = all_features
        results['num_features'] = len(all_features)
        
        # Özellikleri kategorilere ayır
        time_features = {k: v for k, v in all_features.items() if 'time' in k}
        freq_features = {k: v for k, v in all_features.items() if 'freq' in k}
        nonlinear_features = {k: v for k, v in all_features.items() if 'nonlinear' in k}
        
        results['feature_summary'] = {
            'time_domain': len(time_features),
            'frequency_domain': len(freq_features),
            'nonlinear': len(nonlinear_features)
        }
        
        print(f"  ✓ Total features extracted: {len(all_features)}")
        print(f"    - Time-domain: {len(time_features)}")
        print(f"    - Frequency-domain: {len(freq_features)}")
        print(f"    - Nonlinear: {len(nonlinear_features)}")
        
        # 4. Örnek özellik değerleri göster
        print("\n[4/4] Feature Examples (first IMF):")
        first_imf_features = {k: v for k, v in all_features.items() if 'IMF_1_' in k}
        for key in list(first_imf_features.keys())[:5]:
            print(f"  {key}: {first_imf_features[key]:.6f}")
        
        results['imfs'] = [imf.tolist() for imf in imfs]  # JSON için list'e çevir
        results['residue'] = residue.tolist()
        results['preprocessed_signal'] = preprocessed_signal.tolist()
        
        # Store arrays for visualization
        results['imfs_array'] = imfs
        results['residue_array'] = residue
        results['preprocessed_signal_array'] = preprocessed_signal
        
        return results
    
    def run(self) -> pd.DataFrame:
        """
        Tam pipeline'ı çalıştırır
        
        Returns:
            Özellik DataFrame'i
        """
        print("="*60)
        print("HYPERTENSION DETECTION PIPELINE")
        print("Based on: A computational intelligence tool for the detection")
        print("of hypertension using empirical mode decomposition")
        print("="*60)
        
        # Verileri yükle/indir
        print("\nLoading/Downloading ECG samples...")
        data_samples = self.downloader.load_samples()
        
        # Her örneği işle
        all_results = []
        feature_data = []
        
        for label, sample_data in data_samples.items():
            signal = sample_data['signal']
            metadata = sample_data['metadata']
            
            # Örneği işle
            result = self.process_sample(label, signal, metadata)
            all_results.append(result)
            
            # Özellikleri DataFrame için hazırla
            feature_row = {'label': label}
            feature_row.update(result['features'])
            feature_data.append(feature_row)
            
            # Sonuçları JSON'a kaydet
            result_file = self.output_dir / f"{label}_results.json"
            with open(result_file, 'w') as f:
                json.dump({
                    'label': result['label'],
                    'metadata': result['metadata'],
                    'feature_summary': result['feature_summary'],
                    'features': result['features'],
                    # Signal'ları kaydetme (çok büyük)
                }, f, indent=2)
            print(f"\n  ✓ Results saved to: {result_file}")
        
        # Özellik DataFrame'i oluştur
        features_df = pd.DataFrame(feature_data)
        features_file = self.output_dir / "features.csv"
        features_df.to_csv(features_file, index=False)
        print(f"\n✓ Features DataFrame saved to: {features_file}")
        
        # Görselleştirmeler oluştur
        print("\n" + "="*60)
        print("GENERATING VISUALIZATIONS")
        print("="*60)
        
        # ECG comparison plot
        normal_result = next((r for r in all_results if r['label'] == 'normal'), None)
        hpt_result = next((r for r in all_results if r['label'] == 'hypertension'), None)
        
        if normal_result and hpt_result:
            original_normal = data_samples['normal']['signal']
            original_hpt = data_samples['hypertension']['signal']
            self.visualizer.plot_ecg_comparison(
                original_normal[:2000], 
                original_hpt[:2000], 
                sampling_rate=128
            )
        
        # IMF decomposition plots
        for result in all_results:
            if 'imfs_array' in result:
                self.visualizer.plot_imf_decomposition(
                    result['imfs_array'],
                    result['residue_array'],
                    result['label'],
                    sampling_rate=128
                )
        
        # Feature comparison table
        self._create_feature_comparison_table(features_df)
        
        # Özet rapor
        print("\n" + "="*60)
        print("PIPELINE SUMMARY")
        print("="*60)
        print(f"\nProcessed samples: {len(all_results)}")
        for result in all_results:
            print(f"\n{result['label'].upper()}:")
            print(f"  Original length: {result['original_length']} samples")
            print(f"  Preprocessed length: {result['preprocessed_length']} samples")
            print(f"  Number of IMFs: {result['num_imfs']}")
            print(f"  Total features: {result['num_features']}")
            print(f"    - Time-domain: {result['feature_summary']['time_domain']}")
            print(f"    - Frequency-domain: {result['feature_summary']['frequency_domain']}")
            print(f"    - Nonlinear: {result['feature_summary']['nonlinear']}")
        
        return features_df
    
    def _create_feature_comparison_table(self, features_df: pd.DataFrame):
        """
        Feature karşılaştırma tablosu oluşturur ve kaydeder
        """
        # Feature comparison summary
        summary_data = []
        
        for feature in features_df.columns:
            if feature != 'label':
                normal_val = features_df[features_df['label'] == 'normal'][feature].values[0]
                hpt_val = features_df[features_df['label'] == 'hypertension'][feature].values[0]
                diff = abs(normal_val - hpt_val)
                diff_pct = (diff / abs(normal_val)) * 100 if normal_val != 0 else 0
                
                summary_data.append({
                    'Feature': feature,
                    'Normal': f"{normal_val:.6f}",
                    'Hypertension': f"{hpt_val:.6f}",
                    'Difference': f"{diff:.6f}",
                    'Difference %': f"{diff_pct:.2f}%"
                })
        
        summary_df = pd.DataFrame(summary_data)
        summary_file = self.output_dir / "feature_comparison.csv"
        summary_df.to_csv(summary_file, index=False)
        print(f"\n✓ Feature comparison table saved to: {summary_file}")
        
        # Print top 10 features with largest differences
        summary_df_sorted = summary_df.sort_values('Difference', key=lambda x: pd.to_numeric(x.str.replace('%', ''), errors='coerce'), ascending=False)
        print("\nTop 10 Features with Largest Differences:")
        print(summary_df_sorted.head(10).to_string(index=False))


if __name__ == "__main__":
    # Pipeline'ı çalıştır
    pipeline = HypertensionDetectionPipeline()
    features_df = pipeline.run()
    
    print("\n" + "="*60)
    print("FEATURES DATAFRAME")
    print("="*60)
    print(features_df.head())
    print(f"\nDataFrame shape: {features_df.shape}")

