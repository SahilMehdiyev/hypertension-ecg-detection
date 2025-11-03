"""
Main Entry Point
Hypertension Detection from ECG Signals using EMD
"""

from src.pipeline import HypertensionDetectionPipeline


def main():

    print("Starting Hypertension Detection Pipeline...")
    
    pipeline = HypertensionDetectionPipeline(
        data_dir="data",
        output_dir="results"
    )
    
    features_df = pipeline.run()
    
    print("\n" + "="*60)
    print("Pipeline completed successfully!")
    print("="*60)
    print(f"\nFeatures extracted: {features_df.shape[1] - 1}")  # -1 for label column
    print(f"Samples processed: {features_df.shape[0]}")
    print("\nCheck 'results/' directory for detailed outputs.")


if __name__ == "__main__":
    main()
