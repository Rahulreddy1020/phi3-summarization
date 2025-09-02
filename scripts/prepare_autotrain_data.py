#!/usr/bin/env python3
"""
Prepare data in AutoTrain format for fine-tuning.
"""

import json
import pandas as pd
from datasets import Dataset
from sklearn.model_selection import train_test_split
import argparse
from pathlib import Path


def load_samples(data_file: str):
    """Load processed samples."""
    with open(data_file, "r") as f:
        samples = json.load(f)
    return samples


def create_autotrain_format(samples, test_size=0.1, seed=42):
    """Convert samples to AutoTrain format."""
    
    # Extract text and target
    texts = []
    targets = []
    
    for sample in samples:
        texts.append(sample["text"])
        targets.append(sample["target"])
    
    # Create train/validation split
    train_texts, val_texts, train_targets, val_targets = train_test_split(
        texts, targets, test_size=test_size, random_state=seed
    )
    
    # Create datasets
    train_data = {"text": train_texts, "target": train_targets}
    val_data = {"text": val_texts, "target": val_targets}
    
    train_dataset = Dataset.from_dict(train_data)
    val_dataset = Dataset.from_dict(val_data)
    
    return train_dataset, val_dataset


def save_autotrain_data(train_dataset, val_dataset, output_dir):
    """Save data in AutoTrain format."""
    output_path = Path(output_dir) / "autotrain_format"
    output_path.mkdir(parents=True, exist_ok=True)
    
    # Save as parquet files (AutoTrain preferred format)
    train_dataset.to_parquet(output_path / "train.parquet")
    val_dataset.to_parquet(output_path / "validation.parquet")
    
    # Also save as JSONL for inspection
    train_dataset.to_json(output_path / "train.jsonl")
    val_dataset.to_json(output_path / "validation.jsonl")
    
    print(f"✅ AutoTrain data saved to {output_path}")
    print(f"   Train samples: {len(train_dataset)}")
    print(f"   Validation samples: {len(val_dataset)}")
    
    return output_path


def main():
    parser = argparse.ArgumentParser(description="Prepare AutoTrain data")
    parser.add_argument("--input", default="data/high_quality_samples.json", help="Input samples file")
    parser.add_argument("--output", default="data", help="Output directory")
    parser.add_argument("--test-size", type=float, default=0.1, help="Validation split ratio")
    
    args = parser.parse_args()
    
    print("Loading samples...")
    samples = load_samples(args.input)
    
    print("Creating AutoTrain format...")
    train_dataset, val_dataset = create_autotrain_format(
        samples, 
        test_size=args.test_size
    )
    
    print("Saving datasets...")
    output_path = save_autotrain_data(train_dataset, val_dataset, args.output)
    
    print(f"""
🎉 Data preparation complete!

Next steps:
1. Update configs/autotrain_config.yaml with data_path: {output_path}
2. Set your HuggingFace token: export HF_TOKEN=your_token
3. Run training: python scripts/simple_train.py
    """)


if __name__ == "__main__":
    main()