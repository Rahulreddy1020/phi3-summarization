#!/usr/bin/env python3
"""
Download and prepare the CaseSumm dataset for fine-tuning.
"""

import os
import json
import pandas as pd
from datasets import load_dataset
from pathlib import Path
import argparse


def download_casesum_dataset(output_dir: str = "data"):
    """Download CaseSumm dataset from HuggingFace."""
    print("Downloading CaseSumm dataset...")
    
    # Create output directory
    Path(output_dir).mkdir(parents=True, exist_ok=True)
    
    # Load dataset from HuggingFace
    dataset = load_dataset("ChicagoHAI/CaseSumm")
    
    # Save dataset splits
    for split_name, split_data in dataset.items():
        print(f"Processing {split_name} split with {len(split_data)} examples...")
        
        # Convert to pandas for easier manipulation
        df = split_data.to_pandas()
        
        # Save as JSON for easy loading
        output_path = os.path.join(output_dir, f"{split_name}.json")
        df.to_json(output_path, orient="records", lines=True)
        
        print(f"Saved {split_name} to {output_path}")
    
    return dataset


def extract_high_quality_samples(dataset, output_dir: str = "data", max_samples: int = 1000):
    """Extract high-quality samples based on text length and complexity."""
    print(f"Extracting top {max_samples} high-quality samples...")
    
    # Get training split
    train_data = dataset["train"].to_pandas()
    
    # Filter for quality samples
    # Remove extremely short or long texts (outside reasonable bounds)
    train_data["text_length"] = train_data["text"].str.len()
    train_data["summary_length"] = train_data["summary"].str.len()
    
    # Filter reasonable lengths (adjust based on 4k context limit)
    filtered_data = train_data[
        (train_data["text_length"] >= 500) &  # Minimum meaningful length
        (train_data["text_length"] <= 12000) &  # Max for 4k context with summary
        (train_data["summary_length"] >= 50) &   # Minimum summary length
        (train_data["summary_length"] <= 1000)   # Maximum summary length
    ].copy()
    
    # Sort by text length for consistent selection
    filtered_data = filtered_data.sort_values("text_length")
    
    # Take samples from different length ranges for diversity
    high_quality_samples = []
    
    # Short texts (500-3000 chars)
    short_samples = filtered_data[filtered_data["text_length"] <= 3000].head(max_samples // 3)
    high_quality_samples.append(short_samples)
    
    # Medium texts (3000-8000 chars)
    medium_samples = filtered_data[
        (filtered_data["text_length"] > 3000) & 
        (filtered_data["text_length"] <= 8000)
    ].head(max_samples // 3)
    high_quality_samples.append(medium_samples)
    
    # Long texts (8000+ chars)
    long_samples = filtered_data[filtered_data["text_length"] > 8000].head(max_samples // 3)
    high_quality_samples.append(long_samples)
    
    # Combine samples
    final_samples = pd.concat(high_quality_samples, ignore_index=True)
    
    # Format for AutoTrain (text-target format)
    formatted_samples = []
    for _, row in final_samples.iterrows():
        # AutoTrain format: single text column with instruction + content
        prompt = f"""<|system|>
You are a legal document summarization expert. Create a concise, accurate summary of the following legal text.
<|user|>
Summarize the following legal document:

{row["text"]}
<|assistant|>
{row["summary"]}<|end|>"""
        
        formatted_samples.append({
            "text": prompt,
            "target": row["summary"],  # Keep target separate for validation
            "metadata": {
                "text_length": row["text_length"],
                "summary_length": row["summary_length"], 
                "case_id": row.get("id", "unknown")
            }
        })
    
    # Save formatted samples
    output_path = os.path.join(output_dir, "high_quality_samples.json")
    with open(output_path, "w") as f:
        json.dump(formatted_samples, f, indent=2)
    
    print(f"Extracted {len(formatted_samples)} high-quality samples to {output_path}")
    
    # Save sample for inspection
    sample_path = os.path.join(output_dir, "sample_preview.json")
    with open(sample_path, "w") as f:
        json.dump(formatted_samples[:5], f, indent=2)
    
    print(f"Sample preview saved to {sample_path}")
    
    return formatted_samples


def main():
    parser = argparse.ArgumentParser(description="Download and prepare CaseSumm dataset")
    parser.add_argument("--output-dir", default="data", help="Output directory for dataset")
    parser.add_argument("--max-samples", type=int, default=1000, help="Maximum samples to extract")
    
    args = parser.parse_args()
    
    # Download dataset
    dataset = download_casesum_dataset(args.output_dir)
    
    # Extract high-quality samples
    samples = extract_high_quality_samples(dataset, args.output_dir, args.max_samples)
    
    print(f"\nDataset preparation complete!")
    print(f"- Raw dataset saved in {args.output_dir}/")
    print(f"- {len(samples)} high-quality samples ready for training")
    print(f"- Sample preview available in {args.output_dir}/sample_preview.json")


if __name__ == "__main__":
    main()