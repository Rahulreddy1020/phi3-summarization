#!/usr/bin/env python3
"""
Evaluate fine-tuned Phi-3 model on test data.
"""

import argparse
import json
import yaml
from pathlib import Path
import torch

import sys
sys.path.append(str(Path(__file__).parent.parent / "src"))

from model.phi3_model import Phi3SummarizationModel
from data.dataset_processor import CaseSummDataProcessor
from utils.evaluation import SummarizationEvaluator
from peft import PeftModel


def load_config(config_path: str) -> dict:
    """Load configuration from YAML file."""
    with open(config_path, "r") as f:
        config = yaml.safe_load(f)
    return config


def load_fine_tuned_model(base_model_name: str, lora_path: str) -> Phi3SummarizationModel:
    """Load base model and apply fine-tuned LoRA weights."""
    print(f"Loading base model: {base_model_name}")
    
    phi3_model = Phi3SummarizationModel(base_model_name)
    phi3_model.load_model(use_4bit=True)
    
    print(f"Loading LoRA weights from: {lora_path}")
    phi3_model.peft_model = PeftModel.from_pretrained(
        phi3_model.model, 
        lora_path,
        torch_dtype=torch.float16
    )
    
    return phi3_model


def main():
    parser = argparse.ArgumentParser(description="Evaluate fine-tuned Phi-3 model")
    parser.add_argument("--model-path", required=True, help="Path to fine-tuned LoRA model")
    parser.add_argument("--config", default="configs/phi3_config.yaml", help="Config file")
    parser.add_argument("--max-samples", type=int, default=100, help="Max samples to evaluate")
    parser.add_argument("--output-file", help="Output file for results")
    
    args = parser.parse_args()
    
    # Load config
    config = load_config(args.config)
    
    # Load model
    model = load_fine_tuned_model(
        config["model"]["name"],
        args.model_path
    )
    
    # Load validation data
    data_processor = CaseSummDataProcessor(config["data"]["data_dir"])
    samples = data_processor.load_high_quality_samples(
        config["data"]["high_quality_samples_file"]
    )
    
    # Use validation split
    _, val_samples = data_processor.create_train_val_split(
        samples,
        val_ratio=config["data"]["val_ratio"],
        seed=config["data"]["seed"]
    )
    
    # Create dataset
    val_dataset = data_processor.create_dataset(val_samples)
    
    # Evaluate model
    evaluator = SummarizationEvaluator()
    results = evaluator.evaluate_model(model, val_dataset, args.max_samples)
    
    # Print results
    print("\n" + "="*50)
    print("EVALUATION RESULTS")
    print("="*50)
    
    for metric, score in results.items():
        if not metric.endswith("_std"):
            std_key = f"{metric}_std"
            std_score = results.get(std_key, 0)
            print(f"{metric}: {score:.4f} ± {std_score:.4f}")
    
    # Save results
    if args.output_file:
        with open(args.output_file, "w") as f:
            json.dump(results, f, indent=2)
        print(f"\nResults saved to {args.output_file}")


if __name__ == "__main__":
    main()