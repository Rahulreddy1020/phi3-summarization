#!/usr/bin/env python3
"""
Run inference with fine-tuned Phi-3 model for summarization.
"""

import argparse
import yaml
from pathlib import Path
from peft import PeftModel
import torch

import sys
sys.path.append(str(Path(__file__).parent.parent / "src"))

from model.phi3_model import Phi3SummarizationModel


def load_fine_tuned_model(base_model_name: str, lora_path: str) -> Phi3SummarizationModel:
    """Load base model and apply fine-tuned LoRA weights."""
    print(f"Loading base model: {base_model_name}")
    
    # Load base model
    phi3_model = Phi3SummarizationModel(base_model_name)
    phi3_model.load_model(use_4bit=True)
    
    print(f"Loading LoRA weights from: {lora_path}")
    
    # Load LoRA weights
    phi3_model.peft_model = PeftModel.from_pretrained(
        phi3_model.model, 
        lora_path,
        torch_dtype=torch.float16
    )
    
    return phi3_model


def main():
    parser = argparse.ArgumentParser(description="Generate summaries with fine-tuned Phi-3")
    parser.add_argument("--model-path", required=True, help="Path to fine-tuned LoRA model")
    parser.add_argument("--config", default="configs/phi3_config.yaml", help="Config file")
    parser.add_argument("--input-text", help="Text to summarize")
    parser.add_argument("--input-file", help="File containing text to summarize")
    parser.add_argument("--output-file", help="Output file for summary")
    parser.add_argument("--max-tokens", type=int, default=512, help="Max tokens to generate")
    
    args = parser.parse_args()
    
    # Load config
    config = load_config(args.config)
    
    # Load model
    model = load_fine_tuned_model(
        config["model"]["name"],
        args.model_path
    )
    
    # Get input text
    if args.input_text:
        input_text = args.input_text
    elif args.input_file:
        with open(args.input_file, "r") as f:
            input_text = f.read()
    else:
        # Interactive mode
        print("Enter text to summarize (press Ctrl+D when done):")
        input_text = sys.stdin.read()
    
    print("Generating summary...")
    
    # Generate summary
    summary = model.generate_summary(
        input_text, 
        max_new_tokens=args.max_tokens
    )
    
    # Output result
    if args.output_file:
        with open(args.output_file, "w") as f:
            f.write(summary)
        print(f"Summary saved to {args.output_file}")
    else:
        print("\n" + "="*50)
        print("GENERATED SUMMARY:")
        print("="*50)
        print(summary)
        print("="*50)


if __name__ == "__main__":
    main()