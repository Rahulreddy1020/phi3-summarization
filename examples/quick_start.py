#!/usr/bin/env python3
"""
Quick start example for Phi-3 summarization.
"""

import sys
from pathlib import Path

# Add src to path
sys.path.append(str(Path(__file__).parent.parent / "src"))

from model.phi3_model import Phi3SummarizationModel


def main():
    """Quick start example."""
    
    # Sample legal text (excerpt)
    sample_text = """
    In this case, the Supreme Court addressed the fundamental question of whether 
    the Fourth Amendment's protection against unreasonable searches and seizures 
    applies to digital devices at international borders. The petitioner argued 
    that searching electronic devices without a warrant violates constitutional 
    rights, while the government maintained that border searches have historically 
    been exempt from warrant requirements. The case involves complex questions 
    of privacy, national security, and the evolving nature of digital technology 
    in law enforcement. The Court must balance individual privacy rights against 
    the government's legitimate interest in border security and immigration 
    enforcement.
    """
    
    print("Loading Phi-3 model...")
    
    # Initialize model (this will download if not cached)
    model = Phi3SummarizationModel()
    model.load_model(use_4bit=True)
    
    # For demonstration, we'll use the base model
    # In practice, you'd load your fine-tuned LoRA weights here
    
    print("Generating summary...")
    
    # Generate summary
    summary = model.generate_summary(sample_text, max_new_tokens=256)
    
    print("\n" + "="*50)
    print("ORIGINAL TEXT:")
    print("="*50)
    print(sample_text)
    
    print("\n" + "="*50)
    print("GENERATED SUMMARY:")
    print("="*50)
    print(summary)
    print("="*50)
    
    print("\nNOTE: This example uses the base Phi-3 model.")
    print("For best results, train on legal data using: python scripts/train.py")


if __name__ == "__main__":
    main()