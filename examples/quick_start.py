#!/usr/bin/env python3
"""
Quick start example showing the complete AutoTrain workflow.
"""

def main():
    """Show the complete workflow."""
    
    print("""
🚀 Phi-3 Legal Summarization Quick Start Guide

Step 1: Install dependencies
    pip install -e .

Step 2: Get HuggingFace token
    - Go to https://huggingface.co/settings/tokens
    - Create a token with write access
    - Set: export HF_TOKEN=your_token_here

Step 3: Download and prepare data
    python scripts/setup_data.py
    python scripts/prepare_autotrain_data.py

Step 4: Configure training
    - Edit configs/autotrain_config.yaml
    - Set your username and preferences

Step 5: Train model
    python scripts/simple_train.py

Step 6: Test model
    python scripts/simple_inference.py --model-path output/model --input-text "Your legal text here"

That's it! AutoTrain handles all the complexity.
    """)


if __name__ == "__main__":
    main()