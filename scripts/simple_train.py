#!/usr/bin/env python3
"""
Simple training with AutoTrain Advanced - replaces complex training pipeline.
"""

import os
import subprocess
import argparse
from pathlib import Path


def setup_autotrain_env():
    """Setup environment variables for AutoTrain."""
    print("Setting up AutoTrain environment...")
    
    # Check for HuggingFace token
    if not os.getenv("HF_TOKEN"):
        print("⚠️  HF_TOKEN not set. You'll need to:")
        print("   1. Get token from https://huggingface.co/settings/tokens")
        print("   2. Set: export HF_TOKEN=your_token_here")
        return False
    
    return True


def run_autotrain(config_path: str):
    """Run AutoTrain with specified config."""
    if not setup_autotrain_env():
        return False
    
    print(f"Starting AutoTrain with config: {config_path}")
    
    try:
        cmd = ["autotrain", "--config", config_path]
        subprocess.run(cmd, check=True)
        print("✅ Training completed successfully!")
        return True
    except subprocess.CalledProcessError as e:
        print(f"❌ Training failed: {e}")
        return False


def main():
    parser = argparse.ArgumentParser(description="Simple training with AutoTrain")
    parser.add_argument("--config", default="configs/autotrain_config.yaml", help="AutoTrain config file")
    
    args = parser.parse_args()
    
    if not Path(args.config).exists():
        print(f"❌ Config file not found: {args.config}")
        print("Create one based on configs/autotrain_config.yaml")
        return
    
    print("🚀 Starting Phi-3 fine-tuning with AutoTrain Advanced")
    success = run_autotrain(args.config)
    
    if success:
        print(f"""
🎉 Training completed!

Your fine-tuned model is ready. Next steps:
1. Find your model in the output directory
2. Test with: python scripts/simple_inference.py
3. Deploy to HuggingFace Hub if configured
        """)


if __name__ == "__main__":
    main()