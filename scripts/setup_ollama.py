#!/usr/bin/env python3
"""
Setup Phi-3 model with Ollama for easy deployment and inference.
"""

import argparse
import sys
from pathlib import Path

# Add src to path
sys.path.append(str(Path(__file__).parent.parent / "src"))

from utils.ollama_manager import OllamaManager


def install_ollama():
    """Instructions for installing Ollama."""
    print("""
🚀 Installing Ollama (one-time setup):

macOS/Linux:
  curl -fsSL https://ollama.ai/install.sh | sh

Windows:
  Download from https://ollama.ai/download

After installation:
  1. Open a new terminal
  2. Run: ollama serve
  3. Keep this running in the background
    """)


def main():
    parser = argparse.ArgumentParser(description="Setup Phi-3 with Ollama")
    parser.add_argument("--lora-path", help="Path to fine-tuned LoRA weights")
    parser.add_argument("--model-name", default="phi3-legal-summary", help="Custom model name")
    parser.add_argument("--install-ollama", action="store_true", help="Show Ollama installation instructions")
    
    args = parser.parse_args()
    
    if args.install_ollama:
        install_ollama()
        return
    
    # Initialize Ollama manager
    ollama = OllamaManager()
    
    # Check if Ollama is running
    if not ollama.check_ollama_running():
        print("❌ Ollama not running. Starting setup...")
        install_ollama()
        print("\n⚠️  Please start Ollama first, then re-run this script.")
        return
    
    print("✅ Ollama is running")
    
    # Setup the model
    success = ollama.setup_phi3_for_ollama(
        lora_path=args.lora_path,
        model_name=args.model_name
    )
    
    if success:
        print(f"\n🎉 Success! Your model '{args.model_name}' is ready.")
        print(f"\nUsage:")
        print(f"  ollama run {args.model_name}")
        print(f"  # or")
        print(f"  python scripts/ollama_inference.py --model {args.model_name}")
        
        # Test the model
        print(f"\n🧪 Testing model...")
        test_prompt = "Summarize: A legal dispute arose regarding contract interpretation and damages."
        
        response = ollama.chat_with_model(args.model_name, test_prompt)
        if response:
            print(f"✅ Test successful!")
            print(f"Response: {response[:100]}...")
        else:
            print("⚠️  Test failed - but model is installed")
    else:
        print("❌ Setup failed. Check the errors above.")


if __name__ == "__main__":
    main()