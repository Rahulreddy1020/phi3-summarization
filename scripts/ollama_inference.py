#!/usr/bin/env python3
"""
Generate summaries using Ollama-managed Phi-3 model.
"""

import argparse
import sys
from pathlib import Path

# Add src to path
sys.path.append(str(Path(__file__).parent.parent / "src"))

from utils.ollama_manager import OllamaManager


def main():
    parser = argparse.ArgumentParser(description="Generate summaries with Ollama")
    parser.add_argument("--model", default="phi3-legal-summary", help="Ollama model name")
    parser.add_argument("--input-text", help="Text to summarize")
    parser.add_argument("--input-file", help="File containing text to summarize")
    parser.add_argument("--output-file", help="Output file for summary")
    parser.add_argument("--list-models", action="store_true", help="List available models")
    
    args = parser.parse_args()
    
    # Initialize Ollama manager
    ollama = OllamaManager()
    
    if not ollama.check_ollama_running():
        print("❌ Ollama is not running. Please start it:")
        print("   ollama serve")
        return
    
    if args.list_models:
        models = ollama.list_models()
        print("Available models:")
        for model in models:
            print(f"  - {model.get('name', 'unknown')}")
        return
    
    # Get input text
    if args.input_text:
        input_text = args.input_text
    elif args.input_file:
        with open(args.input_file, "r") as f:
            input_text = f.read()
    else:
        print("Enter text to summarize (press Ctrl+D when done):")
        input_text = sys.stdin.read()
    
    # Create summarization prompt
    prompt = f"Summarize the following legal document:\n\n{input_text}"
    
    print(f"Generating summary with model '{args.model}'...")
    
    # Generate summary
    summary = ollama.chat_with_model(args.model, prompt)
    
    if not summary:
        print("❌ Failed to generate summary")
        return
    
    # Output result
    if args.output_file:
        with open(args.output_file, "w") as f:
            f.write(summary)
        print(f"✅ Summary saved to {args.output_file}")
    else:
        print("\n" + "="*50)
        print("GENERATED SUMMARY:")
        print("="*50)
        print(summary)
        print("="*50)


if __name__ == "__main__":
    main()