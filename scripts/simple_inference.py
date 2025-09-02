#!/usr/bin/env python3
"""
Simple inference with fine-tuned Phi-3 model.
"""

import argparse
from transformers import AutoTokenizer, AutoModelForCausalLM
import torch


def load_model(model_path: str):
    """Load fine-tuned model and tokenizer."""
    print(f"Loading model from {model_path}...")
    
    tokenizer = AutoTokenizer.from_pretrained(model_path)
    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        torch_dtype=torch.float16,
        device_map="auto",
        trust_remote_code=True
    )
    
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    
    return model, tokenizer


def format_prompt(text: str) -> str:
    """Format text for summarization."""
    return f"""<|system|>
You are a legal document summarization expert. Create a concise, accurate summary of the following legal text.
<|user|>
Summarize the following legal document:

{text}
<|assistant|>
"""


def generate_summary(model, tokenizer, text: str, max_tokens: int = 512) -> str:
    """Generate summary for given text."""
    prompt = format_prompt(text)
    
    inputs = tokenizer(
        prompt,
        return_tensors="pt",
        max_length=3584,  # Leave room for generation
        truncation=True
    ).to(model.device)
    
    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=max_tokens,
            do_sample=True,
            temperature=0.7,
            top_p=0.9,
            pad_token_id=tokenizer.eos_token_id
        )
    
    # Decode only the generated part
    generated_text = tokenizer.decode(
        outputs[0][inputs["input_ids"].shape[1]:], 
        skip_special_tokens=True
    )
    
    return generated_text.strip()


def main():
    parser = argparse.ArgumentParser(description="Generate summaries with fine-tuned Phi-3")
    parser.add_argument("--model-path", required=True, help="Path to fine-tuned model")
    parser.add_argument("--input-text", help="Text to summarize")
    parser.add_argument("--input-file", help="File containing text to summarize")
    parser.add_argument("--output-file", help="Output file for summary")
    parser.add_argument("--max-tokens", type=int, default=512, help="Max tokens to generate")
    
    args = parser.parse_args()
    
    # Load model
    model, tokenizer = load_model(args.model_path)
    
    # Get input text
    if args.input_text:
        input_text = args.input_text
    elif args.input_file:
        with open(args.input_file, "r") as f:
            input_text = f.read()
    else:
        print("Enter text to summarize (press Ctrl+D when done):")
        import sys
        input_text = sys.stdin.read()
    
    print("Generating summary...")
    
    # Generate summary
    summary = generate_summary(model, tokenizer, input_text, args.max_tokens)
    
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