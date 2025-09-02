# Phi-3 8B Summarization Fine-tuning

A complete pipeline for fine-tuning Microsoft's Phi-3 8B model on the CaseSumm dataset for legal document summarization. This project uses human-evaluated, high-quality text-summary pairs from U.S. Supreme Court opinions.

## Features

- **High-Quality Dataset**: Uses CaseSumm with 25.6K Supreme Court opinions and human-evaluated summaries
- **Efficient Training**: LoRA fine-tuning with 4-bit quantization for resource efficiency  
- **4K Context Support**: Optimized for Phi-3's 4096 token context window
- **Portable Setup**: Works across different machines with proper packaging
- **Evaluation Tools**: Built-in ROUGE scoring and model evaluation

## Quick Start

### Option 1: Ollama (Recommended - Easiest)

```bash
# 1. Install Ollama
curl -fsSL https://ollama.ai/install.sh | sh

# 2. Start Ollama service
ollama serve  # Keep running in background

# 3. Clone and setup
git clone <repository-url>
cd phi3_summarization
pip install -e .

# 4. Deploy model to Ollama
python scripts/setup_ollama.py

# 5. Start summarizing!
ollama run phi3-legal-summary
# or
python scripts/ollama_inference.py --input-file document.txt
```

### Option 2: Direct PyTorch Training

```bash
# Clone and install
git clone <repository-url>
cd phi3_summarization
pip install -e .

# Download dataset (requires ~2GB)
python scripts/setup_data.py

# Fine-tune on legal data
python scripts/train.py --config configs/phi3_config.yaml

# Generate summaries with fine-tuned model
python scripts/inference.py --model-path ./models/phi3-casesum-lora --input-file document.txt
```

## Training Pipeline

1. **Data Processing**: Extracts high-quality samples filtered by context length
2. **Model Setup**: Loads Phi-3 8B with 4-bit quantization and LoRA configuration
3. **Fine-tuning**: Efficient training with gradient checkpointing and mixed precision
4. **Evaluation**: ROUGE scoring on validation set

## Project Structure

```
phi3_summarization/
├── src/
│   ├── data/          # Dataset processing and utilities
│   ├── model/         # Phi-3 model wrapper and LoRA setup
│   └── utils/         # Evaluation and helper functions
├── scripts/           # Main entry points
│   ├── setup_data.py  # Download and process dataset
│   ├── train.py       # Fine-tuning script
│   ├── inference.py   # Generate summaries
│   └── evaluate.py    # Model evaluation
├── configs/           # Training configurations
├── examples/          # Usage examples
├── data/             # Dataset storage (created on first run)
└── models/           # Model checkpoints (created during training)
```

## Advanced Usage

### Model Weight Management with Ollama

```bash
# Setup with fine-tuned weights
python scripts/setup_ollama.py --lora-path ./models/phi3-casesum-lora --model-name phi3-custom

# List available models
python scripts/ollama_inference.py --list-models

# Manage models
ollama list          # List all models
ollama rm model-name # Remove model
```

### Custom Training Configuration

Edit `configs/phi3_config.yaml` to adjust:
- LoRA parameters (rank, alpha, dropout)
- Training hyperparameters
- Context length limits
- Evaluation settings

### Evaluation

```bash
# Evaluate fine-tuned model
python scripts/evaluate.py --model-path ./models/phi3-casesum-lora --max-samples 200

# Compare multiple models
python scripts/evaluate.py --model-path ./models/version1 --output-file results_v1.json
python scripts/evaluate.py --model-path ./models/version2 --output-file results_v2.json
```

### Batch Processing

**With Ollama (Recommended):**
```bash
# Process multiple documents efficiently
for file in documents/*.txt; do
  python scripts/ollama_inference.py \
    --model phi3-legal-summary \
    --input-file "$file" \
    --output-file "summaries/$(basename "$file" .txt)_summary.txt"
done
```

**With PyTorch:**
```bash
# Process multiple documents
for file in documents/*.txt; do
  python scripts/inference.py --model-path ./models/phi3-casesum-lora --input-file "$file" --output-file "summaries/$(basename "$file" .txt)_summary.txt"
done
```

## Requirements

- **Hardware**: CUDA-compatible GPU with 8GB+ VRAM (recommended)
- **Software**: Python 3.8+, CUDA 11.8+
- **Memory**: 16GB+ RAM for training, 8GB+ for inference
- **Storage**: ~5GB for models and dataset

## Dataset Information

The CaseSumm dataset contains:
- 25.6K U.S. Supreme Court legal opinions
- Official summaries dating back to 1815  
- Human expert evaluation and quality scoring
- Average document length: 8,000-12,000 characters
- Average summary length: 200-500 characters

## Performance

Expected ROUGE scores on validation set:
- ROUGE-1: 0.45-0.55
- ROUGE-2: 0.25-0.35  
- ROUGE-L: 0.40-0.50

Training time: 2-4 hours on RTX 4090, 6-8 hours on RTX 3080

## Troubleshooting

**Memory Issues**: Reduce batch size or use gradient checkpointing
**Context Length**: Adjust `max_context_length` in config for longer documents  
**Quality**: Increase training epochs or adjust LoRA parameters for better performance

## License

MIT License - See LICENSE file for details