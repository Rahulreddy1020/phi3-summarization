# Ollama Integration Guide

This guide explains how to manage Phi-3 model weights using Ollama for easy deployment and inference.

## Why Ollama?

Ollama provides several advantages for model management:
- **Simple deployment**: One command to run models locally
- **Automatic weight management**: Handles model storage and loading
- **API access**: REST API for programmatic access
- **Memory optimization**: Efficient model loading/unloading
- **Cross-platform**: Works on macOS, Linux, and Windows

## Installation

### 1. Install Ollama

**macOS/Linux:**
```bash
curl -fsSL https://ollama.ai/install.sh | sh
```

**Windows:**
Download from [ollama.ai/download](https://ollama.ai/download)

### 2. Start Ollama Service

```bash
ollama serve
```
Keep this running in a separate terminal.

## Model Weight Management

### Option 1: Use Base Phi-3 Model (Quickest)

```bash
# Setup base Phi-3 model optimized for legal summarization
python scripts/setup_ollama.py

# Test it
ollama run phi3-legal-summary
```

### Option 2: Use Fine-tuned Weights

After training your model:

```bash
# Deploy fine-tuned model to Ollama
python scripts/setup_ollama.py --lora-path ./models/phi3-casesum-lora --model-name phi3-legal-custom

# Test fine-tuned model
ollama run phi3-legal-custom
```

### Option 3: Manual Model Management

```bash
# List available models
ollama list

# Pull base Phi-3
ollama pull phi3:3.8b-mini-4k-instruct

# Remove model
ollama rm model-name
```

## Model Weights Sources

### 1. HuggingFace Hub (Recommended)
```bash
# Ollama automatically pulls from HuggingFace
ollama pull phi3:3.8b-mini-4k-instruct
```

### 2. Fine-tuned Weights
After running `python scripts/train.py`, your LoRA weights are saved in:
```
./models/phi3-casesum-lora/
├── adapter_config.json
├── adapter_model.bin
└── tokenizer files...
```

### 3. Converting Weights for Ollama

For advanced users who want to convert PyTorch weights to GGUF:

```bash
# Install llama.cpp (one-time setup)
git clone https://github.com/ggerganov/llama.cpp
cd llama.cpp && make

# Convert LoRA to full model (example)
python convert-lora-to-ggml.py \
  --base microsoft/Phi-3-mini-4k-instruct \
  --lora ./models/phi3-casesum-lora \
  --output phi3-legal-merged.bin

# Convert to GGUF format
./convert.py phi3-legal-merged.bin --outtype f16 --outfile phi3-legal.gguf

# Import to Ollama
echo "FROM ./phi3-legal.gguf" > Modelfile
ollama create phi3-legal -f Modelfile
```

## Usage Examples

### 1. Command Line Interface

```bash
# Interactive mode
ollama run phi3-legal-summary

# One-shot summary
echo "Your legal text here" | ollama run phi3-legal-summary
```

### 2. Python API

```python
import requests

def summarize_with_ollama(text, model="phi3-legal-summary"):
    response = requests.post(
        "http://localhost:11434/api/generate",
        json={
            "model": model,
            "prompt": f"Summarize: {text}",
            "stream": False
        }
    )
    return response.json()["response"]

# Usage
summary = summarize_with_ollama("Your legal document text...")
```

### 3. Using Project Scripts

```bash
# List available models
python scripts/ollama_inference.py --list-models

# Summarize text
python scripts/ollama_inference.py --model phi3-legal-summary --input-file document.txt

# Batch processing
for file in documents/*.txt; do
  python scripts/ollama_inference.py \
    --model phi3-legal-summary \
    --input-file "$file" \
    --output-file "summaries/$(basename "$file" .txt)_summary.txt"
done
```

## Performance Comparison

| Method | Memory Usage | Speed | Setup Complexity |
|--------|-------------|-------|------------------|
| Direct PyTorch | 8-16GB VRAM | Fast | High |
| Ollama CPU | 8-16GB RAM | Medium | Low |
| Ollama GPU | 4-8GB VRAM | Fast | Low |

## Troubleshooting

### Ollama Not Running
```bash
# Check if running
curl http://localhost:11434/

# Start service
ollama serve
```

### Model Not Found
```bash
# List models
ollama list

# Pull missing model
ollama pull phi3:3.8b-mini-4k-instruct
```

### Memory Issues
```bash
# Configure memory limits in Ollama
export OLLAMA_MAX_LOADED_MODELS=1
export OLLAMA_NUM_PARALLEL=1
ollama serve
```

### Port Conflicts
```bash
# Change Ollama port
export OLLAMA_HOST=0.0.0.0:11435
ollama serve
```

## Advanced Configuration

### Custom Modelfile

Create `Modelfile` for custom behavior:

```dockerfile
FROM phi3:3.8b-mini-4k-instruct

# System prompt
SYSTEM "You are a legal summarization expert..."

# Parameters
PARAMETER temperature 0.7
PARAMETER top_p 0.9
PARAMETER num_ctx 4096

# Template
TEMPLATE """<|system|>
{{.System}}
<|user|>
Summarize: {{.Prompt}}
<|assistant|>
"""
```

Then create model:
```bash
ollama create phi3-custom -f Modelfile
```

## Deployment Options

### 1. Local Development
```bash
ollama serve  # Default: localhost:11434
```

### 2. Network Access
```bash
OLLAMA_HOST=0.0.0.0:11434 ollama serve
```

### 3. Docker Deployment
```bash
docker run -d -v ollama:/root/.ollama -p 11434:11434 --name ollama ollama/ollama
docker exec -it ollama ollama pull phi3:3.8b-mini-4k-instruct
```

This integration makes it easy to deploy your fine-tuned Phi-3 model anywhere with minimal setup!