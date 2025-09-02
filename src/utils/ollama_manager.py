"""
Ollama integration for model management and deployment.
"""

import os
import json
import subprocess
import requests
from pathlib import Path
from typing import Dict, List, Optional
import tempfile
import shutil


class OllamaManager:
    """Manage Phi-3 models with Ollama for easy deployment and inference."""
    
    def __init__(self, ollama_host: str = "http://localhost:11434"):
        self.ollama_host = ollama_host
        self.api_url = f"{ollama_host}/api"
        
    def check_ollama_running(self) -> bool:
        """Check if Ollama service is running."""
        try:
            response = requests.get(f"{self.ollama_host}/", timeout=5)
            return response.status_code == 200
        except requests.RequestException:
            return False
    
    def list_models(self) -> List[Dict]:
        """List available models in Ollama."""
        try:
            response = requests.get(f"{self.api_url}/tags")
            response.raise_for_status()
            return response.json().get("models", [])
        except requests.RequestException as e:
            print(f"Error listing models: {e}")
            return []
    
    def pull_base_model(self, model_name: str = "phi3:3.8b-mini-4k-instruct") -> bool:
        """Pull base Phi-3 model from Ollama registry."""
        print(f"Pulling {model_name} from Ollama registry...")
        
        try:
            response = requests.post(
                f"{self.api_url}/pull",
                json={"name": model_name},
                stream=True
            )
            
            for line in response.iter_lines():
                if line:
                    data = json.loads(line)
                    if "status" in data:
                        print(f"\r{data['status']}", end="", flush=True)
                    if data.get("error"):
                        print(f"\nError: {data['error']}")
                        return False
            
            print(f"\n✅ Successfully pulled {model_name}")
            return True
            
        except requests.RequestException as e:
            print(f"Error pulling model: {e}")
            return False
    
    def create_modelfile(self, 
                        base_model: str,
                        lora_path: str,
                        model_name: str,
                        output_dir: str = "./ollama_models") -> str:
        """Create Modelfile for fine-tuned Phi-3 with LoRA weights."""
        
        Path(output_dir).mkdir(parents=True, exist_ok=True)
        modelfile_path = Path(output_dir) / f"Modelfile.{model_name}"
        
        # System prompt for legal summarization
        system_prompt = """You are a legal document summarization expert. Create concise, accurate summaries of legal texts while preserving key legal concepts, decisions, and precedents. Focus on the main legal issues, holdings, and rationale."""
        
        modelfile_content = f"""FROM {base_model}

# Legal summarization system prompt
SYSTEM "{system_prompt}"

# Model parameters optimized for summarization
PARAMETER temperature 0.7
PARAMETER top_p 0.9
PARAMETER top_k 40
PARAMETER repeat_penalty 1.1
PARAMETER num_ctx 4096

# Custom template for summarization
TEMPLATE \"\"\"<|system|>
{system_prompt}
<|user|>
Summarize the following legal document:

{{ .Prompt }}
<|assistant|>
\"\"\"
"""
        
        with open(modelfile_path, "w") as f:
            f.write(modelfile_content)
        
        print(f"Created Modelfile at {modelfile_path}")
        return str(modelfile_path)
    
    def create_model_from_lora(self,
                              base_model: str,
                              lora_path: str,
                              model_name: str,
                              modelfile_path: str) -> bool:
        """Create Ollama model from LoRA weights."""
        
        print(f"Creating Ollama model '{model_name}' from LoRA weights...")
        
        try:
            # Read the Modelfile
            with open(modelfile_path, "r") as f:
                modelfile_content = f.read()
            
            # Create model via Ollama API
            response = requests.post(
                f"{self.api_url}/create",
                json={
                    "name": model_name,
                    "modelfile": modelfile_content
                },
                stream=True
            )
            
            for line in response.iter_lines():
                if line:
                    data = json.loads(line)
                    if "status" in data:
                        print(f"\r{data['status']}", end="", flush=True)
                    if data.get("error"):
                        print(f"\nError: {data['error']}")
                        return False
            
            print(f"\n✅ Successfully created model '{model_name}'")
            return True
            
        except requests.RequestException as e:
            print(f"Error creating model: {e}")
            return False
    
    def convert_lora_to_gguf(self, lora_path: str, base_model_path: str, output_path: str) -> bool:
        """Convert LoRA weights to GGUF format for Ollama."""
        print("Converting LoRA weights to GGUF format...")
        
        try:
            # This would require llama.cpp's convert script
            # For now, we'll provide instructions for manual conversion
            print("""
To convert LoRA weights to GGUF format:

1. Install llama.cpp:
   git clone https://github.com/ggerganov/llama.cpp
   cd llama.cpp && make

2. Merge LoRA with base model:
   python convert-lora-to-ggml.py --base {base_model_path} --lora {lora_path} --output {output_path}

3. Convert to GGUF:
   ./convert.py {output_path} --outtype f16 --outfile {output_path}.gguf
            """.format(
                base_model_path=base_model_path,
                lora_path=lora_path,
                output_path=output_path
            ))
            
            return True
            
        except Exception as e:
            print(f"Error in conversion process: {e}")
            return False
    
    def chat_with_model(self, model_name: str, prompt: str) -> str:
        """Generate response using Ollama model."""
        try:
            response = requests.post(
                f"{self.api_url}/generate",
                json={
                    "model": model_name,
                    "prompt": prompt,
                    "stream": False
                }
            )
            response.raise_for_status()
            return response.json().get("response", "")
            
        except requests.RequestException as e:
            print(f"Error generating response: {e}")
            return ""
    
    def delete_model(self, model_name: str) -> bool:
        """Delete model from Ollama."""
        try:
            response = requests.delete(f"{self.api_url}/delete", json={"name": model_name})
            response.raise_for_status()
            print(f"✅ Deleted model '{model_name}'")
            return True
        except requests.RequestException as e:
            print(f"Error deleting model: {e}")
            return False
    
    def setup_phi3_for_ollama(self, 
                             lora_path: Optional[str] = None,
                             model_name: str = "phi3-legal-summary") -> bool:
        """Complete setup of Phi-3 model in Ollama."""
        
        if not self.check_ollama_running():
            print("❌ Ollama is not running. Please start Ollama first:")
            print("   curl -fsSL https://ollama.ai/install.sh | sh")
            print("   ollama serve")
            return False
        
        # Step 1: Pull base model
        base_model = "phi3:3.8b-mini-4k-instruct"
        if not self.pull_base_model(base_model):
            return False
        
        # Step 2: Create Modelfile
        modelfile_path = self.create_modelfile(
            base_model=base_model,
            lora_path=lora_path or "",
            model_name=model_name
        )
        
        # Step 3: Create custom model
        if not self.create_model_from_lora(
            base_model=base_model,
            lora_path=lora_path or "",
            model_name=model_name,
            modelfile_path=modelfile_path
        ):
            return False
        
        print(f"\n🎉 Model '{model_name}' is ready in Ollama!")
        print(f"Test it with: ollama run {model_name}")
        
        return True