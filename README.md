# LLM Fine-Tuning with Unsloth and Ollama

This project demonstrates how to fine-tune a language model using Unsloth and deploy it with Ollama. The implementation focuses on training a model for JSON extraction tasks from HTML content.

## Project Overview

This repository contains:

- **fine_tuning.ipynb**: Jupyter notebook with the complete fine-tuning pipeline
- **Modelfile**: Ollama configuration file for running the fine-tuned model

## Features

- Fine-tuning Phi-3-mini-4k-instruct model using Unsloth
- LoRA (Low-Rank Adaptation) for efficient training
- JSON extraction from HTML product information
- GGUF model export for Ollama compatibility
- Optimized training parameters for GPU efficiency

## Requirements

The notebook installs the following dependencies:

```bash
pip install unsloth trl peft accelerate bitsandbytes
```

## Model Details

- **Base Model**: `unsloth/Phi-3-mini-4k-instruct-bnb-4bit`
- **Training Method**: LoRA fine-tuning
- **Dataset**: JSON extraction dataset (500 samples)
- **Output Format**: GGUF quantized model (Q4_K_M)

## Training Configuration

- **LoRA Rank**: 64
- **LoRA Alpha**: 128
- **Batch Size**: 2 (with gradient accumulation of 4)
- **Learning Rate**: 2e-4
- **Epochs**: 3
- **Max Sequence Length**: 2048

## Usage

### 1. Fine-Tuning

Run the Jupyter notebook `fine_tuning.ipynb` to:

1. Load and prepare the dataset
2. Configure the model with LoRA adapters
3. Train the model
4. Test the fine-tuned model
5. Export to GGUF format

### 2. Ollama Deployment

Use the `Modelfile` to run the model with Ollama:

```bash
ollama create my-finetuned-model -f Modelfile
ollama run my-finetuned-model
```

## Model Configuration

The Modelfile includes:

- Temperature: 0.7
- Top-p: 0.9
- Custom chat template for user interactions
- Stop tokens for proper response termination

## Example Task

The model is trained to extract structured information from HTML product listings:

**Input:**

```html
<div class="product">
  <h2>iPad Air</h2>
  <span class="price">$1344</span><span class="category">audio</span
  ><span class="brand">Dell</span>
</div>
```

**Expected Output:**

```json
{
  "product": "iPad Air",
  "price": "$1344",
  "category": "audio",
  "brand": "Dell"
}
```

## Hardware Requirements

- CUDA-compatible GPU recommended
- Minimum 8GB VRAM for training
- The notebook includes GPU detection and optimization

## Credits

This project was created following the tutorial "EASIEST Way to Fine-Tune a LLM and Use It With Ollama" by **Tech with Tim** on YouTube. The implementation demonstrates the practical application of modern fine-tuning techniques using Unsloth's optimized framework.
