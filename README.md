# QLoRA Fine-Tuning with Llama 3.1 8B

Fine-tune Meta's Llama 3.1 8B Instruct on a custom instruction dataset using QLoRA (Quantized Low-Rank Adaptation) and [Unsloth](https://github.com/unslothai/unsloth) for 2x faster training with 60% less VRAM.

---

## Overview

This project demonstrates how to fine-tune a large language model on consumer hardware using QLoRA. By combining 4-bit quantization with LoRA adapters, the full Llama 3.1 8B model fits comfortably in 12GB of VRAM — making fine-tuning accessible on mid-range NVIDIA GPUs.

**Key techniques used:**

- **4-bit quantization** via `bitsandbytes` — reduces model memory from ~16GB to ~6GB VRAM
- **LoRA adapters** — only ~0.5% of parameters are trained, keeping the base model frozen
- **Gradient checkpointing** — reduces VRAM usage during the backward pass
- **8-bit AdamW optimizer** — compressed optimizer states for further memory savings
- **Gradient accumulation** — simulates a larger batch size without extra VRAM

---

## Hardware Requirements

| Component | Minimum | Used in this project |
|---|---|---|
| GPU VRAM | 8 GB | 12 GB (NVIDIA RTX 5070 Ti) |
| RAM | 16 GB | 24 GB |
| Storage | 10 GB free | SSD recommended |

> **Note:** This project is NVIDIA CUDA only. It is not compatible with AMD GPUs or Apple Silicon. For Mac M-series, see [MLX-LM](https://github.com/ml-explore/mlx-examples/tree/main/llms/mlx_lm).

---

## Installation

**1. Create and activate a virtual environment**

```bash
python -m venv venv
venv\Scripts\activate      # Windows
# source venv/bin/activate  # Linux/Mac
```

**2. Install PyTorch with CUDA 12.8 support**

```bash
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu128
```

**3. Install project dependencies**

```bash
pip install unsloth
pip install trl datasets transformers
```

**4. Verify GPU detection**

```python
import torch
print(torch.cuda.is_available())       # True
print(torch.cuda.get_device_name(0))   # NVIDIA GeForce RTX 5070 Ti
```

---

## Project Structure

```
qlora-llama/
├── qlora_llama31_8b.py     # Main training script
├── lora_model/             # Saved LoRA adapters (~100MB, generated after training)
│   ├── adapter_config.json
│   └── adapter_model.safetensors
├── outputs/                # Training checkpoints
│   └── checkpoint-60/
└── README.md
```

---

## Training

Run the main script to start fine-tuning:

```bash
python qlora_llama31_8b.py
```

The script will:

1. Download `unsloth/Meta-Llama-3.1-8B-Instruct` (~4GB on first run)
2. Load the model in 4-bit quantization
3. Attach LoRA adapters (r=16, targeting attention and feed-forward layers)
4. Load and format the [Alpaca-Cleaned](https://huggingface.co/datasets/yahma/alpaca-cleaned) dataset (52k examples)
5. Train for 60 steps (~10 minutes on RTX 5070 Ti)
6. Save LoRA adapters to `./lora_model`

**Expected training output:**

```
Initializing Training...
Unsloth - 2x faster free finetuning | Num GPUs used = 1
Trainable parameters = 41,943,040 of 8,072,204,288 (0.52% trained)

Step  1 | Loss: 1.683
Step 10 | Loss: 1.258
Step 30 | Loss: 1.021
Step 60 | Loss: 0.890
```

A decreasing loss indicates the model is learning correctly.

---

## Key Hyperparameters

| Parameter | Value | Notes |
|---|---|---|
| `r` (LoRA rank) | 16 | Controls adapter size. Higher = more capacity, more VRAM |
| `lora_alpha` | 16 | Scaling factor, keep equal to `r` |
| `load_in_4bit` | True | Core of QLoRA — 4x VRAM reduction |
| `learning_rate` | 2e-4 | Standard for QLoRA fine-tuning |
| `per_device_train_batch_size` | 2 | Safe for 12GB VRAM with 8B model |
| `gradient_accumulation_steps` | 4 | Effective batch size = 2 × 4 = 8 |
| `max_seq_length` | 2048 | Max token length per training example |
| `max_steps` | 60 | Quick test run — use `num_train_epochs=3` for real training |

---

## Inference

After training, test your fine-tuned model:

```python
from unsloth import FastLanguageModel
import torch

model, tokenizer = FastLanguageModel.from_pretrained(
    model_name = "lora_model",
    max_seq_length = 2048,
    load_in_4bit = True,
)
FastLanguageModel.for_inference(model)

prompt = """Below is an instruction that describes a task. Write a response that appropriately completes the request.

### Instruction:
Explain what overfitting is in machine learning.

### Input:

### Response:
"""

inputs = tokenizer([prompt], return_tensors="pt").to("cuda")
outputs = model.generate(**inputs, max_new_tokens=256, use_cache=True)
print(tokenizer.decode(outputs[0], skip_special_tokens=True))
```

---

## Using Your Own Dataset

Replace the Alpaca dataset with your own `.jsonl` or `.csv` data. Each example should follow the instruction-input-output format:

```json
{"instruction": "Your task description", "input": "Optional context", "output": "Expected response"}
```

Then update the data loading section in the script:

```python
dataset = load_dataset("json", data_files="my_dataset.jsonl", split="train")
```

**Recommended dataset sizes:**

| Goal | Minimum examples |
|---|---|
| Change tone / style | 100–300 |
| Learn a specific format | 300–500 |
| Domain knowledge | 500–2,000 |
| Complex behavior | 2,000+ |

Quality matters more than quantity — 500 well-crafted examples outperform 5,000 noisy ones.

---

## Saving Options

**Save LoRA adapters only (~100MB):**

```python
model.save_pretrained("lora_model")
tokenizer.save_pretrained("lora_model")
```

**Save merged model in float16 (~16GB, standalone):**

```python
model.save_pretrained_merged("final_model", tokenizer, save_method="merged_16bit")
```

**Save merged model in 4-bit quantized format (~4GB):**

```python
model.save_pretrained_merged("final_model_4bit", tokenizer, save_method="merged_4bit_forced")
```

---

## When to Use Fine-Tuning vs Alternatives

Fine-tuning is not always the right tool. Use this decision guide:

| Technique | When to use | Cost |
|---|---|---|
| **Prompt Engineering** | Adjust tone, format, role constraints | Free |
| **RAG** | Inject external knowledge, documents, real-time data | Low |
| **Fine-Tuning (this project)** | Consistent specialized behavior, domain reasoning, proprietary style | High |

Start with prompt engineering. Move to RAG when you need external knowledge. Use fine-tuning when neither gives consistent enough results.

---

## Tech Stack

- [Unsloth](https://github.com/unslothai/unsloth) — optimized QLoRA training engine
- [PyTorch](https://pytorch.org/) + CUDA 12.8 — deep learning framework
- [HuggingFace Transformers](https://huggingface.co/docs/transformers) — model loading and tokenization
- [TRL](https://huggingface.co/docs/trl) — `SFTTrainer` for supervised fine-tuning
- [bitsandbytes](https://github.com/TimDettmers/bitsandbytes) — 4-bit quantization and 8-bit optimizers
- [Alpaca-Cleaned](https://huggingface.co/datasets/yahma/alpaca-cleaned) — training dataset

---

## References

- [QLoRA paper](https://arxiv.org/abs/2305.14314) — Dettmers et al., 2023
- [LoRA paper](https://arxiv.org/abs/2106.09685) — Hu et al., 2021
- [Unsloth documentation](https://docs.unsloth.ai)
- [Meta Llama 3.1](https://huggingface.co/meta-llama/Meta-Llama-3.1-8B-Instruct)
