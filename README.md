# LLM Fine-Tuning Lab

## Overview

This repository contains my experiments on parameter-efficient fine-tuning (PEFT) of Large Language Models (LLMs) using LoRA, QLoRA, and Unsloth.

The primary goal of this project is to understand and evaluate modern LLM fine-tuning techniques through hands-on experimentation, starting from instruction tuning and reasoning fine-tuning and gradually expanding toward model comparisons, evaluation methodologies, and quantization-aware workflows.

This repository is intended to evolve over time as additional models, datasets, training strategies, and evaluation pipelines are explored.

---

## Current Experiment

### Model

* Qwen2.5-3B-Instruct

### Fine-Tuning Method

* LoRA (Low-Rank Adaptation)
* QLoRA (4-bit Quantization)
* Unsloth Optimization

### Dataset

* ServiceNow-AI/R1-Distill-SFT

### Training Environment

* Google Colab
* NVIDIA T4 GPU

---

## Objectives

* Learn the complete LLM fine-tuning pipeline
* Understand LoRA and QLoRA workflows
* Experiment with instruction tuning and reasoning datasets
* Compare base and fine-tuned model behavior
* Build reusable evaluation pipelines
* Prepare a foundation for future quantization and model compression experiments

---

## Repository Structure

```text
llm-finetuning-lab/
│
├── README.md
├── requirements.txt
├── .gitignore
│
├── notebooks/
│   ├── qwen_r1_finetuning.ipynb
│   └── future_experiments/
│
├── configs/
│   └── experiment_configs/
│
├── evaluation/
│   ├── prompts.json
│   ├── comparison_results.csv
│   └── outputs/
│
├── docs/
│   ├── experiments.md
│   └── observations.md
│
└── models/
    └── README.md
```

---

## Fine-Tuning Pipeline

1. Load pre-trained instruction-tuned model
2. Load model in 4-bit quantized mode
3. Attach LoRA adapters to attention and MLP projection layers
4. Prepare instruction-following dataset
5. Fine-tune using SFTTrainer
6. Save LoRA adapters
7. Evaluate against the original base model

---

## LoRA Target Modules

The following modules are fine-tuned using LoRA:

```python
[
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "gate_proj",
    "up_proj",
    "down_proj",
]
```

---

## Evaluation Methodology

Evaluation is currently performed by comparing:

* Base Model Output
* Fine-Tuned Model Output

using unseen reasoning and arithmetic prompts.

The goal is to analyze:

* Correctness
* Reasoning quality
* Response structure
* Instruction-following behavior

Example evaluation prompt:

```text
A farmer has 120 chickens.
He sells 35 on Monday and 27 on Tuesday.
Then he buys 18 more chickens.
How many chickens does he have now?
```

---

## Current Observations

* Qwen2.5-3B-Instruct already performs strongly on simple arithmetic tasks.
* Fine-tuning improves response structure and explanation style.
* Simple evaluation prompts are often insufficient to reveal meaningful differences.
* Multi-step reasoning tasks provide a better assessment of fine-tuning effectiveness.

---

## Future Work

### Model Experiments

* Qwen2.5 Family
* Llama 3.x Models
* Gemma Models
* Mistral Models

### Dataset Experiments

* GSM8K
* MATH
* Alpaca
* Dolly
* Custom Instruction Datasets

### Fine-Tuning Experiments

* LoRA Rank Sensitivity
* Learning Rate Studies
* Dataset Size Studies
* Multi-Epoch Training
* Adapter Merging

### Evaluation Experiments

* Automated Accuracy Evaluation
* Benchmark Evaluation
* Perplexity Measurement
* Reasoning Benchmark Comparisons

### Quantization Experiments

* Post-Training Quantization
* Quantization-Aware Fine-Tuning
* AdaScale
* FlexRound
* AIMET-based Workflows

---

## Results

Results and observations from each experiment are documented in:

```text
docs/experiments.md
docs/observations.md
```

Evaluation outputs are stored under:

```text
evaluation/
```

---

## Requirements

Key libraries used in this project:

* transformers
* datasets
* trl
* peft
* unsloth
* accelerate
* bitsandbytes
* torch

Install dependencies using:

```bash
pip install -r requirements.txt
```

---

## Notes

This repository is intended as a long-term experimentation workspace for exploring LLM fine-tuning, evaluation, and model optimization techniques.

New experiments, datasets, models, and evaluation strategies will be added incrementally as the project evolves.
