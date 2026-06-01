# Notebooks

This folder contains the experiment notebooks for LLM fine-tuning and evaluation.

## Notebooks

### `SQL_LoRA_Llama.ipynb`

- SQL generation fine-tuning run using Unsloth + LoRA
- Base model: `unsloth/Llama-3.2-3B-Instruct`
- Uses the config file at `configs/experiment_configs/sql_lora_llama.yaml`
- Trains on a 5,000-example subset of `b-mc2/sql-create-context`

### `SQL_LoRA_Llama_V2.ipynb`

- Second SQL generation fine-tuning run using the same base model and pipeline
- Uses the config file at `configs/experiment_configs/sql_lora_llama_v2.yaml`
- Trains on a 20,000-example subset and uses an epoch-based schedule
- Saves to separate output and adapter paths so it does not overwrite V1 artifacts

### `LoRA_Qwen3B.ipynb`

- Earlier fine-tuning experiment for Qwen2.5-3B-Instruct
- Kept here as a reference notebook for the broader LoRA / QLoRA workflow

## Configuration

The SQL notebooks are config-driven and load YAML from `configs/experiment_configs/`.

Each YAML file contains:

- experiment metadata
- model and inference settings
- dataset source and sample size
- LoRA adapter settings
- training hyperparameters
- evaluation prompts

## Typical Workflow

1. Open the notebook you want to run.
2. Confirm the matching YAML file exists under `configs/experiment_configs/`.
3. Run the setup cells to install/import dependencies.
4. Load the config and inspect the resolved parameters.
5. Train the adapter.
6. Save the adapter and tokenizer.
7. Run the comparison prompts against the base and fine-tuned model.

## Notes

- The notebooks expect to be run from the repository environment so relative config paths resolve correctly.
- The SQL notebooks use separate output directories and adapter directories for V1 and V2.
- If you add another notebook, create a matching YAML file and keep the notebook name in sync with the config name.
