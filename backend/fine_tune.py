"""
Agentic RAG Model Selection, Fine-Tuning, and Inference Optimization Strategy.

This script outlines the technical strategy and provides a complete, runnable PyTorch
and Hugging Face script for fine-tuning an open-source Large Language Model (e.g., Llama-3-8B
or Qwen-2.5-7B) on the SQuAD v2 dataset for our Agentic Routing and QA tasks.

================================================================================
1. MODEL SELECTION STRATEGY
================================================================================
We evaluate three model tiers based on cost, latency, and instruction-following accuracy:
- Tier 1 (Cloud APIs): Gemini 1.5 Flash. Best for rapid development, native tool-use,
  low cost, and huge context (1M+ tokens).
- Tier 2 (On-Premises High Performance): Qwen-2.5-7B-Instruct / Llama-3-8B-Instruct.
  Excellent instruction following, native JSON schema support, and highly cost-effective
  when self-hosted on a single GPU.
- Tier 3 (Edge/Low-Resource): Phi-3-medium (3.8B). Best for low-power edge devices,
  quantizable to 4-bit with minimal accuracy loss.

RECOMMENDED CHOICE FOR SELF-HOSTED DEPLOYMENT: Qwen-2.5-7B-Instruct.
Justification: It scores higher than Llama-3-8B on multilingual tasks, has native support
for structured JSON generation, and is fully compatible with vLLM PagedAttention.

================================================================================
2. INFERENCE OPTIMIZATION & DEPLOYMENT STRATEGY
================================================================================
To minimize latency (Time to First Token - TTFT) and maximize throughput (Queries Per Second - QPS):
1. Serving Engine: vLLM (Virtual Large Language Model). vLLM leverages PagedAttention to
   reduce memory waste in the KV-cache, increasing serving capacity by up to 24x.
2. Quantization: 4-bit AWQ (Activation-aware Weight Quantization) or 8-bit FP8. Quantizing Qwen-2.5-7B
   to 4-bit reduces VRAM requirement from 15GB to 5.5GB, allowing hosting on low-cost T4 GPUs.
3. Batching: Continuous batching (dynamic iteration-level scheduling) enabled by default in vLLM.

================================================================================
3. QLORA FINE-TUNING IMPLEMENTATION
================================================================================
Below is the PyTorch implementation of the fine-tuning pipeline.
"""

import os
import pandas as pd
from typing import Dict, Any

# We use conditional imports so the API server does not crash if transformers/peft are not fully installed.
# To run this script for training, ensure you run: pip install transformers peft bitsandbytes datasets trl torch
try:
    import torch
    from transformers import (
        AutoModelForCausalLM,
        AutoTokenizer,
        BitsAndBytesConfig,
        TrainingArguments,
        DataCollatorForSeq2Seq
    )
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
    from datasets import Dataset
    from trl import SFTTrainer
except ImportError:
    # Set placeholders for document readability
    AutoModelForCausalLM = AutoTokenizer = BitsAndBytesConfig = TrainingArguments = DataCollatorForSeq2Seq = None
    LoraConfig = get_peft_model = prepare_model_for_kbit_training = Dataset = SFTTrainer = None


def format_squad_conversational(row: Dict[str, Any]) -> Dict[str, str]:
    """
    Formats SQuAD v2 rows into conversational messages for instruction-following models.
    Guides the model to output a structured JSON containing routing and answer.
    """
    context = str(row.get("retrieval_context", ""))
    query = str(row.get("user_query", ""))
    is_unans = bool(row.get("is_unanswerable", False))
    gt_ans = str(row.get("ground_truth_answer", "")) if not is_unans else ""

    system_prompt = (
        "You are an Agentic RAG assistant. Determine if the query is answerable "
        "solely from the context. Respond in JSON with keys 'is_unanswerable' (bool) "
        "and 'answer' (string)."
    )
    
    user_prompt = f"Context: {context}\nQuery: {query}"
    
    # Expected structured output
    response_json = {
        "is_unanswerable": is_unans,
        "answer": gt_ans if not is_unans else "I am sorry, but the provided context does not contain enough information to answer your query."
    }
    import json
    response_text = json.dumps(response_json, ensure_ascii=False)

    # Llama-3 / Qwen ChatML format
    formatted_text = f"<|im_start|>system\n{system_prompt}<|im_end|>\n"
    formatted_text += f"<|im_start|>user\n{user_prompt}<|im_end|>\n"
    formatted_text += f"<|im_start|>assistant\n{response_text}<|im_end|>"
    
    return {"text": formatted_text}


def run_training_pipeline(csv_path: str, model_id: str = "Qwen/Qwen2.5-7B-Instruct", output_dir: str = "./results"):
    """
    Executes the QLoRA parameter-efficient fine-tuning pipeline in PyTorch.
    """
    if AutoModelForCausalLM is None:
        print("Error: Hugging Face libraries (transformers, peft, trl) are required to run this training pipeline.")
        print("Install them using: pip install transformers peft bitsandbytes datasets trl")
        return

    print(f"Loading dataset from {csv_path}...")
    df = pd.read_csv(csv_path, encoding="utf-8")
    
    # Convert dataframe to Hugging Face Dataset
    dataset = Dataset.from_pandas(df)
    dataset = dataset.map(format_squad_conversational)
    
    # Split into train/validation
    split_dataset = dataset.train_test_split(test_size=0.05, seed=42)
    train_data = split_dataset["train"]
    val_data = split_dataset["test"]

    print("Configuring bitsandbytes 4-bit quantization config...")
    # Quantize base model to 4-bit to save VRAM
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.float16,
        bnb_4bit_use_double_quant=True
    )

    print(f"Loading base model: {model_id}...")
    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        quantization_config=bnb_config,
        device_map="auto",
        trust_remote_code=True
    )
    model.config.use_cache = False  # Required for gradient checkpointing
    model = prepare_model_for_kbit_training(model)

    print("Loading tokenizer...")
    tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
    tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"

    print("Configuring LoRA (Low-Rank Adaptation)...")
    # Targets all linear layers for maximum fine-tuning capacity
    lora_config = LoraConfig(
        r=16,
        lora_alpha=32,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM"
    )
    
    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()

    print("Setting up training hyperparameters...")
    training_args = TrainingArguments(
        output_dir=output_dir,
        num_train_epochs=3,
        per_device_train_batch_size=4,
        gradient_accumulation_steps=4,
        evaluation_strategy="steps",
        eval_steps=100,
        logging_steps=10,
        learning_rate=2e-4,
        fp16=True,
        weight_decay=0.01,
        warmup_ratio=0.03,
        lr_scheduler_type="cosine",
        save_strategy="steps",
        save_steps=200,
        save_total_limit=2,
        gradient_checkpointing=True,
        report_to="tensorboard"
    )

    print("Starting SFTTrainer...")
    trainer = SFTTrainer(
        model=model,
        train_dataset=train_data,
        eval_dataset=val_data,
        peft_config=lora_config,
        dataset_text_field="text",
        max_seq_length=1024,
        tokenizer=tokenizer,
        args=training_args,
        data_collator=DataCollatorForSeq2Seq(tokenizer, pad_to_multiple_of=8, return_tensors="pt", padding=True)
    )

    trainer.train()
    
    print("Fine-tuning completed. Saving adapter weights...")
    model.save_pretrained(os.path.join(output_dir, "lora_adapters"))
    tokenizer.save_pretrained(os.path.join(output_dir, "lora_adapters"))
    print("Adapters saved successfully.")


if __name__ == "__main__":
    # If run directly, explain strategy and print configuration info
    print("=" * 60)
    print("RAG FINE-TUNING PIPELINE STRATEGY")
    print("=" * 60)
    print("To launch the PyTorch QLoRA pipeline, run:")
    print("  python backend/fine_tune.py --train")
    
    import sys
    if "--train" in sys.argv:
        csv_file = os.path.join(os.path.dirname(os.path.dirname(__file__)), "rag_agentic_intelligence_corpus_v1_2026.csv.csv")
        run_training_pipeline(csv_file)
