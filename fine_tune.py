import os
import torch
from datasets import load_dataset
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
)
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from trl import SFTTrainer, SFTConfig

def train():
    # ------------------ CONFIGURATION ------------------
    # You can change the model ID here. unsloth/llama-3-8b-Instruct is recommended
    # as it's non-gated (doesn't require HF token to download) and optimized.
    model_id = "unsloth/llama-3-8b-Instruct"
    dataset_path = os.path.join("dataset", "cleaned_dataset.jsonl")
    output_dir = "./llama3_code_alpaca_lora"
    
    print(f"Base Model: {model_id}")
    print(f"Dataset Path: {dataset_path}")
    print(f"Output Directory: {output_dir}")
    
    # Check if GPU is available
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device.upper()}")
    
    # ------------------ TOKENIZER ------------------
    print("Loading tokenizer...")
    tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
    tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right" # Important for decoder-only models
    
    # ------------------ MODEL LOADING (WITH QLORA IF GPU) ------------------
    if device == "cuda":
        print("Loading model in 4-bit precision (QLoRA)...")
        # Check GPU compute capability to decide bfloat16 vs float16
        compute_dtype = torch.float16
        if torch.cuda.is_bf16_supported():
            compute_dtype = torch.bfloat16
            print("GPU supports bfloat16. Using bfloat16 for training.")
        else:
            print("GPU does not support bfloat16. Using float16 for training.")
            
        bnb_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=compute_dtype
        )
        
        model = AutoModelForCausalLM.from_pretrained(
            model_id,
            quantization_config=bnb_config,
            device_map="auto",
            torch_dtype=compute_dtype,
            trust_remote_code=True
        )
        
        # Prepare model for k-bit training (gradient checkpointing support, casting layers, etc.)
        model = prepare_model_for_kbit_training(model)
    else:
        print("WARNING: CUDA is not available. Loading model in float32 on CPU. This will be extremely slow.")
        model = AutoModelForCausalLM.from_pretrained(
            model_id,
            device_map="cpu",
            torch_dtype=torch.float32,
            trust_remote_code=True
        )
        
    # ------------------ LORA CONFIGURATION ------------------
    print("Configuring LoRA...")
    peft_config = LoraConfig(
        r=16, # Rank
        lora_alpha=32, # Scaling factor
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM"
    )
    
    # Wrap model with LoRA layers
    model = get_peft_model(model, peft_config)
    model.print_trainable_parameters()
    
    # ------------------ DATASET LOADING ------------------
    print("Loading dataset...")
    # Load dataset directly from jsonl file
    dataset = load_dataset("json", data_files=dataset_path, split="train")
    
    # ------------------ PROMPT TEMPLATE FORMATTING ------------------
    # Format according to LLaMA 3 Instruct template style
    def format_prompts(batch):
        formatted_texts = []
        for instruction, response in zip(batch["instruction"], batch["response"]):
            text = (
                "<|begin_of_text|><|start_header_id|>user<|end_header_id|>\n\n"
                f"{instruction}<|eot_id|>\n"
                "<|start_header_id|>assistant<|end_header_id|>\n\n"
                f"{response}<|eot_id|>"
            )
            formatted_texts.append(text)
        return {"text": formatted_texts}
    
    # Map the formatting function to the dataset
    dataset = dataset.map(format_prompts, batched=True)
    print("Dataset formatted successfully. Sample prompt:")
    print(dataset[0]["text"])
    
    # ------------------ TRAINING ARGUMENTS ------------------
    print("Configuring training arguments...")
    training_args = SFTConfig(
        output_dir=output_dir,
        num_train_epochs=1, # Change this to 3 or more for full training
        per_device_train_batch_size=2, # Adjust based on your GPU VRAM
        gradient_accumulation_steps=4,
        optim="paged_adamw_32bit" if device == "cuda" else "adamw_torch",
        save_steps=100,
        logging_steps=10,
        learning_rate=2e-4,
        fp16=not torch.cuda.is_bf16_supported() if device == "cuda" else False,
        bf16=torch.cuda.is_bf16_supported() if device == "cuda" else False,
        max_grad_norm=0.3,
        warmup_ratio=0.03,
        lr_scheduler_type="constant",
        report_to="none", # Change to "tensorboard" or "wandb" if needed
        use_cpu=True if device == "cpu" else False,
        dataset_text_field="text",
        max_length=512, # Adjust based on sequence lengths
    )
    
    # ------------------ TRAINER RUN ------------------
    print("Initializing trainer...")
    trainer = SFTTrainer(
        model=model,
        train_dataset=dataset,
        peft_config=peft_config,
        processing_class=tokenizer,
        args=training_args,
    )
    
    print("Starting training...")
    trainer.train()
    
    print(f"Saving fine-tuned adapter to {output_dir}...")
    trainer.model.save_pretrained(output_dir)
    tokenizer.save_pretrained(output_dir)
    print("Training and saving complete!")

if __name__ == "__main__":
    train()
