import os
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel

def generate_response(instruction, base_model_id="unsloth/llama-3-8b-Instruct", lora_weights_dir="./llama3_code_alpaca_lora"):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device.upper()}")
    
    print(f"Loading tokenizer for {base_model_id}...")
    tokenizer = AutoTokenizer.from_pretrained(base_model_id, trust_remote_code=True)
    
    print(f"Loading base model: {base_model_id}...")
    torch_dtype = torch.bfloat16 if device == "cuda" and torch.cuda.is_bf16_supported() else torch.float16 if device == "cuda" else torch.float32
    
    # Load model (use 8-bit/4-bit or half-precision if on GPU)
    if device == "cuda":
        model = AutoModelForCausalLM.from_pretrained(
            base_model_id,
            device_map="auto",
            torch_dtype=torch_dtype,
            load_in_8bit=True, # Load in 8-bit for quick inference
            trust_remote_code=True
        )
    else:
        model = AutoModelForCausalLM.from_pretrained(
            base_model_id,
            device_map="cpu",
            torch_dtype=torch_dtype,
            trust_remote_code=True
        )
        
    # Check if LoRA weights exist and load them
    if os.path.exists(lora_weights_dir) and len(os.listdir(lora_weights_dir)) > 0:
        print(f"Loading LoRA fine-tuned weights from {lora_weights_dir}...")
        model = PeftModel.from_pretrained(model, lora_weights_dir)
    else:
        print("No fine-tuned LoRA weights found. Generating using base model directly.")
        
    model.eval()
    
    # Format instruction using LLaMA 3 Instruct format
    prompt = (
        "<|begin_of_text|><|start_header_id|>user<|end_header_id|>\n\n"
        f"{instruction}<|eot_id|>\n"
        "<|start_header_id|>assistant<|end_header_id|>\n\n"
    )
    
    print("\nPrompting model...")
    inputs = tokenizer(prompt, return_tensors="pt").to(device)
    
    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=512,
            temperature=0.3,
            top_p=0.9,
            do_sample=True,
            eos_token_id=tokenizer.eos_token_id
        )
        
    # Decode only the generated response (skipping the prompt tokens)
    input_length = inputs.input_ids.shape[1]
    generated_tokens = outputs[0][input_length:]
    response = tokenizer.decode(generated_tokens, skip_special_tokens=True)
    
    print("\n--- Response ---")
    print(response)
    print("----------------")
    return response

if __name__ == "__main__":
    sample_instruction = "Write a python function to check if a number is prime."
    print(f"Sample Prompt: '{sample_instruction}'")
    generate_response(sample_instruction)
