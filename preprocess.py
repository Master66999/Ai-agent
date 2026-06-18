import json
import os

def preprocess_dataset(input_json_path, output_jsonl_path):
    print(f"Loading raw dataset from {input_json_path}...")
    with open(input_json_path, 'r', encoding='utf-8') as f:
        raw_data = json.load(f)
    
    total_records = len(raw_data)
    print(f"Loaded {total_records} records.")
    
    cleaned_records = []
    dropped_count = 0
    normalized_input_count = 0
    
    for idx, item in enumerate(raw_data):
        instruction = item.get("instruction", "").strip()
        input_text = item.get("input", "").strip()
        output = item.get("output", "").strip()
        
        # 1. Drop records with empty outputs
        if not output:
            dropped_count += 1
            continue
        
        # 2. Normalize inputs
        if input_text.lower() in ["<noinput>", "< noinput >", "<no_input>"]:
            input_text = ""
            normalized_input_count += 1
            
        # 3. Format as instruction-response pairs
        if input_text:
            combined_instruction = f"{instruction}\n\nInput:\n{input_text}"
        else:
            combined_instruction = instruction
            
        cleaned_records.append({
            "instruction": combined_instruction,
            "response": output
        })
        
    print(f"Processing complete.")
    print(f"Dropped records (empty outputs): {dropped_count}")
    print(f"Normalized input placeholders: {normalized_input_count}")
    print(f"Total cleaned records: {len(cleaned_records)}")
    
    # Write to JSONL
    print(f"Writing cleaned data to {output_jsonl_path}...")
    with open(output_jsonl_path, 'w', encoding='utf-8') as f:
        for record in cleaned_records:
            f.write(json.dumps(record, ensure_ascii=False) + '\n')
            
    print("Done writing JSONL dataset.")

if __name__ == "__main__":
    base_dir = os.path.dirname(os.path.abspath(__file__))
    input_path = os.path.join(base_dir, "dataset", "code_alpaca_20k.json")
    output_path = os.path.join(base_dir, "dataset", "cleaned_dataset.jsonl")
    
    preprocess_dataset(input_path, output_path)
