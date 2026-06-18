import json
import os

def validate_jsonl_dataset(jsonl_path):
    print(f"Validating dataset at: {jsonl_path}")
    if not os.path.exists(jsonl_path):
        print("Error: JSONL file does not exist.")
        return False

    valid_count = 0
    errors = []
    
    with open(jsonl_path, 'r', encoding='utf-8') as f:
        for idx, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                # Skip empty lines if any
                continue
            
            try:
                record = json.loads(line)
            except json.JSONDecodeError as e:
                errors.append(f"Line {idx}: Invalid JSON syntax - {str(e)}")
                continue
                
            # Verify keys
            keys = set(record.keys())
            expected_keys = {"instruction", "response"}
            if keys != expected_keys:
                errors.append(f"Line {idx}: Incorrect keys. Expected {expected_keys}, found {keys}")
                continue
                
            # Verify values are non-empty
            if not record.get("instruction", "").strip():
                errors.append(f"Line {idx}: Empty instruction field")
                continue
            if not record.get("response", "").strip():
                errors.append(f"Line {idx}: Empty response field")
                continue
                
            valid_count += 1

    print(f"Validation summary:")
    print(f"Total lines checked: {valid_count + len(errors)}")
    print(f"Valid records: {valid_count}")
    print(f"Invalid/error records: {len(errors)}")
    
    if errors:
        print("\nErrors found (first 10 shown):")
        for err in errors[:10]:
            print(f"- {err}")
        return False
    else:
        print("\nAll records are fully valid and match the required schema!")
        
        # Display first 3 records as samples
        print("\nSample records:")
        with open(jsonl_path, 'r', encoding='utf-8') as f:
            for i in range(3):
                line = f.readline()
                if line:
                    record = json.loads(line)
                    print(f"--- Record {i+1} ---")
                    print(f"Instruction: {repr(record['instruction'])}")
                    print(f"Response: {repr(record['response'])}")
        return True

if __name__ == "__main__":
    base_dir = os.path.dirname(os.path.abspath(__file__))
    jsonl_path = os.path.join(base_dir, "dataset", "cleaned_dataset.jsonl")
    validate_jsonl_dataset(jsonl_path)
