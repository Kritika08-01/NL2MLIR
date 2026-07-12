from transformers import T5Tokenizer
import json
import torch

tokenizer = T5Tokenizer.from_pretrained('t5-small')

def tokenize_file(input_file, output_file):
    examples = []
    with open(input_file, 'r') as f:
        for line in f:
            data = json.loads(line.strip())
            # Input: "translate to Tempura: if req then grant"
            inputs = tokenizer(
                f"translate to Tempura: {data['nl']}", 
                max_length=128, 
                truncation=True, 
                padding=False
            )
            # Target: "always (req implies grant)"
            labels = tokenizer(
                data['tempura'], 
                max_length=128, 
                truncation=True,
                padding=False
            )
            inputs['labels'] = labels['input_ids']
            examples.append(inputs)
    
    torch.save(examples, output_file)
    print(f"✅ Tokenized {len(examples)} examples → {output_file}")

# Process all splits
tokenize_file('nl2tempura_train.jsonl', 'nl2tempura_train.pt')
tokenize_file('nl2tempura_val.jsonl', 'nl2tempura_val.pt')  
tokenize_file('nl2tempura_test.jsonl', 'nl2tempura_test.pt')
