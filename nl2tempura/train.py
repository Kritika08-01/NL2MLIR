import re
from transformers import (
    T5ForConditionalGeneration, T5Tokenizer, 
    Trainer, TrainingArguments, DataCollatorForSeq2Seq
)
from datasets import Dataset
import torch
import json

def load_dataset(file_path):
    examples = []
    with open(file_path, 'r') as f:
        for line in f:
            data = json.loads(line.strip())
            if not line:
                continue
            examples.append(data)
    return Dataset.from_list(examples)

print("Loading datasets...")
train_dataset = load_dataset('nl2tempura_expanded_train.jsonl')
eval_dataset = load_dataset('nl2tempura_expanded_val.jsonl')
print(f"Loaded dataset: train={len(train_dataset)}, val={len(eval_dataset)}")

model_name = 't5-small'
#tokenizer = T5Tokenizer.from_pretrained(model_name, legacy=False)
#model = T5ForConditionalGeneration.from_pretrained(model_name)        
tokenizer = T5Tokenizer.from_pretrained(model_name, legacy=False)   
tokenizer.add_special_tokens({                              
    "additional_special_tokens": [              
        "<tempura>",               
        "</tempura>"              
    ]
})    
model = T5ForConditionalGeneration.from_pretrained(model_name)
model.resize_token_embeddings(len(tokenizer))

def preprocess_tempura(tempura_code):
    if not tempura_code:
        return ""

    result = str(tempura_code).strip()
    result = re.sub(r'choice\s+([^;{}]+)', r'choice { \1 }', result, flags=re.I)
    result = re.sub(r'while\s*\(\)\s*(\w+)', r'while (\1) { \1 }', result)
    result = re.sub(r'while\s+([a-z]+)', r'while (\1) { \1 }', result)
    return result.strip()

# Tokenize function
def tokenize_function(examples):
    inputs = [f"<tempura> {nl} </tempura>" for nl in examples['nl']]
    targets = examples["tempura"] 
    model_inputs = tokenizer(inputs, max_length=128, truncation=True,padding="max_length")
    #labels = tokenizer(targets, max_length=128, truncation=True, padding=True)
    #model_inputs['labels'] = labels['input_ids']
    labels = tokenizer(
        targets,
        max_length=128,
        truncation=True,
        padding="max_length"
    )
    label_ids = labels["input_ids"]  
    for seq in label_ids:
        for i, token in enumerate(seq):
            if token == tokenizer.pad_token_id:
                seq[i] = -100
    
    model_inputs["labels"] = label_ids
    return model_inputs

print("🔄 Tokenizing...")
train_dataset = train_dataset.map(tokenize_function, batched=True)
eval_dataset = eval_dataset.map(tokenize_function, batched=True)

# Data collator
data_collator = DataCollatorForSeq2Seq(tokenizer=tokenizer, model=model, padding=True)

training_args = TrainingArguments(
    output_dir='./nl2tempura_model',
    overwrite_output_dir=True,
    num_train_epochs=30,
    per_device_train_batch_size=2,
    per_device_eval_batch_size=2,
    gradient_accumulation_steps=8,
    warmup_steps=5,
    learning_rate=1e-4,
    weight_decay=0.01,
    logging_steps=5,
    eval_strategy="epoch", 
    save_strategy="epoch",
    save_total_limit=2,
    load_best_model_at_end=True,
    metric_for_best_model="eval_loss",
    greater_is_better=False,
    report_to=None, 
    seed=42,
)

# Trainer
trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=train_dataset,
    eval_dataset=eval_dataset,
    tokenizer=tokenizer,
    data_collator=data_collator
)

# Train!
print("Starting T5 NL→Tempura training (110 pairs)...")
trainer.train()
trainer.save_model('./nl2tempura_model_final')
print("✅ Training complete! Model: nl2tempura_model_final/")
