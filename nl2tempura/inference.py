# nl2tempura_direct.py
import torch
from transformers import T5ForConditionalGeneration, T5Tokenizer

print("Loading NL→Tempura model...")
model = T5ForConditionalGeneration.from_pretrained("./nl2tempura_model_final")
tokenizer = T5Tokenizer.from_pretrained("./nl2tempura_model")

def nl_to_tempura(nl):
    prompt = f"translate to Tempura: {nl}"
    inputs = tokenizer(prompt, return_tensors="pt", padding=True, truncation=True)
    with torch.no_grad():
        outputs = model.generate(
            inputs.input_ids, attention_mask=inputs.attention_mask,
            max_new_tokens=32, do_sample=False, pad_token_id=tokenizer.pad_token_id
        )
    return tokenizer.decode(outputs[0], skip_special_tokens=True).strip()

print("Ready! Type 'quit' to exit.")
while True:
    nl = input("\nEnter English requirement: ")
    if nl.lower() in ['quit', 'exit']: break
    result = nl_to_tempura(nl)
    print(f"Tempura: {result}")
