from transformers import T5ForConditionalGeneration, T5Tokenizer
import json
import re
import torch

def remove_duplicate_parentheses(s):
    old = None
    while old != s:
        old = s
        s = re.sub(r"\(\(([^()]+)\)\)", r"(\1)", s)
    return s

def normalize(s):
    s = s.lower().strip()
    s = s.replace("<pad>", "")
    s = re.sub(r"\s+", " ", s)

    while "((" in s or "))" in s:
        s = s.replace("((", "(")
        s = s.replace("))", ")")
    s = re.sub(r"always\s+not\s*\(\s*([^)]+)\s*\)", r"always not \1", s) 
    s = re.sub(r"\(([a-zA-Z_][a-zA-Z0-9_]*)\)", r"\1", s)
    return s

model = T5ForConditionalGeneration.from_pretrained('./nl2tempura_model_final')
#tokenizer = T5Tokenizer.from_pretrained('t5-small', legacy=False)
tokenizer = T5Tokenizer.from_pretrained('./nl2tempura_model_final')

# Load TEST SET (never seen during training)
test_examples = []
with open('nl2tempura_expanded_test.jsonl', 'r') as f:
    for line in f:
        data = json.loads(line.strip())
        test_examples.append(data)

print(" Test Set Evaluation (14 unseen examples)")
print("="*60)

exact_correct = 0
normalized_correct = 0
for i, ex in enumerate(test_examples):
    inputs = tokenizer(f"<tempura> {ex['nl']}", return_tensors="pt")
    with torch.no_grad():  # Efficiency + stability
        outputs = model.generate(
            **inputs, 
            max_new_tokens=32, 
            num_beams=4,  # Better than greedy
            do_sample=False,
            temperature=0.7,
	        pad_token_id=tokenizer.pad_token_id 
        )
    predicted = tokenizer.decode(outputs[0], skip_special_tokens=True).strip()
    predicted= predicted.replace("<pad>", "").strip()
    
    
    if predicted.startswith('<pad>'):
        predicted = predicted[5:].strip()
    gold = ex["tempura"]
 
    # Exact Match
    exact_match = predicted.strip() == gold.strip()

    # Normalized Match
    pred_norm = normalize(predicted)
    gold_norm = normalize(gold)
    normalized_match = pred_norm == gold_norm

    print(repr(gold))
    print(repr(predicted))
    print(f"{i+1}. NL:     '{ex['nl']}'")
    print(f"   Gold:   {gold}")
    print(f"   Pred:   {predicted}")
    print(f"   Exact Match:      {'yes' if exact_match else 'no'}")
    print(f"   Normalized Match: {'yes' if normalized_match else 'no'}")

    if exact_match:
        exact_correct += 1

    if normalized_match:
        normalized_correct += 1
    
    exact_accuracy = exact_correct / len(test_examples) * 100
    normalized_accuracy = normalized_correct / len(test_examples) * 100

    print("=" * 60)
    print(f"Exact Match Accuracy:      {exact_accuracy:.1f}% ({exact_correct}/{len(test_examples)})")
    print(f"Normalized Match Accuracy: {normalized_accuracy:.1f}% ({normalized_correct}/{len(test_examples)})")
