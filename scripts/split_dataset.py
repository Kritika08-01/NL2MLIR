import json
import random
import sys

def split_dataset(input_file, train_ratio=0.8, val_ratio=0.1):
    """Split JSONL into train/val/test (80/10/10)"""
    print(f"🔪 Splitting {input_file}...")
    
    # Load data
    data = []
    with open(input_file, 'r') as f:
        for line in f:
            data.append(json.loads(line.strip()))
    
    print(f"   Loaded {len(data)} pairs")
    
    # Shuffle
    random.shuffle(data)
    
    # Split ratios
    n_train = int(len(data) * train_ratio)
    n_val = int(len(data) * val_ratio)
    
    train_data = data[:n_train]
    val_data = data[n_train:n_train + n_val]
    test_data = data[n_train + n_val:]
    
    # Save splits
    train_file = input_file.replace('.jsonl', '_train.jsonl')
    val_file = input_file.replace('.jsonl', '_val.jsonl') 
    test_file = input_file.replace('.jsonl', '_test.jsonl')
    
    for dataset, filename in [(train_data, train_file), (val_data, val_file), (test_data, test_file)]:
        with open(filename, 'w') as f:
            for ex in dataset:
                json.dump(ex, f)
                f.write('\n')
    
    print(f"✅ Split complete:")
    print(f"   📚 Train: {len(train_data)} → {train_file}")
    print(f"   🔍 Val:   {len(val_data)} → {val_file}")
    print(f"   🧪 Test:   {len(test_data)} → {test_file}")

if __name__ == "__main__":
    if len(sys.argv) != 2:
        print("Usage: python split_dataset.py <input.jsonl>")
        sys.exit(1)
    
    split_dataset(sys.argv[1])
