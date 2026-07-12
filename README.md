# NL2MLIR

Natural Language to Tempura translation and Tempura-to-CIRCT MLIR framework for automatic SystemVerilog generation using the CIRCT compiler infrastructure.

---

## Project Overview

NL2MLIR is a research project developed as part of an M.Tech thesis that aims to bridge the gap between informal hardware specifications and synthesizable hardware descriptions.

The framework consists of two major modules:

1. **Natural Language → Tempura**
   - A transformer-based T5 model translates natural language hardware specifications into Tempura formal specifications.

2. **Tempura → CIRCT MLIR**
   - A grammar-based translator implemented using Lark parses Tempura specifications and generates CIRCT MLIR, which is then compiled into synthesizable SystemVerilog using the CIRCT toolchain.

---

## Project Workflow

```
Natural Language
        │
        ▼
  T5 Translation Model
        │
        ▼
     Tempura
        │
        ▼
 Lark-based Parser
        │
        ▼
   CIRCT MLIR
        │
        ▼
      firtool
        │
        ▼
  SystemVerilog
```

---

## Repository Structure

```
NL2MLIR
│
├── datasets/          Dataset used for model training and evaluation
├── examples/          Example inputs and generated outputs
├── models/            Information about trained models
├── nl2tempura/        Natural Language → Tempura implementation
├── scripts/           Dataset preparation utilities
├── tempura2circt/     Tempura → CIRCT MLIR translator
├── README.md
├── requirements.txt
└── LICENSE
```

---

## Requirements

- Python 3
- PyTorch
- Hugging Face Transformers
- Lark
- CIRCT
- LLVM/MLIR
- firtool

---

## Running the Natural Language-to-Tempura Module

Run:

```bash
python train.py
```

for training.

For inference:

```bash
python inference.py
```

---

## Running the Tempura-to-CIRCT Translator

Place the Tempura specification in the input file and execute:

```bash
python main.py
```

The translator automatically:

- parses the Tempura specification,
- generates CIRCT MLIR,
- invokes the CIRCT `firtool` utility,
- produces synthesizable SystemVerilog.

---

## Example

Example files are provided in the `examples` directory.

- `input.tp`
- `output.mlir`
- `output.sv`

---

## Thesis

This repository accompanies the M.Tech thesis:

> **Integrating Tempura with CIRCT through a Natural Language Interface**

---

## Author

**Kritika Goswami**

M.Tech Thesis Project
