# Vision Transformer for Circular Antenna Inverse Design

A PyTorch experiment that uses a Vision Transformer to predict circular antenna-array configurations from radiation specifications represented as images.

## Problem

The forward antenna-design problem maps an array configuration to radiation characteristics. This project explores the inverse direction:

```text
radiation requirements → generated 224×224 representation → Vision Transformer → ring configuration
```

### Inputs

- Main-lobe gain
- Side-lobe level (SLL)
- Half-power beam width (HPBW)
- Steering angle

### Output

A five-value vector representing the predicted number of antenna elements in up to five concentric rings.

## Pipeline

```mermaid
flowchart LR
    SPEC[Radiation specifications] --> IMG[Image generation]
    IMG --> DATA[PyTorch dataset]
    DATA --> VIT[Vision Transformer]
    VIT --> CONFIG[Predicted ring configuration]
    CONFIG --> EVAL[Error analysis and plots]
```

## Repository structure

```text
├── src/
│   ├── image_generator.py
│   ├── vit_dataset.py
│   ├── vit_training.py
│   ├── vit_test.py
│   └── results/              # Evaluation figures
├── results/                  # Saved prediction output
├── requirements.txt
└── QUICKSTART.md
```

## Setup

```bash
git clone https://github.com/aminebensaid66/VIT-Generative.git
cd VIT-Generative
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Data requirements

The training scripts expect NumPy input/output arrays produced by the antenna-simulation data pipeline. Those source datasets and their original generation scripts are not included in this repository.

Place the expected `.npy` files in the paths configured by the scripts before running the pipeline. Do not interpret the retained prediction artifacts as a complete reproducible dataset.

## Run the experiment

```bash
cd src
python image_generator.py
python vit_training.py
python vit_test.py
```

The evaluation stage produces prediction comparisons, error distributions, and serialized test predictions.

## Evaluation

The project evaluates per-ring prediction error, exact configuration matches, and the share of predictions within a small element-count error. Results depend on dataset generation, split, model initialization, and training configuration; reproduce them in a controlled environment before making performance claims.

## Limitations

- The dataset-generation pipeline is external to this repository.
- Predictions are limited to the encoded five-ring representation.
- The image representation introduces an indirect input encoding.
- Physical antenna validity still requires electromagnetic simulation or measurement.
- This is a research/learning prototype, not an antenna-design product.

## Possible next steps

- Version and publish a reproducible synthetic dataset
- Compare ViT results with MLP and convolutional baselines
- Add experiment tracking and deterministic seeds
- Evaluate physically meaningful constraint violations
- Validate predicted configurations in an electromagnetic simulator
