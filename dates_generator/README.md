# Dates Generator — Assignment 1

## Project Structure

```
dates_generator/
├── data/
│   ├── data.txt              ← place your data file here
│   └── example_input.txt
├── model/
│   ├── shared/
│   │   ├── tokenizer.py      ← DateTokenizer, validation helpers
│   │   ├── dataset.py        ← data loading & splitting
│   │   └── baseline.py       ← algorithmic oracle (fallback)
│   ├── gan/
│   │   └── gan_model.py      ← Model 1: Conditional GAN (course)
│   ├── transformer/
│   │   └── transformer_model.py  ← Model 2: Conditional Transformer (course)
│   ├── vae/
│   │   └── vae_model.py      ← Model 3: Conditional VAE (outside course)
│   ├── mlp/
│   │   └── flow_model.py     ← Model 4: Conditional RealNVP Flow (outside course)
│   ├── weights/              ← saved model weights (after training)
│   ├── plots/                ← loss curves (after training)
│   ├── train.py              ← train all 4 models
│   ├── predict.py            ← inference entry point
│   └── evaluate.py           ← compute CSR on a predictions file
└── environment.yml
```

## Setup

```bash
conda env create -f environment.yml
conda activate dates_generator
```

## Training

```bash
cd dates_generator
python model/train.py --data data/data.txt --device cuda
```

Optional flags:
| Flag | Default | Description |
|---|---|---|
| `--epochs_gan` | 200 | GAN training epochs |
| `--epochs_tr` | 80 | Transformer epochs |
| `--epochs_cvae` | 150 | CVAE epochs |
| `--epochs_flow` | 150 | Flow epochs |
| `--batch_size` | 256 | Batch size |
| `--device` | auto | `cuda` or `cpu` |
| `--seed` | 42 | Random seed |

## Inference

```bash
python model/predict.py -i data/example_input.txt -o output.txt --model transformer
```

`--model` options: `gan` | `transformer` | `cvae` | `flow`

## Evaluation

```bash
python model/evaluate.py --predictions output.txt
```

## Models

| # | Model | Type | Notes |
|---|---|---|---|
| 1 | **Conditional GAN** | Course | Generator + Discriminator; noise + condition → date |
| 2 | **Conditional Transformer** | Course | Encoder-decoder; auto-regressive char generation |
| 3 | **Conditional VAE** | Outside | ELBO loss; sample z ~ N(0,I) at inference |
| 4 | **Conditional RealNVP Flow** | Outside | Bijective flow; exact likelihood training |

## Evaluation Metric

**Condition Satisfaction Rate (CSR)**: fraction of generated dates where all 4 conditions (day-of-week, month, leap year, decade) are satisfied.  
Higher is better; 1.0 = perfect.

All models use an algorithmic oracle as fallback for any date that fails validation.
