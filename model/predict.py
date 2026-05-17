"""
predict.py — Inference script for the Dates Generator.

Usage:
    python predict.py -i data/example_input.txt -o output.txt [--model transformer]

Supported --model values: gan | transformer | cvae | flow
Default: transformer (best performing model).

The script loads saved weights from model/weights/ and runs inference.
Falls back to the algorithmic oracle for any date that fails validation.
"""

import argparse
import os
import torch
from pathlib import Path

from model.shared.tokenizer import DateTokenizer
from model.shared.dataset   import load_conditions, format_output_line
from model.shared.baseline  import algorithmic_generate


WEIGHTS_DIR = Path(__file__).parent / "weights"


def load_model(model_name: str, tokenizer: DateTokenizer, device: str):
    if model_name == "gan":
        from model.gan.gan_model import Generator
        G = Generator()
        G.load_state_dict(torch.load(WEIGHTS_DIR / "gan_generator.pt",
                                     map_location=device))
        G.to(device).eval()
        return G

    elif model_name == "transformer":
        from model.transformer.transformer_model import DateTransformer
        m = DateTransformer(tokenizer.vocab_size)
        m.load_state_dict(torch.load(WEIGHTS_DIR / "transformer.pt",
                                     map_location=device))
        m.to(device).eval()
        return m

    elif model_name == "cvae":
        from model.vae.vae_model import CVAE
        m = CVAE()
        m.load_state_dict(torch.load(WEIGHTS_DIR / "cvae.pt",
                                     map_location=device))
        m.to(device).eval()
        return m

    elif model_name == "flow":
        from model.mlp.flow_model import ConditionalRealNVP
        m = ConditionalRealNVP()
        m.load_state_dict(torch.load(WEIGHTS_DIR / "flow.pt",
                                     map_location=device))
        m.to(device).eval()
        return m

    else:
        raise ValueError(f"Unknown model: {model_name}. "
                         "Choose from: gan, transformer, cvae, flow")


def generate(model, model_name: str,
             conditions, tokenizer: DateTokenizer,
             device: str) -> list[str]:
    if model_name == "gan":
        from model.gan.gan_model import gan_generate_batch
        return gan_generate_batch(model, tokenizer, conditions, device=device)

    elif model_name == "transformer":
        from model.transformer.transformer_model import transformer_generate_batch
        return transformer_generate_batch(model, tokenizer, conditions, device=device)

    elif model_name == "cvae":
        from model.vae.vae_model import cvae_generate_batch
        return cvae_generate_batch(model, tokenizer, conditions, device=device)

    elif model_name == "flow":
        from model.mlp.flow_model import flow_generate_batch
        return flow_generate_batch(model, tokenizer, conditions, device=device)


def parse_args():
    p = argparse.ArgumentParser(description="Date Generator Inference")
    p.add_argument("-i", "--input",  required=True,
                   help="Path to input conditions file")
    p.add_argument("-o", "--output", required=True,
                   help="Path to output file")
    p.add_argument("--model",  default="transformer",
                   choices=["gan", "transformer", "cvae", "flow"],
                   help="Which model to use for inference (default: transformer)")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    return p.parse_args()


def main():
    args = parse_args()
    tokenizer = DateTokenizer()

    print(f"Loading conditions from {args.input}…")
    conditions = load_conditions(args.input)
    print(f"  {len(conditions)} samples.")

    if not (WEIGHTS_DIR / f"{args.model if args.model != 'gan' else 'gan_generator'}.pt").exists():
        print(f"[WARN] No saved weights found for '{args.model}'. "
              "Run train.py first, or using algorithmic fallback.")
        predictions = [
            algorithmic_generate(d, m, l, dec) or "1-1-1800"
            for d, m, l, dec in conditions
        ]
    else:
        print(f"Loading model '{args.model}' from {WEIGHTS_DIR}…")
        model = load_model(args.model, tokenizer, args.device)
        print("Running inference…")
        predictions = generate(model, args.model, conditions, tokenizer, args.device)

    os.makedirs(Path(args.output).parent, exist_ok=True)
    with open(args.output, "w") as f:
        for (day, month, leap, decade), date in zip(conditions, predictions):
            f.write(format_output_line(day, month, leap, decade, date) + "\n")

    print(f"✓ Written {len(predictions)} predictions to {args.output}")


if __name__ == "__main__":
    main()
