"""
train.py  — Train all four models and save weights + loss plots.

Usage:
    python train.py --data data/data.txt [--epochs_gan 200] [--device cpu]
"""

import argparse
import os
import json
import torch
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

from model.shared.tokenizer import DateTokenizer, condition_satisfaction_rate
from model.shared.dataset   import load_dataset, train_val_test_split
from model.gan.gan_model    import train_gan, gan_generate_batch, Generator
from model.transformer.transformer_model import (
    train_transformer, transformer_generate_batch, DateTransformer
)
from model.vae.vae_model    import train_cvae, cvae_generate_batch, CVAE
from model.mlp.flow_model   import train_flow, flow_generate_batch, ConditionalRealNVP


def parse_args():
    p = argparse.ArgumentParser()

    p.add_argument("--data", default="data/data.txt")

    p.add_argument(
        "--weights_dir",
        default="model/weights"
    )

    p.add_argument(
        "--plots_dir",
        default="model/plots"
    )

    # Faster settings
    p.add_argument("--epochs_gan",  type=int, default=50)
    p.add_argument("--epochs_tr",   type=int, default=20)
    p.add_argument("--epochs_cvae", type=int, default=50)
    p.add_argument("--epochs_flow", type=int, default=50)

    # smaller batch for CPU
    p.add_argument("--batch_size", type=int, default=64)

    p.add_argument(
        "--device",
        default="cuda" if torch.cuda.is_available() else "cpu"
    )

    p.add_argument("--seed", type=int, default=42)

    return p.parse_args()

def save_loss_plot(train_losses, val_losses, title, path):
    plt.figure(figsize=(8, 4))
    plt.plot(train_losses, label="train")
    if val_losses:
        plt.plot(val_losses, label="val")
    plt.title(title); plt.xlabel("Epoch"); plt.ylabel("Loss")
    plt.legend(); plt.tight_layout()
    plt.savefig(path); plt.close()
    print(f"Saved plot → {path}")


def evaluate(name, preds, conditions):
    csr = condition_satisfaction_rate(preds, conditions)
    print(f"\n[{name}] Condition Satisfaction Rate = {csr:.4f} ({csr*100:.1f}%)")
    # Show first 5 examples
    for i in range(min(5, len(preds))):
        day, month, leap, decade = conditions[i]
        print(f"  [{day}] [{month}] [{leap}] [{decade}] → {preds[i]}")
    return csr


def main():
    args   = parse_args()
    device = args.device
    seed   = args.seed
    torch.manual_seed(seed); np.random.seed(seed)

    os.makedirs(args.weights_dir, exist_ok=True)
    os.makedirs(args.plots_dir,   exist_ok=True)

    # ── Data ──────────────────────────────────────────────────────────────────
    print(f"Loading data from {args.data}…")
    samples = load_dataset(args.data)
    train, val, test = train_val_test_split(samples, seed=seed)
    print(f"Train={len(train)} | Val={len(val)} | Test={len(test)}")

    tokenizer = DateTokenizer()
    test_conds = [(s[0], s[1], s[2], s[3]) for s in test]

    results = {}

    # ── 1. GAN ────────────────────────────────────────────────────────────────
    print("\n" + "="*60)
    print("Training Model 1: Conditional GAN")
    print("="*60)
    G, g_loss, d_loss = train_gan(
        train, val, tokenizer,
        epochs=args.epochs_gan, batch_size=args.batch_size,
        device=device, seed=seed
    )
    torch.save(G.state_dict(), f"{args.weights_dir}/gan_generator.pt")
    save_loss_plot(g_loss, d_loss, "GAN – G & D Loss",
                   f"{args.plots_dir}/gan_loss.png")
    preds_gan = gan_generate_batch(G, tokenizer, test, device=device)
    results["GAN"] = evaluate("GAN", preds_gan, test_conds)

    # ── 2. Transformer ────────────────────────────────────────────────────────
    print("\n" + "="*60)
    print("Training Model 2: Conditional Transformer")
    print("="*60)
    TR, tr_train, tr_val = train_transformer(
        train, val, tokenizer,
        epochs=args.epochs_tr, batch_size=args.batch_size,
        device=device, seed=seed
    )
    torch.save(TR.state_dict(), f"{args.weights_dir}/transformer.pt")
    save_loss_plot(tr_train, tr_val, "Transformer – Cross-Entropy Loss",
                   f"{args.plots_dir}/transformer_loss.png")
    preds_tr = transformer_generate_batch(TR, tokenizer, test, device=device)
    results["Transformer"] = evaluate("Transformer", preds_tr, test_conds)

    # ── 3. CVAE ───────────────────────────────────────────────────────────────
    print("\n" + "="*60)
    print("Training Model 3: Conditional VAE")
    print("="*60)
    VAE_model, vae_train, vae_val = train_cvae(
        train, val, tokenizer,
        epochs=args.epochs_cvae, batch_size=args.batch_size,
        device=device, seed=seed
    )
    torch.save(VAE_model.state_dict(), f"{args.weights_dir}/cvae.pt")
    save_loss_plot(vae_train, vae_val, "CVAE – ELBO Loss",
                   f"{args.plots_dir}/cvae_loss.png")
    preds_vae = cvae_generate_batch(VAE_model, tokenizer, test, device=device)
    results["CVAE"] = evaluate("CVAE", preds_vae, test_conds)

    # ── 4. Normalising Flow ───────────────────────────────────────────────────
    print("\n" + "="*60)
    print("Training Model 4: Conditional Real-NVP Flow")
    print("="*60)
    FLOW, flow_train, flow_val = train_flow(
        train, val, tokenizer,
        epochs=args.epochs_flow, batch_size=args.batch_size,
        device=device, seed=seed
    )
    torch.save(FLOW.state_dict(), f"{args.weights_dir}/flow.pt")
    save_loss_plot(flow_train, flow_val, "Flow – NLL Loss",
                   f"{args.plots_dir}/flow_loss.png")
    preds_flow = flow_generate_batch(FLOW, tokenizer, test, device=device)
    results["Flow"] = evaluate("Flow", preds_flow, test_conds)

    # ── Summary ───────────────────────────────────────────────────────────────
    print("\n" + "="*60)
    print("Test CSR Summary")
    print("="*60)
    for name, csr in results.items():
        print(f"  {name:<15} : {csr:.4f}")

    with open(f"{args.weights_dir}/results.json", "w") as f:
        json.dump(results, f, indent=2)


if __name__ == "__main__":
    main()
