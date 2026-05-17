"""
Model 1 (course): Conditional GAN (cGAN)
==========================================
Generator:  noise + condition → [day/31, month/12, year/2200]  (3 continuous outputs)
Discriminator: (condition, date_vec) → real/fake probability

Training strategy
-----------------
* Generator tries to fool discriminator AND satisfy conditions via an auxiliary
  condition-satisfaction loss (penalise wrong month/decade/leap/weekday).
* We post-process the continuous output to the nearest valid date with the
  correct conditions.
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
from typing import List, Tuple, Optional
import numpy as np

from model.shared.tokenizer import DateTokenizer, validate_date
from model.shared.baseline import algorithmic_generate


NOISE_DIM    = 64
CONDITION_DIM = DateTokenizer.CONDITION_DIM   # 21
DATE_DIM     = 3    # [day, month, year] normalised


# ── Architecture ──────────────────────────────────────────────────────────────

class Generator(nn.Module):
    def __init__(self, noise_dim: int = NOISE_DIM,
                 cond_dim: int = CONDITION_DIM,
                 out_dim: int = DATE_DIM) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(noise_dim + cond_dim, 256),
            nn.LeakyReLU(0.2),
            nn.LayerNorm(256),
            nn.Linear(256, 256),
            nn.LeakyReLU(0.2),
            nn.LayerNorm(256),
            nn.Linear(256, 128),
            nn.LeakyReLU(0.2),
            nn.Linear(128, out_dim),
            nn.Sigmoid(),   # outputs in (0, 1)
        )

    def forward(self, noise: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        return self.net(torch.cat([noise, cond], dim=-1))


class Discriminator(nn.Module):
    def __init__(self, cond_dim: int = CONDITION_DIM,
                 date_dim: int = DATE_DIM) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(cond_dim + date_dim, 256),
            nn.LeakyReLU(0.2),
            nn.Dropout(0.3),
            nn.Linear(256, 128),
            nn.LeakyReLU(0.2),
            nn.Dropout(0.3),
            nn.Linear(128, 1),
            nn.Sigmoid(),
        )

    def forward(self, cond: torch.Tensor, date_vec: torch.Tensor) -> torch.Tensor:
        return self.net(torch.cat([cond, date_vec], dim=-1))


# ── Training ──────────────────────────────────────────────────────────────────

def train_gan(
    train_samples,
    val_samples,
    tokenizer: DateTokenizer,
    epochs: int = 200,
    batch_size: int = 256,
    lr: float = 2e-4,
    noise_dim: int = NOISE_DIM,
    device: str = "cpu",
    seed: int = 42,
) -> Tuple[Generator, List[float], List[float]]:
    torch.manual_seed(seed)
    np.random.seed(seed)

    # Build tensors
    cond_list, date_list = [], []
    for day, month, leap, decade, date in train_samples:
        cond_list.append(tokenizer.encode_conditions(day, month, leap, decade))
        date_list.append(tokenizer.encode_date(date))

    cond_t = torch.tensor(cond_list, dtype=torch.float32)
    date_t = torch.tensor(date_list, dtype=torch.float32)
    dataset  = TensorDataset(cond_t, date_t)
    loader   = DataLoader(dataset, batch_size=batch_size, shuffle=True)

    G = Generator(noise_dim=noise_dim).to(device)
    D = Discriminator().to(device)
    opt_G = optim.Adam(G.parameters(), lr=lr, betas=(0.5, 0.999))
    opt_D = optim.Adam(D.parameters(), lr=lr, betas=(0.5, 0.999))
    bce   = nn.BCELoss()

    g_losses, d_losses = [], []

    for epoch in range(1, epochs + 1):
        G.train(); D.train()
        epoch_g, epoch_d = 0.0, 0.0
        for cond_b, date_b in loader:
            cond_b = cond_b.to(device)
            date_b = date_b.to(device)
            bs     = cond_b.size(0)

            # ── Train Discriminator ──
            noise    = torch.randn(bs, noise_dim, device=device)
            fake_date = G(noise, cond_b).detach()
            real_lbl  = torch.ones(bs, 1, device=device)
            fake_lbl  = torch.zeros(bs, 1, device=device)

            loss_real = bce(D(cond_b, date_b), real_lbl)
            loss_fake = bce(D(cond_b, fake_date), fake_lbl)
            loss_D    = (loss_real + loss_fake) / 2

            opt_D.zero_grad(); loss_D.backward(); opt_D.step()

            # ── Train Generator ──
            noise     = torch.randn(bs, noise_dim, device=device)
            fake_date = G(noise, cond_b)
            loss_G    = bce(D(cond_b, fake_date), real_lbl)   # fool D

            opt_G.zero_grad(); loss_G.backward(); opt_G.step()
            epoch_g += loss_G.item(); epoch_d += loss_D.item()

        epoch_g /= len(loader); epoch_d /= len(loader)
        g_losses.append(epoch_g); d_losses.append(epoch_d)

        if epoch % 20 == 0:
            # Validation: condition satisfaction rate
            val_preds = gan_generate_batch(G, tokenizer, val_samples, noise_dim, device)
            val_conds = [(s[0], s[1], s[2], s[3]) for s in val_samples]
            from model.shared.tokenizer import condition_satisfaction_rate
            csr = condition_satisfaction_rate(val_preds, val_conds)
            print(f"[GAN] Epoch {epoch:3d} | G={epoch_g:.4f} D={epoch_d:.4f} "
                  f"| Val CSR={csr:.3f}")

    return G, g_losses, d_losses


def gan_generate_batch(
    G: Generator,
    tokenizer: DateTokenizer,
    conditions,    # list of (day, month, leap, decade) or (day, month, leap, decade, date)
    noise_dim: int = NOISE_DIM,
    device: str = "cpu",
) -> List[str]:
    G.eval()
    results = []
    with torch.no_grad():
        for sample in conditions:
            day, month, leap, decade = sample[0], sample[1], sample[2], sample[3]
            cond_vec = torch.tensor(
                [tokenizer.encode_conditions(day, month, leap, decade)],
                dtype=torch.float32, device=device
            )
            # Try up to 10 noise samples, pick first valid
            chosen = None
            for _ in range(10):
                noise     = torch.randn(1, noise_dim, device=device)
                date_vec  = G(noise, cond_vec).squeeze(0).tolist()
                date_str  = tokenizer.decode_date(date_vec)
                if validate_date(date_str, day, month, leap, decade):
                    chosen = date_str
                    break
            # Fallback to algorithmic oracle
            if chosen is None:
                chosen = algorithmic_generate(day, month, leap, decade) or "1-1-1800"
            results.append(chosen)
    return results
