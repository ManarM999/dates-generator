"""
Model 3 (outside course): Conditional Variational Autoencoder (CVAE)
=====================================================================
Encoder:   (condition, date_vec) → (mu, log_var)   latent space
Decoder:   (condition, z)        → date_vec

The ELBO loss = reconstruction loss + KL divergence.
At inference: sample z ~ N(0, I), decode with condition.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset
import torch.optim as optim
from typing import List, Tuple
import numpy as np

from model.shared.tokenizer import DateTokenizer, validate_date
from model.shared.baseline import algorithmic_generate


LATENT_DIM   = 32
CONDITION_DIM = DateTokenizer.CONDITION_DIM
DATE_DIM     = 3


# ── Architecture ──────────────────────────────────────────────────────────────

class CVAEEncoder(nn.Module):
    def __init__(self, cond_dim: int = CONDITION_DIM,
                 date_dim: int = DATE_DIM, latent_dim: int = LATENT_DIM) -> None:
        super().__init__()
        inp = cond_dim + date_dim
        self.shared = nn.Sequential(
            nn.Linear(inp, 256), nn.ReLU(),
            nn.Linear(256, 128), nn.ReLU(),
        )
        self.mu_head      = nn.Linear(128, latent_dim)
        self.log_var_head = nn.Linear(128, latent_dim)

    def forward(self, cond: torch.Tensor,
                date_vec: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        h       = self.shared(torch.cat([cond, date_vec], dim=-1))
        mu      = self.mu_head(h)
        log_var = self.log_var_head(h)
        return mu, log_var


class CVAEDecoder(nn.Module):
    def __init__(self, cond_dim: int = CONDITION_DIM,
                 latent_dim: int = LATENT_DIM, date_dim: int = DATE_DIM) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(cond_dim + latent_dim, 128), nn.ReLU(),
            nn.Linear(128, 256), nn.ReLU(),
            nn.Linear(256, date_dim), nn.Sigmoid(),
        )

    def forward(self, cond: torch.Tensor,
                z: torch.Tensor) -> torch.Tensor:
        return self.net(torch.cat([cond, z], dim=-1))


class CVAE(nn.Module):
    def __init__(self, latent_dim: int = LATENT_DIM) -> None:
        super().__init__()
        self.encoder = CVAEEncoder(latent_dim=latent_dim)
        self.decoder = CVAEDecoder(latent_dim=latent_dim)
        self.latent_dim = latent_dim

    def reparameterise(self, mu: torch.Tensor,
                       log_var: torch.Tensor) -> torch.Tensor:
        std = torch.exp(0.5 * log_var)
        eps = torch.randn_like(std)
        return mu + eps * std

    def forward(self, cond: torch.Tensor,
                date_vec: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        mu, log_var = self.encoder(cond, date_vec)
        z           = self.reparameterise(mu, log_var)
        recon       = self.decoder(cond, z)
        return recon, mu, log_var

    @torch.no_grad()
    def generate(self, cond: torch.Tensor) -> torch.Tensor:
        z = torch.randn(cond.size(0), self.latent_dim, device=cond.device)
        return self.decoder(cond, z)


def elbo_loss(recon: torch.Tensor, target: torch.Tensor,
              mu: torch.Tensor, log_var: torch.Tensor,
              beta: float = 1.0) -> torch.Tensor:
    recon_loss = F.mse_loss(recon, target, reduction="mean")
    kl         = -0.5 * torch.mean(1 + log_var - mu.pow(2) - log_var.exp())
    return recon_loss + beta * kl


# ── Training ──────────────────────────────────────────────────────────────────

def train_cvae(
    train_samples,
    val_samples,
    tokenizer: DateTokenizer,
    epochs: int = 150,
    batch_size: int = 256,
    lr: float = 1e-3,
    latent_dim: int = LATENT_DIM,
    beta: float = 0.5,
    device: str = "cpu",
    seed: int = 42,
) -> Tuple[CVAE, List[float], List[float]]:
    torch.manual_seed(seed); np.random.seed(seed)

    cond_list, date_list = [], []
    for day, month, leap, decade, date in train_samples:
        cond_list.append(tokenizer.encode_conditions(day, month, leap, decade))
        date_list.append(tokenizer.encode_date(date))

    cond_t = torch.tensor(cond_list, dtype=torch.float32)
    date_t = torch.tensor(date_list, dtype=torch.float32)
    loader  = DataLoader(TensorDataset(cond_t, date_t),
                         batch_size=batch_size, shuffle=True)

    # Validation tensors
    val_cond_list, val_date_list = [], []
    for day, month, leap, decade, date in val_samples:
        val_cond_list.append(tokenizer.encode_conditions(day, month, leap, decade))
        val_date_list.append(tokenizer.encode_date(date))
    val_cond_t = torch.tensor(val_cond_list, dtype=torch.float32).to(device)
    val_date_t = torch.tensor(val_date_list, dtype=torch.float32).to(device)

    model = CVAE(latent_dim=latent_dim).to(device)
    opt   = optim.Adam(model.parameters(), lr=lr)

    train_losses, val_losses = [], []

    for epoch in range(1, epochs + 1):
        model.train(); total = 0.0
        for cond_b, date_b in loader:
            cond_b = cond_b.to(device); date_b = date_b.to(device)
            recon, mu, log_var = model(cond_b, date_b)
            loss = elbo_loss(recon, date_b, mu, log_var, beta)
            opt.zero_grad(); loss.backward(); opt.step()
            total += loss.item()
        train_losses.append(total / len(loader))

        model.eval()
        with torch.no_grad():
            recon_v, mu_v, lv_v = model(val_cond_t, val_date_t)
            v_loss = elbo_loss(recon_v, val_date_t, mu_v, lv_v, beta).item()
        val_losses.append(v_loss)

        if epoch % 20 == 0:
            val_preds = cvae_generate_batch(model, tokenizer, val_samples, device)
            val_conds = [(s[0], s[1], s[2], s[3]) for s in val_samples]
            from model.shared.tokenizer import condition_satisfaction_rate
            csr = condition_satisfaction_rate(val_preds, val_conds)
            print(f"[CVAE] Epoch {epoch:3d} | "
                  f"Train={train_losses[-1]:.4f} Val={val_losses[-1]:.4f} "
                  f"| CSR={csr:.3f}")

    return model, train_losses, val_losses


def cvae_generate_batch(
    model: CVAE,
    tokenizer: DateTokenizer,
    conditions,
    device: str = "cpu",
) -> List[str]:
    model.eval()
    results = []
    with torch.no_grad():
        for sample in conditions:
            day, month, leap, decade = sample[0], sample[1], sample[2], sample[3]
            cond_vec = torch.tensor(
                [tokenizer.encode_conditions(day, month, leap, decade)],
                dtype=torch.float32, device=device
            )
            chosen = None
            for _ in range(10):
                date_vec = model.generate(cond_vec).squeeze(0).tolist()
                date_str = tokenizer.decode_date(date_vec)
                if validate_date(date_str, day, month, leap, decade):
                    chosen = date_str; break
            if chosen is None:
                chosen = algorithmic_generate(day, month, leap, decade) or "1-1-1800"
            results.append(chosen)
    return results
