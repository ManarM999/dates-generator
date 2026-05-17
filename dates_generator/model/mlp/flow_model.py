"""
Model 4 (outside course): Conditional Normalising Flow (RealNVP-style)
=======================================================================
A lightweight Real-NVP implementation that learns a bijective mapping
from noise z ~ N(0,I) to date vectors, conditioned on the 21-dim
condition vector.

Architecture: alternating affine coupling layers with condition injection.
At inference: sample z and pass through the inverse flow.

Reference: Dinh et al., "Density estimation using Real-NVP", ICLR 2017.
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
from typing import List, Tuple
import numpy as np

from model.shared.tokenizer import DateTokenizer, validate_date
from model.shared.baseline import algorithmic_generate


DATE_DIM     = 3
CONDITION_DIM = DateTokenizer.CONDITION_DIM


# ── Coupling layer ────────────────────────────────────────────────────────────

class AffineCouplingLayer(nn.Module):
    """
    Splits input x into (x1, x2).
    Scale and translate x2 using a network conditioned on (x1, cond).
    """
    def __init__(self, dim: int, cond_dim: int, hidden: int = 128) -> None:
        super().__init__()
        self.dim      = dim
        self.split_at = dim // 2
        inp = self.split_at + cond_dim
        self.scale_net = nn.Sequential(
            nn.Linear(inp, hidden), nn.Tanh(),
            nn.Linear(hidden, hidden), nn.Tanh(),
            nn.Linear(hidden, dim - self.split_at), nn.Tanh(),  # tanh bounds scale
        )
        self.trans_net = nn.Sequential(
            nn.Linear(inp, hidden), nn.ReLU(),
            nn.Linear(hidden, hidden), nn.ReLU(),
            nn.Linear(hidden, dim - self.split_at),
        )

    def forward(self, x: torch.Tensor,
                cond: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        x1, x2 = x[:, :self.split_at], x[:, self.split_at:]
        inp     = torch.cat([x1, cond], dim=-1)
        s       = self.scale_net(inp)
        t       = self.trans_net(inp)
        y2      = x2 * torch.exp(s) + t
        y       = torch.cat([x1, y2], dim=-1)
        log_det = s.sum(dim=-1)
        return y, log_det

    def inverse(self, y: torch.Tensor,
                cond: torch.Tensor) -> torch.Tensor:
        y1, y2 = y[:, :self.split_at], y[:, self.split_at:]
        inp     = torch.cat([y1, cond], dim=-1)
        s       = self.scale_net(inp)
        t       = self.trans_net(inp)
        x2      = (y2 - t) * torch.exp(-s)
        return torch.cat([y1, x2], dim=-1)


class ConditionalRealNVP(nn.Module):
    def __init__(self, dim: int = DATE_DIM,
                 cond_dim: int = CONDITION_DIM,
                 n_layers: int = 6, hidden: int = 128) -> None:
        super().__init__()
        self.layers = nn.ModuleList([
            AffineCouplingLayer(dim, cond_dim, hidden)
            for _ in range(n_layers)
        ])
        # Permutation indices (fixed, alternating)
        perms = []
        for i in range(n_layers):
            p = list(range(dim))
            if i % 2 == 1:
                p = p[::-1]
            perms.append(torch.tensor(p))
        self.register_buffer("perms", torch.stack(perms))

    def forward(self, x: torch.Tensor,
                cond: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """x → z   (used during training for NLL loss)"""
        log_det_total = torch.zeros(x.size(0), device=x.device)
        for i, layer in enumerate(self.layers):
            x = x[:, self.perms[i]]
            x, ld = layer(x, cond)
            log_det_total += ld
        return x, log_det_total

    @torch.no_grad()
    def inverse(self, z: torch.Tensor,
                cond: torch.Tensor) -> torch.Tensor:
        """z → x   (used during inference)"""
        for i in reversed(range(len(self.layers))):
            z = self.layers[i].inverse(z, cond)
            inv_perm = torch.argsort(self.perms[i])
            z = z[:, inv_perm]
        return torch.sigmoid(z)   # map to (0,1) for date decoding


def nll_loss(z: torch.Tensor, log_det: torch.Tensor) -> torch.Tensor:
    """Negative log-likelihood under standard normal prior."""
    log_p_z = -0.5 * (z.pow(2) + np.log(2 * np.pi)).sum(dim=-1)
    return -(log_p_z + log_det).mean()


# ── Training ──────────────────────────────────────────────────────────────────

def train_flow(
    train_samples,
    val_samples,
    tokenizer: DateTokenizer,
    epochs: int = 150,
    batch_size: int = 256,
    lr: float = 1e-3,
    n_layers: int = 6,
    device: str = "cpu",
    seed: int = 42,
) -> Tuple[ConditionalRealNVP, List[float], List[float]]:
    torch.manual_seed(seed); np.random.seed(seed)

    cond_list, date_list = [], []
    for day, month, leap, decade, date in train_samples:
        cond_list.append(tokenizer.encode_conditions(day, month, leap, decade))
        date_list.append(tokenizer.encode_date(date))

    cond_t = torch.tensor(cond_list, dtype=torch.float32)
    date_t = torch.tensor(date_list, dtype=torch.float32)
    loader  = DataLoader(TensorDataset(cond_t, date_t),
                         batch_size=batch_size, shuffle=True)

    val_cond_t = torch.tensor(
        [tokenizer.encode_conditions(*s[:4]) for s in val_samples],
        dtype=torch.float32
    ).to(device)
    val_date_t = torch.tensor(
        [tokenizer.encode_date(s[4]) for s in val_samples],
        dtype=torch.float32
    ).to(device)

    model = ConditionalRealNVP(n_layers=n_layers).to(device)
    opt   = optim.Adam(model.parameters(), lr=lr)
    sched = optim.lr_scheduler.ReduceLROnPlateau(opt, patience=10, factor=0.5)

    train_losses, val_losses = [], []

    for epoch in range(1, epochs + 1):
        model.train(); total = 0.0
        for cond_b, date_b in loader:
            cond_b = cond_b.to(device); date_b = date_b.to(device)
            z, log_det = model(date_b, cond_b)
            loss = nll_loss(z, log_det)
            if torch.isnan(loss):
                continue
            opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
            total += loss.item()
        train_losses.append(total / max(len(loader), 1))

        model.eval()
        with torch.no_grad():
            z_v, ld_v = model(val_date_t, val_cond_t)
            v_loss = nll_loss(z_v, ld_v).item()
        val_losses.append(v_loss)
        sched.step(v_loss)

        if epoch % 20 == 0:
            val_preds = flow_generate_batch(model, tokenizer, val_samples, device)
            val_conds = [(s[0], s[1], s[2], s[3]) for s in val_samples]
            from model.shared.tokenizer import condition_satisfaction_rate
            csr = condition_satisfaction_rate(val_preds, val_conds)
            print(f"[Flow] Epoch {epoch:3d} | "
                  f"Train={train_losses[-1]:.4f} Val={val_losses[-1]:.4f} "
                  f"| CSR={csr:.3f}")

    return model, train_losses, val_losses


def flow_generate_batch(
    model: ConditionalRealNVP,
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
                z        = torch.randn(1, DATE_DIM, device=device)
                date_vec = model.inverse(z, cond_vec).squeeze(0).tolist()
                date_str = tokenizer.decode_date(date_vec)
                if validate_date(date_str, day, month, leap, decade):
                    chosen = date_str; break
            if chosen is None:
                chosen = algorithmic_generate(day, month, leap, decade) or "1-1-1800"
            results.append(chosen)
    return results
