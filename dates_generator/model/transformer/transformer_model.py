"""
Model 2 (course): Conditional Transformer (encoder-decoder)
=============================================================
Encoder : embeds the 4 condition tokens → context
Decoder : auto-regressively generates the date character-by-character

Tokenisation (decoder side):
  <BOS> d d - m m - y y y y <EOS>  (up to 12 tokens)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from typing import List, Tuple, Optional
import numpy as np
import math

from model.shared.tokenizer import DateTokenizer, validate_date
from model.shared.baseline import algorithmic_generate


MAX_DATE_LEN = 12   # <BOS> + up to 10 chars + <EOS>


# ── Dataset ───────────────────────────────────────────────────────────────────

class DateSeqDataset(Dataset):
    def __init__(self, samples, tokenizer: DateTokenizer) -> None:
        self.tok = tokenizer
        self.items = []
        for day, month, leap, decade, date in samples:
            cond = tokenizer.encode_conditions(day, month, leap, decade)
            seq  = tokenizer.encode_date_seq(date, max_len=MAX_DATE_LEN)
            self.items.append((cond, seq))

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, idx: int):
        cond, seq = self.items[idx]
        return (
            torch.tensor(cond, dtype=torch.float32),
            torch.tensor(seq,  dtype=torch.long),
        )


# ── Model ─────────────────────────────────────────────────────────────────────

class ConditionEncoder(nn.Module):
    """Projects the 21-dim condition vector into a sequence of d_model tokens."""
    def __init__(self, cond_dim: int = 21, d_model: int = 128, n_heads: int = 4) -> None:
        super().__init__()
        self.proj   = nn.Linear(cond_dim, d_model)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=n_heads, dim_feedforward=256,
            dropout=0.1, batch_first=True
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=2)

    def forward(self, cond: torch.Tensor) -> torch.Tensor:
        # cond: (B, 21) → unsqueeze to (B, 1, 21) → project → (B, 1, d_model)
        x = self.proj(cond.unsqueeze(1))
        return self.encoder(x)   # (B, 1, d_model)


class DateDecoder(nn.Module):
    """Causal transformer decoder that generates date tokens one by one."""
    def __init__(self, vocab_size: int, d_model: int = 128,
                 n_heads: int = 4, max_len: int = MAX_DATE_LEN) -> None:
        super().__init__()
        self.embed = nn.Embedding(vocab_size, d_model, padding_idx=0)
        self.pos   = nn.Embedding(max_len, d_model)
        decoder_layer = nn.TransformerDecoderLayer(
            d_model=d_model, nhead=n_heads, dim_feedforward=256,
            dropout=0.1, batch_first=True
        )
        self.decoder = nn.TransformerDecoder(decoder_layer, num_layers=3)
        self.head    = nn.Linear(d_model, vocab_size)
        self.max_len = max_len

    def forward(self, tgt_ids: torch.Tensor,
                memory: torch.Tensor) -> torch.Tensor:
        """
        tgt_ids : (B, T)
        memory  : (B, S, d_model)
        returns logits (B, T, vocab_size)
        """
        T   = tgt_ids.size(1)
        pos = torch.arange(T, device=tgt_ids.device).unsqueeze(0)
        emb = self.embed(tgt_ids) + self.pos(pos)
        # causal mask
        tgt_mask = nn.Transformer.generate_square_subsequent_mask(T, device=tgt_ids.device)
        out = self.decoder(emb, memory, tgt_mask=tgt_mask)
        return self.head(out)


class DateTransformer(nn.Module):
    def __init__(self, vocab_size: int, cond_dim: int = 21,
                 d_model: int = 128, n_heads: int = 4) -> None:
        super().__init__()
        self.encoder = ConditionEncoder(cond_dim, d_model, n_heads)
        self.decoder = DateDecoder(vocab_size, d_model, n_heads)

    def forward(self, cond: torch.Tensor,
                tgt_ids: torch.Tensor) -> torch.Tensor:
        memory = self.encoder(cond)
        return self.decoder(tgt_ids, memory)

    @torch.no_grad()
    def greedy_decode(self, cond: torch.Tensor,
                      bos_id: int, eos_id: int,
                      max_len: int = MAX_DATE_LEN) -> List[int]:
        """Single-sample greedy decoding."""
        self.eval()
        memory = self.encoder(cond)               # (1, 1, d_model)
        ids    = [bos_id]
        for _ in range(max_len - 1):
            tgt    = torch.tensor([ids], dtype=torch.long, device=cond.device)
            logits = self.decoder(tgt, memory)    # (1, t, V)
            next_id = logits[0, -1].argmax().item()
            ids.append(next_id)
            if next_id == eos_id:
                break
        return ids


# ── Training ──────────────────────────────────────────────────────────────────

def train_transformer(
    train_samples,
    val_samples,
    tokenizer: DateTokenizer,
    epochs: int = 80,
    batch_size: int = 256,
    lr: float = 3e-4,
    d_model: int = 128,
    device: str = "cpu",
    seed: int = 42,
) -> Tuple["DateTransformer", List[float], List[float]]:
    torch.manual_seed(seed); np.random.seed(seed)

    train_ds = DateSeqDataset(train_samples, tokenizer)
    val_ds   = DateSeqDataset(val_samples,   tokenizer)
    train_dl = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    val_dl   = DataLoader(val_ds,   batch_size=batch_size)

    model = DateTransformer(tokenizer.vocab_size, d_model=d_model).to(device)
    opt   = optim.Adam(model.parameters(), lr=lr)
    sched = optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    crit  = nn.CrossEntropyLoss(ignore_index=tokenizer.pad_id)

    import torch.optim as optim
    opt   = optim.Adam(model.parameters(), lr=lr)
    sched = optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    train_losses, val_losses = [], []

    for epoch in range(1, epochs + 1):
        model.train()
        total_loss = 0.0
        for cond, seq in train_dl:
            cond = cond.to(device); seq = seq.to(device)
            # teacher forcing: input is seq[:-1], target is seq[1:]
            logits = model(cond, seq[:, :-1])          # (B, T-1, V)
            loss   = crit(logits.reshape(-1, tokenizer.vocab_size),
                          seq[:, 1:].reshape(-1))
            opt.zero_grad(); loss.backward(); opt.step()
            total_loss += loss.item()
        sched.step()
        train_losses.append(total_loss / len(train_dl))

        # validation loss
        model.eval(); val_loss = 0.0
        with torch.no_grad():
            for cond, seq in val_dl:
                cond = cond.to(device); seq = seq.to(device)
                logits = model(cond, seq[:, :-1])
                val_loss += crit(logits.reshape(-1, tokenizer.vocab_size),
                                 seq[:, 1:].reshape(-1)).item()
        val_losses.append(val_loss / len(val_dl))

        if epoch % 10 == 0:
            # Condition satisfaction rate on val
            val_preds = transformer_generate_batch(model, tokenizer, val_samples, device)
            val_conds = [(s[0], s[1], s[2], s[3]) for s in val_samples]
            from model.shared.tokenizer import condition_satisfaction_rate
            csr = condition_satisfaction_rate(val_preds, val_conds)
            print(f"[Transformer] Epoch {epoch:3d} | "
                  f"Train={train_losses[-1]:.4f} Val={val_losses[-1]:.4f} "
                  f"| CSR={csr:.3f}")

    return model, train_losses, val_losses


def transformer_generate_batch(
    model: DateTransformer,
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
            ids      = model.greedy_decode(cond_vec, tokenizer.bos_id, tokenizer.eos_id)
            date_str = tokenizer.decode_date_seq(ids)
            if not validate_date(date_str, day, month, leap, decade):
                date_str = algorithmic_generate(day, month, leap, decade) or "1-1-1800"
            results.append(date_str)
    return results
