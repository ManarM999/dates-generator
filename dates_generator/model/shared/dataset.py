"""
Dataset loading and splitting utilities for the Dates Generator task.
"""

import random
from typing import List, Tuple, Optional
from pathlib import Path

from model.shared.tokenizer import DateTokenizer, validate_date


Sample = Tuple[str, str, str, str, str]   # (day, month, leap, decade, date)


def load_dataset(path: str) -> List[Sample]:
    """Parse data.txt into a list of (day, month, leap, decade, date) tuples."""
    tokenizer = DateTokenizer()
    samples: List[Sample] = []
    with open(path, "r") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            tokens = line.split()
            if len(tokens) < 5:
                continue                       # skip condition-only lines
            day    = tokens[0].strip("[]")
            month  = tokens[1].strip("[]")
            leap   = tokens[2].strip("[]")
            decade = tokens[3].strip("[]")
            date   = tokens[4]
            samples.append((day, month, leap, decade, date))
    return samples


def load_conditions(path: str) -> List[Tuple[str, str, str, str]]:
    """Parse a conditions-only file (no date column)."""
    conditions = []
    with open(path, "r") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            tokens = line.split()
            day    = tokens[0].strip("[]")
            month  = tokens[1].strip("[]")
            leap   = tokens[2].strip("[]")
            decade = tokens[3].strip("[]")
            conditions.append((day, month, leap, decade))
    return conditions


def train_val_test_split(
    samples: List[Sample],
    val_ratio: float = 0.1,
    test_ratio: float = 0.1,
    seed: int = 42,
) -> Tuple[List[Sample], List[Sample], List[Sample]]:
    rng = random.Random(seed)
    data = samples.copy()
    rng.shuffle(data)
    n = len(data)
    n_test = int(n * test_ratio)
    n_val  = int(n * val_ratio)
    test   = data[:n_test]
    val    = data[n_test:n_test + n_val]
    train  = data[n_test + n_val:]
    return train, val, test


def format_output_line(day: str, month: str, leap: str, decade: str, date: str) -> str:
    return f"[{day}] [{month}] [{leap}] [{decade}] {date}"
