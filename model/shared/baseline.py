"""
Algorithmic baseline: given conditions, exhaustively find ALL valid dates
in [1800, 2200] and pick one at random.

This is NOT a neural model but is used as:
  1. Evaluation oracle — check if a generated date is valid.
  2. Fallback inside neural models if the generated date fails validation.
"""

import random
import datetime
from typing import Optional, List

from model.shared.tokenizer import (
    MONTH_TO_NUM, DAYS, is_leap_year, days_in_month, weekday_name
)


def find_valid_dates(day_cond: str, month_cond: str,
                     leap_cond: str, decade_cond: str,
                     max_results: int = 500) -> List[str]:
    """
    Enumerate all dates in the given decade + month, filter by day and leap.
    Returns a list of valid date strings (dd-mm-yyyy).
    """
    decade  = int(decade_cond)
    month   = MONTH_TO_NUM[month_cond]
    want_leap = leap_cond == "True"
    results: List[str] = []

    for year_suffix in range(10):        # decade * 10 .. decade * 10 + 9
        year = decade * 10 + year_suffix
        if not (1800 <= year <= 2200):
            continue
        if is_leap_year(year) != want_leap:
            continue
        dim = days_in_month(month, year)
        for day in range(1, dim + 1):
            try:
                wd = weekday_name(day, month, year)
            except ValueError:
                continue
            if wd == day_cond:
                results.append(f"{day}-{month}-{year}")
            if len(results) >= max_results:
                return results
    return results


def algorithmic_generate(day_cond: str, month_cond: str,
                          leap_cond: str, decade_cond: str,
                          seed: Optional[int] = None) -> Optional[str]:
    """Return a random valid date for the given conditions, or None."""
    rng = random.Random(seed)
    candidates = find_valid_dates(day_cond, month_cond, leap_cond, decade_cond)
    if not candidates:
        return None
    return rng.choice(candidates)
