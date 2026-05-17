"""
Tokenizer for the Dates Generator task.
Handles encoding of condition tokens and date strings.
"""

from typing import List, Tuple, Dict, Optional
import datetime


# ── Vocabulary ────────────────────────────────────────────────────────────────
DAYS   = ["MON", "TUE", "WED", "THU", "FRI", "SAT", "SUN"]
MONTHS = ["JAN", "FEB", "MAR", "APR", "MAY", "JUN",
          "JUL", "AUG", "SEP", "OCT", "NOV", "DEC"]
MONTH_TO_NUM: Dict[str, int] = {m: i + 1 for i, m in enumerate(MONTHS)}
NUM_TO_MONTH: Dict[int, str] = {v: k for k, v in MONTH_TO_NUM.items()}
DAY_TO_IDX: Dict[str, int] = {d: i for i, d in enumerate(DAYS)}
LEAP_TOKENS  = ["False", "True"]

# The decade token is an integer string like "196", "204", etc.
# We normalise it to [0, 1] using min/max decades in range 1800-2200.
MIN_DECADE = 180   # 1800s
MAX_DECADE = 220   # 2200s


class DateTokenizer:
    """
    Encodes a condition line into a fixed-length feature vector and
    decodes a generated date string back into a validated date.

    Condition feature vector (length = 7+12+1+1 = 21):
        - Day one-hot      : 7
        - Month one-hot    : 12
        - Leap year binary : 1
        - Decade normalised: 1
    """

    CONDITION_DIM = 21   # 7 + 12 + 1 + 1

    # ── Encode conditions ─────────────────────────────────────────────────────
    def encode_conditions(self, day: str, month: str,
                          leap: str, decade: str) -> List[float]:
        """Return a length-21 float list from the four raw token strings."""
        day_oh  = [1.0 if day == d else 0.0 for d in DAYS]
        mon_oh  = [1.0 if month == m else 0.0 for m in MONTHS]
        leap_v  = [1.0 if leap == "True" else 0.0]
        dec_v   = [(int(decade) - MIN_DECADE) / (MAX_DECADE - MIN_DECADE)]
        return day_oh + mon_oh + leap_v + dec_v

    def parse_condition_line(self, line: str) -> Tuple[str, str, str, str]:
        """
        Parse '[DAY] [MON] [LEAP] [DEC]' or '[DAY] [MON] [LEAP] [DEC] date'.
        Returns (day, month, leap, decade).
        """
        tokens = line.strip().split()
        day    = tokens[0].strip("[]")
        month  = tokens[1].strip("[]")
        leap   = tokens[2].strip("[]")
        decade = tokens[3].strip("[]")
        return day, month, leap, decade

    def encode_line(self, line: str) -> List[float]:
        """Encode a full or condition-only line to the condition vector."""
        day, month, leap, decade = self.parse_condition_line(line)
        return self.encode_conditions(day, month, leap, decade)

    # ── Decode conditions (from vector back to symbols) ───────────────────────
    def decode_conditions_from_vector(self, vec: List[float]) -> Tuple[str, str, str, str]:
        day    = DAYS[int(vec[:7].index(max(vec[:7])))]
        month  = MONTHS[int(vec[7:19].index(max(vec[7:19])))]
        leap   = "True" if vec[19] >= 0.5 else "False"
        decade = str(round(vec[20] * (MAX_DECADE - MIN_DECADE) + MIN_DECADE))
        return day, month, leap, decade

    # ── Date encoding / decoding ──────────────────────────────────────────────
    def encode_date(self, date_str: str) -> List[float]:
        """
        Encode 'dd-mm-yyyy' as normalised floats.
        Returns [day/31, month/12, year/2200].
        """
        parts = date_str.strip().split("-")
        day, month, year = int(parts[0]), int(parts[1]), int(parts[2])
        return [day / 31.0, month / 12.0, year / 2200.0]

    def decode_date(self, vec: List[float]) -> str:
        """Inverse of encode_date — returns 'dd-mm-yyyy'."""
        day   = max(1, min(31, round(vec[0] * 31)))
        month = max(1, min(12, round(vec[1] * 12)))
        year  = max(1800, min(2200, round(vec[2] * 2200)))
        return f"{day}-{month}-{year}"

    # ── Token-level (character/digit) encoding for autoregressive models ──────
    DATE_VOCAB = list("0123456789-") + ["<BOS>", "<EOS>", "<PAD>"]

    def __init__(self) -> None:
        self.ch2id: Dict[str, int] = {c: i for i, c in enumerate(self.DATE_VOCAB)}
        self.id2ch: Dict[int, str] = {i: c for c, i in self.ch2id.items()}
        self.pad_id = self.ch2id["<PAD>"]
        self.bos_id = self.ch2id["<BOS>"]
        self.eos_id = self.ch2id["<EOS>"]
        self.vocab_size = len(self.DATE_VOCAB)

    def encode_date_seq(self, date_str: str, max_len: int = 12) -> List[int]:
        """
        Encode 'dd-mm-yyyy' as a padded integer sequence with BOS/EOS.
        """
        tokens = [self.bos_id] + [self.ch2id[c] for c in date_str] + [self.eos_id]
        tokens += [self.pad_id] * (max_len - len(tokens))
        return tokens[:max_len]

    def decode_date_seq(self, ids: List[int]) -> str:
        """Decode a sequence of ids back to date string (strips BOS/EOS/PAD)."""
        chars = []
        for i in ids:
            c = self.id2ch.get(i, "")
            if c in ("<BOS>", "<PAD>"):
                continue
            if c == "<EOS>":
                break
            chars.append(c)
        return "".join(chars)


# ── Date validation ────────────────────────────────────────────────────────────
def is_leap_year(year: int) -> bool:
    return (year % 4 == 0 and year % 100 != 0) or (year % 400 == 0)


DAYS_IN_MONTH = [0, 31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31]


def days_in_month(month: int, year: int) -> int:
    if month == 2 and is_leap_year(year):
        return 29
    return DAYS_IN_MONTH[month]


def weekday_name(day: int, month: int, year: int) -> str:
    """Return 3-letter weekday name for a given date."""
    dt = datetime.date(year, month, day)
    return DAYS[dt.weekday()]


def validate_date(date_str: str,
                  day_cond: str, month_cond: str,
                  leap_cond: str, decade_cond: str) -> bool:
    """Return True if date_str satisfies all four conditions."""
    try:
        parts = date_str.strip().split("-")
        d, m, y = int(parts[0]), int(parts[1]), int(parts[2])
        if not (1 <= d <= days_in_month(m, y)):
            return False
        if not (1800 <= y <= 2200):
            return False
        if MONTH_TO_NUM[month_cond] != m:
            return False
        if (leap_cond == "True") != is_leap_year(y):
            return False
        if int(decade_cond) != y // 10:
            return False
        if weekday_name(d, m, y) != day_cond:
            return False
        return True
    except Exception:
        return False


def condition_satisfaction_rate(predictions: List[str],
                                 conditions: List[Tuple[str, str, str, str]]) -> float:
    """Compute fraction of predictions that satisfy all conditions."""
    assert len(predictions) == len(conditions)
    correct = sum(
        validate_date(pred, *cond)
        for pred, cond in zip(predictions, conditions)
    )
    return correct / len(predictions)
