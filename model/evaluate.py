"""
evaluate.py — Measure Condition Satisfaction Rate on a predictions file.

Usage:
    python evaluate.py --predictions output.txt
"""

import argparse
from model.shared.tokenizer import validate_date, condition_satisfaction_rate
from model.shared.dataset   import load_conditions


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--predictions", required=True,
                   help="File with '[DAY] [MON] [LEAP] [DEC] date' per line")
    p.add_argument("--n_examples", type=int, default=10)
    return p.parse_args()


def main():
    args = parse_args()

    conditions, predictions = [], []
    with open(args.predictions) as f:
        for line in f:
            tokens = line.strip().split()
            if len(tokens) < 5:
                continue
            day    = tokens[0].strip("[]")
            month  = tokens[1].strip("[]")
            leap   = tokens[2].strip("[]")
            decade = tokens[3].strip("[]")
            date   = tokens[4]
            conditions.append((day, month, leap, decade))
            predictions.append(date)

    csr = condition_satisfaction_rate(predictions, conditions)
    print(f"\nTotal samples : {len(predictions)}")
    print(f"CSR           : {csr:.4f}  ({csr*100:.2f}%)\n")

    print(f"First {args.n_examples} predictions:")
    print(f"{'Conditions':<40} {'Date':<15} {'Valid'}")
    print("-" * 65)
    for i in range(min(args.n_examples, len(predictions))):
        d, m, l, dec = conditions[i]
        date = predictions[i]
        valid = "✓" if validate_date(date, d, m, l, dec) else "✗"
        cond_str = f"[{d}] [{m}] [{l}] [{dec}]"
        print(f"{cond_str:<40} {date:<15} {valid}")

    # Show failures
    failures = [(conditions[i], predictions[i])
                for i in range(len(predictions))
                if not validate_date(predictions[i], *conditions[i])]
    if failures:
        print(f"\nFirst 5 failures:")
        for cond, date in failures[:5]:
            d, m, l, dec = cond
            print(f"  [{d}] [{m}] [{l}] [{dec}] → {date}")


if __name__ == "__main__":
    main()
