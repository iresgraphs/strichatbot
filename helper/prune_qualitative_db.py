# prune_qualitative_db.py
"""
Run-ONCE optimisation helper for the qualitative regulatory-measures database.

Schema (wide format), one row per country / sector / policy-area / measure:
    - Answer_in_2014 ... Answer_in_2025   (the yearly answers, e.g. Yes/No)
    - STRI_in_2014   ... STRI_in_2025     (the measure's yearly score contribution)
    - plus country / sector / policy-area / measure / source / comment columns

It drops every row that is BOTH:
    - all STRI_in_* scores are 0 (or blank), AND
    - the Answer_in_* values never changed since 2014.

Rows kept therefore satisfy: (some yearly score != 0) OR (answer changed at least once).

Usage:
    python prune_qualitative_db.py input.xlsx pruned.parquet
    python prune_qualitative_db.py input.csv  pruned.csv
"""
import re
import argparse
import pandas as pd

# answer cells treated as "no answer recorded"
_EMPTY = {"", "nan", "none", "na", "n/a", ".", "-"}

# column detectors: keyword, then (non-digits), then a 4-digit year
ANSWER_RE = re.compile(r"(?i)answer\D*((?:19|20)\d{2})")
SCORE_RE = re.compile(r"(?i)stri\D*((?:19|20)\d{2})")


def _read(path: str) -> pd.DataFrame:
    ext = path.lower().rsplit(".", 1)[-1]
    if ext in ("xlsx", "xls"):
        return pd.read_excel(path)
    if ext == "parquet":
        return pd.read_parquet(path)
    if ext in ("csv", "txt"):
        return pd.read_csv(path, low_memory=False)
    raise ValueError(f"Unsupported input format: .{ext}")


def _write(df: pd.DataFrame, path: str) -> None:
    ext = path.lower().rsplit(".", 1)[-1]
    if ext in ("xlsx", "xls"):
        df.to_excel(path, index=False)
    elif ext == "parquet":
        df.to_parquet(path, index=False)
    elif ext in ("csv", "txt"):
        df.to_csv(path, index=False)
    else:
        raise ValueError(f"Unsupported output format: .{ext}")


def detect_cols(columns, pattern) -> list[str]:
    """Return columns matching `pattern`, ordered chronologically by their year."""
    pairs = []
    for c in columns:
        m = pattern.search(str(c))
        if m:
            pairs.append((int(m.group(1)), c))
    pairs.sort(key=lambda t: t[0])
    return [c for _, c in pairs]


def row_has_change(row, answer_cols) -> bool:
    """True if the non-empty answers across the Answer_in_* columns are not all identical."""
    seq = []
    for c in answer_cols:
        v = row[c]
        if pd.isna(v):
            continue
        s = str(v).strip().lower()
        if s in _EMPTY:
            continue
        seq.append(s)
    return any(a != b for a, b in zip(seq, seq[1:]))


def prune(in_path: str, out_path: str) -> pd.DataFrame:
    df = _read(in_path)

    answer_cols = detect_cols(df.columns, ANSWER_RE)
    score_cols = detect_cols(df.columns, SCORE_RE)
    if not answer_cols:
        raise ValueError("No Answer_in_YYYY columns detected.")
    if not score_cols:
        raise ValueError("No STRI_in_YYYY columns detected.")

    # any non-zero score across the row's yearly scores (blanks treated as 0)
    score_block = df[score_cols].apply(pd.to_numeric, errors="coerce").fillna(0.0)
    any_score_nonzero = (score_block != 0.0).any(axis=1)

    # any change in the yearly answers
    changed = df.apply(lambda r: row_has_change(r, answer_cols), axis=1)

    keep = any_score_nonzero | changed
    pruned = df.loc[keep].copy()

    print(f"Answer columns : {answer_cols}")
    print(f"Score columns  : {score_cols}")
    print(f"Rows in                  : {len(df):,}")
    print(f"Kept (score!=0 OR Δ)     : {len(pruned):,}")
    print(f"Dropped (all-zero, no Δ) : {len(df) - len(pruned):,}")
    print(f"  - kept for some score  : {int(any_score_nonzero.sum()):,}")
    print(f"  - kept for change      : {int(changed.sum()):,}")

    _write(pruned, out_path)
    print(f"Saved pruned DB -> {out_path}")
    return pruned


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Prune dead rows from the qualitative STRI measures DB.")
    ap.add_argument("input", help="Path to source DB (.xlsx/.csv/.parquet)")
    ap.add_argument("output", help="Path to write pruned DB (.xlsx/.csv/.parquet)")
    args = ap.parse_args()
    prune(args.input, args.output)