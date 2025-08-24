#!/usr/bin/env python3
"""
anomaly_multivar.py
-------------------
Multivariate time-series anomaly detection for CSV files.

Approach
========
- Robustly clean numeric columns (forward fill, back fill, linear interpolation).
- Detect a *normal* training period using either:
    1) A label column if provided (e.g., "is_normal" / "label" etc.)
    2) A timestamp column + explicit --normal-start/--normal-end arguments
    3) Otherwise, the first N rows (>= 72) are used as normal.
- Train PCA on (scaled) normal data (RobustScaler).
- Score all rows with reconstruction error, then convert to 0..100 percentile scale.
- Attribute per-row top features by share of squared residuals (per-row contributions).
- Write a new CSV: original columns + "Abnormality_score" + "top_feature_1..7".

Why PCA?
--------
PCA is fast, robust for global anomalies, and gives a principled way to compute
per-row residuals; the squared residual share provides an intuitive attribution.

Command-line usage
------------------
python anomaly_multivar.py \
  --input path/to/input.csv \
  --output path/to/output.csv \
  --normal-start "2004-01-01 00:00:00" \
  --normal-end   "2004-01-05 23:59:59"

Run `python anomaly_multivar.py -h` for all options.

Author: ChatGPT
License: MIT
"""
from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass
from typing import List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.preprocessing import RobustScaler


# --------------------------- Settings dataclass ---------------------------

@dataclass
class Settings:
    normal_start: Optional[str] = None
    normal_end: Optional[str] = None
    min_normal_rows: int = 72
    variance_keep: float = 0.99
    min_components: int = 2
    max_components: Optional[int] = None
    top_k: int = 7
    min_contrib_pct_for_feature: float = 0.01  # 1%


# --------------------------- Utility functions ---------------------------

def find_timestamp_column(df: pd.DataFrame, explicit: Optional[str] = None) -> Optional[str]:
    if explicit and explicit in df.columns:
        # Validate parseability
        try:
            pd.to_datetime(df[explicit])
            return explicit
        except Exception:
            pass

    candidates = [c for c in df.columns if c.lower() in {"timestamp", "time", "datetime", "date"}]
    for c in candidates:
        try:
            pd.to_datetime(df[c])
            return c
        except Exception:
            continue

    for c in df.columns:
        if df[c].dtype == "object":
            sample = df[c].dropna().astype(str).head(10)
            ok = 0
            for v in sample:
                try:
                    pd.to_datetime(v)
                    ok += 1
                except Exception:
                    pass
            if ok >= max(3, len(sample) // 2):
                return c
    return None


def select_numeric_columns(df: pd.DataFrame, exclude: List[str]) -> List[str]:
    num_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    return [c for c in num_cols if c not in exclude]


def clean_numeric(df: pd.DataFrame, feature_cols: List[str]) -> pd.DataFrame:
    out = df.copy()
    out[feature_cols] = out[feature_cols].replace([np.inf, -np.inf], np.nan)
    out[feature_cols] = out[feature_cols].ffill().bfill()
    try:
        out[feature_cols] = out[feature_cols].interpolate(method="time", limit_direction="both")
    except Exception:
        out[feature_cols] = out[feature_cols].interpolate(method="linear", limit_direction="both")
    for c in feature_cols:
        if out[c].isna().any():
            out[c] = out[c].fillna(out[c].median())
    return out


def choose_normal_mask(
    df: pd.DataFrame,
    settings: Settings,
    timestamp_col: Optional[str],
    label_col: Optional[str],
) -> pd.Series:
    # 1) label/flag route
    if label_col and label_col in df.columns:
        vals = df[label_col]
        if vals.dtype == bool:
            return vals.fillna(False)
        series = vals.astype(str).str.strip().str.lower()
        mask = series.isin({"1", "true", "normal", "ok", "yes"})
        return mask

    # 2) timestamp + explicit window
    if timestamp_col is not None and (settings.normal_start and settings.normal_end):
        ts = pd.to_datetime(df[timestamp_col], errors="coerce")
        start = pd.to_datetime(settings.normal_start)
        end = pd.to_datetime(settings.normal_end)
        mask = (ts >= start) & (ts <= end)
        if mask.sum() >= settings.min_normal_rows:
            return mask.fillna(False)

    # 3) Fallback: first block of rows
    rows = min(max(settings.min_normal_rows, int(0.1 * len(df))), len(df))
    idx = df.index[:rows]
    return df.index.isin(idx)


def fit_pca(X_train: np.ndarray, settings: Settings) -> Tuple[PCA, RobustScaler]:
    scaler = RobustScaler()
    Xs = scaler.fit_transform(X_train)

    n_features = Xs.shape[1]
    n_components_max = settings.max_components or n_features
    n_components = min(n_features, n_components_max)

    probe = PCA(n_components=n_components, svd_solver="full", random_state=42)
    probe.fit(Xs)
    cumsum = np.cumsum(probe.explained_variance_ratio_)
    k = np.searchsorted(cumsum, settings.variance_keep) + 1
    k = max(settings.min_components, min(k, n_components))

    pca = PCA(n_components=k, svd_solver="full", random_state=42)
    pca.fit(Xs)
    return pca, scaler


def compute_scores_and_contrib(
    X: np.ndarray, pca: PCA, scaler: RobustScaler, feature_names: List[str]
) -> Tuple[np.ndarray, np.ndarray]:
    Xs = scaler.transform(X)
    Xs_proj = pca.inverse_transform(pca.transform(Xs))
    residual = Xs - Xs_proj
    resid2 = residual ** 2
    # L2 reconstruction error
    raw_scores = np.sqrt(np.sum(resid2, axis=1))
    # Per-row share
    row_sum = resid2.sum(axis=1, keepdims=True)
    row_sum[row_sum == 0] = 1.0
    contrib = resid2 / row_sum
    return raw_scores, contrib


def percentile_scale(scores: np.ndarray) -> np.ndarray:
    sorted_scores = np.sort(scores)
    n = len(sorted_scores)
    ranks = np.searchsorted(sorted_scores, scores, side="right")
    return (ranks / n) * 100.0


def build_output(
    df: pd.DataFrame,
    feature_cols: List[str],
    raw_scores: np.ndarray,
    contrib: np.ndarray,
    settings: Settings,
) -> pd.DataFrame:
    out = df.copy()
    out["Abnormality_score"] = percentile_scale(raw_scores).round(2)

    # Rank features per row by contribution, tie-break alphabetically
    alpha_idx = {name: i for i, name in enumerate(sorted(feature_cols))}
    k = settings.top_k
    th = settings.min_contrib_pct_for_feature

    # Prepare top-k names per row
    top_names = []
    for r in contrib:
        items = list(enumerate(r))  # (feature_idx, share)
        items.sort(key=lambda t: (-t[1], alpha_idx[feature_cols[t[0]]]))
        sel = [feature_cols[i] for i, share in items if share >= th][:k]
        while len(sel) < k:
            sel.append("")
        top_names.append(sel)

    for j in range(k):
        out[f"top_feature_{j+1}"] = [row[j] for row in top_names]
    return out


# --------------------------- CLI / Main ---------------------------------

def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Detect anomalies in multivariate time-series CSV and append scores + top features."
    )
    p.add_argument("--input", required=True, help="Path to input CSV")
    p.add_argument("--output", required=True, help="Path to output CSV")
    p.add_argument("--timestamp-col", help="Name of the timestamp column (optional).")
    p.add_argument("--label-col", help="Name of a normal/label column (optional).")
    p.add_argument("--normal-start", help="Normal period start datetime (e.g., '2004-01-01 00:00:00')")
    p.add_argument("--normal-end", help="Normal period end datetime (e.g., '2004-01-05 23:59:59')")

    p.add_argument("--variance-keep", type=float, default=0.99, help="PCA variance to keep (default 0.99)")
    p.add_argument("--min-components", type=int, default=2, help="Minimum PCA components (default 2)")
    p.add_argument("--max-components", type=int, help="Maximum PCA components (default: all)")

    p.add_argument("--top-k", type=int, default=7, help="Number of top features to output (default 7)")
    p.add_argument("--min-contrib", type=float, default=0.01, help="Minimum share for a feature to appear (default 0.01)")

    return p.parse_args(argv)


def main(argv: Optional[List[str]] = None) -> int:
    args = parse_args(argv)
    settings = Settings(
        normal_start=args.normal_start,
        normal_end=args.normal_end,
        variance_keep=args.variance_keep,
        min_components=args.min_components,
        max_components=args.max_components,
        top_k=args.top_k,
        min_contrib_pct_for_feature=args.min_contrib,
    )

    # Load data
    df = pd.read_csv(args.input)

    # Timestamp detection & ordering
    ts_col = find_timestamp_column(df, explicit=args.timestamp_col)
    if ts_col is not None:
        df[ts_col] = pd.to_datetime(df[ts_col], errors="coerce")
        df = df.sort_values(by=ts_col).reset_index(drop=True)
        df = df.set_index(ts_col, drop=False)  # keep a copy as a regular column

    # Feature selection
    exclude = [ts_col] if ts_col else []
    feature_cols = select_numeric_columns(df, exclude=exclude)
    if not feature_cols:
        print("ERROR: No numeric columns found in the input CSV.", file=sys.stderr)
        return 2

    # Clean & basic QA
    df_clean = clean_numeric(df, feature_cols)

    # Drop constant columns
    nunique = df_clean[feature_cols].nunique(dropna=False)
    feature_cols = [c for c in feature_cols if nunique[c] > 1]
    if not feature_cols:
        print("WARNING: All numeric columns had zero variance. Keeping the first one just to proceed.")
        feature_cols = [select_numeric_columns(df_clean, exclude=exclude)[0]]

    # Choose normal mask
    normal_mask = choose_normal_mask(df_clean, settings, ts_col, args.label_col)
    if normal_mask.sum() < settings.min_normal_rows:
        # Expand to first min_normal_rows rows to ensure fit
        normal_mask.iloc[: settings.min_normal_rows] = True

    X_train = df_clean.loc[normal_mask, feature_cols].values.astype(float)
    X_all = df_clean[feature_cols].values.astype(float)

    # Fit model
    pca, scaler = fit_pca(X_train, settings)

    # Score & attribute
    raw_scores, contrib = compute_scores_and_contrib(X_all, pca, scaler, feature_cols)

    # Build output
    out = build_output(df_clean.reset_index(drop=True), feature_cols, raw_scores, contrib, settings)

    # Save
    out.to_csv(args.output, index=False)

    # Print quick sanity metrics for training window
    train_scores = raw_scores[normal_mask.values]
    mean_s = float(np.mean(train_scores))
    max_s = float(np.max(train_scores))
    pct_s = float(np.percentile(percentile_scale(train_scores), 99))

    print(f"[OK] Wrote: {args.output}")
    print(f"[Info] Features used ({len(feature_cols)}): {feature_cols}")
    print(f"[Info] Training window rows: {int(normal_mask.sum())}")
    print(f"[Info] Training reconstruction error (raw): mean={mean_s:.4f}, max={max_s:.4f}")
    print(f"[Info] Training percentile scores (0..100): 99th={pct_s:.2f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
