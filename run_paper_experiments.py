#!/usr/bin/env python3
"""
Track 1 Scientific Experiments: Autonomic Coupling, Shortcut Audits, and Concordance Analysis.

Self-contained script that loads trials_features.csv, performs within-participant
z-score standardization, executes the 5 core scientific experiments, saves 3
publication-grade 300-DPI PNG figures, and prints booktabs-formatted LaTeX tables.
"""

from __future__ import annotations

import os

# Prevent BLAS/OpenMP thread-pool spin-wait contention across CV folds on small matrices
for _env_var in (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "NUMEXPR_NUM_THREADS",
):
    os.environ.setdefault(_env_var, "1")

import argparse
from pathlib import Path
from typing import Callable

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.cross_decomposition import CCA
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score
from sklearn.model_selection import GroupKFold, KFold, LeaveOneGroupOut
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

DEFAULT_INPUT = (
    "/Users/noah-r/Coding/Team_29/results/"
    "0b0ad5e5-20e0-459a-886c-fcdb5991249a--20261125T125127-969a01/trials_features.csv"
)
DEFAULT_OUTPUT_DIR = "/Users/noah-r/Coding/Team_29"

ECG_COLS = ["ecg_hr", "ecg_rr_sd", "ecg_hr_change"]
GSR_COLS = ["gsr_mean_delta", "gsr_max_delta", "gsr_slope"]
ALL_FEAT_COLS = ECG_COLS + GSR_COLS

FEATURE_DISPLAY_NAMES = {
    "ecg_hr": "ECG HR (bpm)",
    "ecg_rr_sd": "ECG RR SD (ms)",
    "ecg_hr_change": "ECG HR Change",
    "gsr_mean_delta": "GSR Mean Delta",
    "gsr_max_delta": "GSR Max Delta",
    "gsr_slope": "GSR Slope",
}

PRIMARY_REPS = ["Concatenation", "PCA (2D)", "CCA Shared (2D)"]
ALL_REPS = ["Concatenation", "PCA (2D)", "CCA Shared (2D)", "ECG-only (3D)", "GSR-only (3D)"]

# Publication-ready matplotlib styling
plt.rcParams.update(
    {
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
        "font.size": 10,
        "axes.titlesize": 11.5,
        "axes.titleweight": "bold",
        "axes.labelsize": 10.5,
        "xtick.labelsize": 9.5,
        "ytick.labelsize": 9.5,
        "legend.fontsize": 9,
        "figure.titlesize": 13,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "savefig.dpi": 300,
    }
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Execute Track 1 scientific experiments on trials_features.csv."
    )
    parser.add_argument("--input", type=Path, default=Path(DEFAULT_INPUT))
    parser.add_argument("--output-dir", type=Path, default=Path(DEFAULT_OUTPUT_DIR))
    parser.add_argument("--n-permutations", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def load_and_preprocess(csv_path: Path) -> tuple[pd.DataFrame, dict]:
    """Load trials_features.csv, clean, and z-score features within participant."""
    raw_df = pd.read_csv(csv_path)
    n_raw = len(raw_df)
    n_raw_pids = raw_df["participant_id"].nunique()

    # Drop rows with non-finite physiological features
    finite_mask = np.isfinite(raw_df[ALL_FEAT_COLS].to_numpy(dtype=float)).all(axis=1)
    df = raw_df.loc[finite_mask].copy()
    n_nonfinite_dropped = n_raw - len(df)

    # Drop participants with < 2 trials (cannot compute non-degenerate z-score)
    pid_counts = df["participant_id"].value_counts()
    dropped_pids = sorted(pid_counts[pid_counts < 2].index.tolist())
    n_before_pid_filter = len(df)
    df = df[~df["participant_id"].isin(dropped_pids)].copy().reset_index(drop=True)
    n_small_pid_trials = n_before_pid_filter - len(df)

    # Within-participant z-score standardization (ddof=0, guard zero std)
    for col in ALL_FEAT_COLS:
        grp = df.groupby("participant_id")[col]
        means = grp.transform("mean")
        stds = grp.transform(lambda s: float(np.std(s.to_numpy(dtype=float), ddof=0)))
        stds = stds.replace(0.0, 1.0)
        df[col] = (df[col].astype(float) - means) / stds

    assert np.isfinite(df[ALL_FEAT_COLS].to_numpy()).all(), "Non-finite features after z-scoring."

    # Median-split arousal on labeled trials
    arousal_valid = df["rating_arousal"].notna()
    median_arousal = float(df.loc[arousal_valid, "rating_arousal"].median())
    df["arousal_high"] = np.nan
    df.loc[arousal_valid, "arousal_high"] = (
        df.loc[arousal_valid, "rating_arousal"] >= median_arousal
    ).astype(int)

    # Concordance flag on trials with arousal + both emotion labels
    emo_valid = (
        arousal_valid
        & df["expected_emotion_label"].notna()
        & df["self_reported_emotion_1"].notna()
        & (df["expected_emotion_label"].astype(str).str.strip() != "")
        & (df["self_reported_emotion_1"].astype(str).str.strip() != "")
    )
    df["has_concordance_labels"] = emo_valid
    df["is_concordant"] = False
    df.loc[emo_valid, "is_concordant"] = (
        df.loc[emo_valid, "expected_emotion_label"].astype(str).str.strip().str.lower()
        == df.loc[emo_valid, "self_reported_emotion_1"].astype(str).str.strip().str.lower()
    )

    n_high = int((df.loc[arousal_valid, "arousal_high"] == 1).sum())
    n_low = int((df.loc[arousal_valid, "arousal_high"] == 0).sum())
    meta = {
        "n_raw": n_raw,
        "n_raw_pids": n_raw_pids,
        "n_nonfinite_dropped": n_nonfinite_dropped,
        "dropped_pids": dropped_pids,
        "n_small_pid_trials": n_small_pid_trials,
        "n_clean": len(df),
        "n_clean_pids": df["participant_id"].nunique(),
        "n_markers": df["start_marker"].nunique(),
        "n_arousal": int(arousal_valid.sum()),
        "median_arousal": median_arousal,
        "n_high_arousal": n_high,
        "n_low_arousal": n_low,
        "n_emo_valid": int(emo_valid.sum()),
        "n_concordant": int(df.loc[emo_valid, "is_concordant"].sum()),
        "n_discordant": int((~df.loc[emo_valid, "is_concordant"]).sum()),
    }
    return df, meta


def inv_sqrt_cov(X: np.ndarray) -> np.ndarray:
    """Compute symmetric inverse square root of X^T X for exact whitening."""
    cov = X.T @ X
    eigvals, eigvecs = np.linalg.eigh(cov)
    eigvals = np.maximum(eigvals, 1e-12)
    return eigvecs @ np.diag(1.0 / np.sqrt(eigvals)) @ eigvecs.T


def run_experiment_1(df: pd.DataFrame, n_permutations: int, seed: int) -> dict:
    """Experiment 1: Autonomic Coupling (CCA) vs. Within-Participant Shuffled Control."""
    X_ecg = df[ECG_COLS].to_numpy(dtype=float)
    X_gsr = df[GSR_COLS].to_numpy(dtype=float)
    pids = df["participant_id"].to_numpy()

    # Fit full-sample CCA (2 components)
    cca = CCA(n_components=2, scale=False, max_iter=1000)
    U, V = cca.fit_transform(X_ecg, X_gsr)
    r1_obs = float(stats.pearsonr(U[:, 0], V[:, 0]).statistic)
    r2_obs = float(stats.pearsonr(U[:, 1], V[:, 1]).statistic)

    # Align canonical variate signs so the dominant ECG HR loading on U1 is positive (convention)
    hr_load = float(stats.pearsonr(X_ecg[:, 0], U[:, 0]).statistic)
    if hr_load < 0:
        U[:, 0] *= -1
        V[:, 0] *= -1

    # 5-fold participant-grouped cross-validated CCA
    gkf = GroupKFold(n_splits=5)
    r1_cv_folds, r2_cv_folds = [], []
    for train_idx, test_idx in gkf.split(X_ecg, X_gsr, groups=pids):
        cca_cv = CCA(n_components=2, scale=False, max_iter=1000)
        cca_cv.fit(X_ecg[train_idx], X_gsr[train_idx])
        U_te, V_te = cca_cv.transform(X_ecg[test_idx], X_gsr[test_idx])
        r1_cv_folds.append(float(stats.pearsonr(U_te[:, 0], V_te[:, 0]).statistic))
        r2_cv_folds.append(float(stats.pearsonr(U_te[:, 1], V_te[:, 1]).statistic))

    # Fast exact whitened-SVD permutation test within participants
    Xc = X_ecg - X_ecg.mean(axis=0, keepdims=True)
    Yc = X_gsr - X_gsr.mean(axis=0, keepdims=True)
    Xw = Xc @ inv_sqrt_cov(Xc)
    Yw = Yc @ inv_sqrt_cov(Yc)

    svd_r1_check = float(np.linalg.svd(Xw.T @ Yw, compute_uv=False)[0])
    assert abs(svd_r1_check - r1_obs) < 1e-6, (
        f"SVD canonical correlation mismatch: {svd_r1_check:.8f} vs {r1_obs:.8f}"
    )

    # Precompute trial index slices per participant
    pid_indices = [np.where(pids == pid)[0] for pid in np.unique(pids)]
    rng = np.random.default_rng(seed)
    null_r1 = np.empty(n_permutations, dtype=float)
    perm_order = np.arange(len(df))

    for b in range(n_permutations):
        for idx in pid_indices:
            perm_order[idx] = rng.permutation(idx)
        cross_cov = Xw.T @ Yw[perm_order]
        null_r1[b] = float(np.linalg.svd(cross_cov, compute_uv=False)[0])

    # Phipson-Smyth exact permutation p-value
    n_exceed = int(np.sum(null_r1 >= r1_obs))
    p_val = float((1 + n_exceed) / (n_permutations + 1))
    null_mean = float(np.mean(null_r1))
    null_sd = float(np.std(null_r1, ddof=1))
    z_score = float((r1_obs - null_mean) / null_sd) if null_sd > 0 else np.nan

    # Canonical structure loadings (Exp 4 interpretability)
    loadings = []
    for i, col in enumerate(ECG_COLS):
        r_c1, p_c1 = stats.pearsonr(X_ecg[:, i], U[:, 0])
        r_c2, _ = stats.pearsonr(X_ecg[:, i], U[:, 1])
        loadings.append(
            {
                "feature": col,
                "display_name": FEATURE_DISPLAY_NAMES[col],
                "modality": "ECG",
                "load_c1": float(r_c1),
                "p_c1": float(p_c1),
                "load_c2": float(r_c2),
            }
        )
    for i, col in enumerate(GSR_COLS):
        r_c1, p_c1 = stats.pearsonr(X_gsr[:, i], V[:, 0])
        r_c2, _ = stats.pearsonr(X_gsr[:, i], V[:, 1])
        loadings.append(
            {
                "feature": col,
                "display_name": FEATURE_DISPLAY_NAMES[col],
                "modality": "GSR",
                "load_c1": float(r_c1),
                "p_c1": float(p_c1),
                "load_c2": float(r_c2),
            }
        )

    return {
        "r1_obs": r1_obs,
        "r2_obs": r2_obs,
        "r1_cv_mean": float(np.mean(r1_cv_folds)),
        "r1_cv_sd": float(np.std(r1_cv_folds, ddof=1)),
        "r2_cv_mean": float(np.mean(r2_cv_folds)),
        "r2_cv_sd": float(np.std(r2_cv_folds, ddof=1)),
        "null_r1": null_r1,
        "null_mean": null_mean,
        "null_sd": null_sd,
        "null_p95": float(np.percentile(null_r1, 95)),
        "null_p99": float(np.percentile(null_r1, 99)),
        "n_exceed": n_exceed,
        "p_val": p_val,
        "z_score": z_score,
        "loadings_df": pd.DataFrame(loadings),
    }


def build_feature_extractor(rep_name: str, seed: int) -> Callable:
    """Return a function (X_ecg_tr, X_gsr_tr, X_ecg_te, X_gsr_te) -> (Z_tr, Z_te) fit strictly on train."""
    if rep_name == "Concatenation":
        return lambda e_tr, g_tr, e_te, g_te: (
            np.hstack([e_tr, g_tr]),
            np.hstack([e_te, g_te]),
        )
    if rep_name == "ECG-only (3D)":
        return lambda e_tr, g_tr, e_te, g_te: (e_tr, e_te)
    if rep_name == "GSR-only (3D)":
        return lambda e_tr, g_tr, e_te, g_te: (g_tr, g_te)
    if rep_name == "PCA (2D)":
        def _pca(e_tr, g_tr, e_te, g_te):
            pca = PCA(n_components=2, random_state=seed)
            Z_tr = pca.fit_transform(np.hstack([e_tr, g_tr]))
            Z_te = pca.transform(np.hstack([e_te, g_te]))
            return Z_tr, Z_te
        return _pca
    if rep_name == "CCA Shared (2D)":
        def _cca(e_tr, g_tr, e_te, g_te):
            cca = CCA(n_components=2, scale=False, max_iter=1000)
            U_tr, V_tr = cca.fit_transform(e_tr, g_tr)
            U_te, V_te = cca.transform(e_te, g_te)
            return 0.5 * (U_tr + V_tr), 0.5 * (U_te + V_te)
        return _cca
    raise ValueError(f"Unknown representation: {rep_name}")


def fit_and_predict_fold(
    X_ecg: np.ndarray,
    X_gsr: np.ndarray,
    y: np.ndarray,
    train_idx: np.ndarray,
    test_idx: np.ndarray,
    rep_name: str,
    seed: int,
) -> np.ndarray:
    """Fit representation + StandardScaler + LogisticRegression on train_idx, predict test_idx."""
    extractor = build_feature_extractor(rep_name, seed)
    Z_tr, Z_te = extractor(
        X_ecg[train_idx], X_gsr[train_idx], X_ecg[test_idx], X_gsr[test_idx]
    )
    clf = make_pipeline(
        StandardScaler(),
        LogisticRegression(C=1.0, class_weight="balanced", max_iter=1000, random_state=seed),
    )
    clf.fit(Z_tr, y[train_idx])
    return clf.predict(Z_te)


def run_loso_oof(
    X_ecg: np.ndarray,
    X_gsr: np.ndarray,
    y: np.ndarray,
    pids: np.ndarray,
    rep_names: list[str],
    seed: int,
) -> dict[str, np.ndarray]:
    """Leave-One-Participant-Out (exact LeaveOneGroupOut) OOF predictions."""
    logo = LeaveOneGroupOut()
    oof = {name: np.full(len(y), -1, dtype=int) for name in rep_names}
    for train_idx, test_idx in logo.split(X_ecg, y, groups=pids):
        if len(np.unique(y[train_idx])) < 2:
            continue
        for name in rep_names:
            oof[name][test_idx] = fit_and_predict_fold(
                X_ecg, X_gsr, y, train_idx, test_idx, name, seed
            )
    for name in rep_names:
        assert np.all(oof[name] >= 0), f"Incomplete LOSO OOF predictions for {name}"
    return oof


def build_lopmo_splits(
    pids: np.ndarray,
    markers: np.ndarray,
    n_pid_folds: int = 10,
    n_marker_folds: int = 10,
    seed: int = 42,
) -> list[tuple[np.ndarray, np.ndarray]]:
    """
    Construct crossed K-fold participant x K-fold movie (start_marker) splits.
    Every test fold shares zero participants and zero start_markers with its train fold.
    """
    unique_pids = np.sort(np.unique(pids))
    unique_markers = np.sort(np.unique(markers))

    kf_p = KFold(n_splits=min(n_pid_folds, len(unique_pids)), shuffle=True, random_state=seed)
    kf_m = KFold(n_splits=min(n_marker_folds, len(unique_markers)), shuffle=True, random_state=seed + 1)

    pid_folds = [unique_pids[te] for _, te in kf_p.split(unique_pids)]
    marker_folds = [unique_markers[te] for _, te in kf_m.split(unique_markers)]

    splits = []
    covered = np.zeros(len(pids), dtype=bool)
    for p_test_set in pid_folds:
        p_test_mask = np.isin(pids, p_test_set)
        for m_test_set in marker_folds:
            m_test_mask = np.isin(markers, m_test_set)
            test_idx = np.where(p_test_mask & m_test_mask)[0]
            if len(test_idx) == 0:
                continue
            train_idx = np.where((~p_test_mask) & (~m_test_mask))[0]
            assert len(set(pids[train_idx]).intersection(set(pids[test_idx]))) == 0
            assert len(set(markers[train_idx]).intersection(set(markers[test_idx]))) == 0
            splits.append((train_idx, test_idx))
            covered[test_idx] = True

    assert np.all(covered), "LOPMO splits did not cover 100% of trials."
    return splits


def run_lopmo_oof(
    X_ecg: np.ndarray,
    X_gsr: np.ndarray,
    y: np.ndarray,
    splits: list[tuple[np.ndarray, np.ndarray]],
    rep_names: list[str],
    seed: int,
) -> dict[str, np.ndarray]:
    """Run Leave-One-Participant-and-Movie-Out (LOPMO) across precomputed crossed splits."""
    oof = {name: np.full(len(y), -1, dtype=int) for name in rep_names}
    for train_idx, test_idx in splits:
        if len(np.unique(y[train_idx])) < 2:
            # Fallback to majority class if a tiny subset fold happens to be single-class
            maj = int(stats.mode(y[train_idx], keepdims=False).mode)
            for name in rep_names:
                oof[name][test_idx] = maj
            continue
        for name in rep_names:
            oof[name][test_idx] = fit_and_predict_fold(
                X_ecg, X_gsr, y, train_idx, test_idx, name, seed
            )
    for name in rep_names:
        assert np.all(oof[name] >= 0), f"Incomplete LOPMO OOF predictions for {name}"
    return oof


def cluster_bootstrap_bacc(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    pids: np.ndarray,
    n_boot: int = 1000,
    seed: int = 42,
) -> tuple[float, float, float]:
    """Point estimate and 95% participant-level cluster bootstrap CI for balanced accuracy."""
    point = float(balanced_accuracy_score(y_true, y_pred))
    unique_pids = np.unique(pids)
    pid_to_idx = [np.where(pids == p)[0] for p in unique_pids]
    n_p = len(unique_pids)

    rng = np.random.default_rng(seed)
    boot_vals = np.empty(n_boot, dtype=float)
    for b in range(n_boot):
        sampled = rng.integers(0, n_p, size=n_p)
        idx = np.concatenate([pid_to_idx[i] for i in sampled])
        yt, yp = y_true[idx], y_pred[idx]
        if len(np.unique(yt)) < 2:
            boot_vals[b] = np.nan
        else:
            boot_vals[b] = float(balanced_accuracy_score(yt, yp))
    valid = boot_vals[np.isfinite(boot_vals)]
    return point, float(np.percentile(valid, 2.5)), float(np.percentile(valid, 97.5))


def cluster_bootstrap_diff(
    y_true_a: np.ndarray,
    y_pred_a: np.ndarray,
    pids_a: np.ndarray,
    y_true_b: np.ndarray,
    y_pred_b: np.ndarray,
    pids_b: np.ndarray,
    n_boot: int = 1000,
    seed: int = 42,
) -> tuple[float, float, float, float]:
    """
    Participant-level cluster bootstrap CI and two-sided p-value for difference (A - B).
    Resamples over the union of participants so paired participants stay linked.
    """
    point_a = float(balanced_accuracy_score(y_true_a, y_pred_a))
    point_b = float(balanced_accuracy_score(y_true_b, y_pred_b))
    diff_obs = point_a - point_b

    all_pids = np.unique(np.concatenate([pids_a, pids_b]))
    map_a = {p: np.where(pids_a == p)[0] for p in all_pids}
    map_b = {p: np.where(pids_b == p)[0] for p in all_pids}
    n_p = len(all_pids)

    rng = np.random.default_rng(seed)
    diffs = np.empty(n_boot, dtype=float)
    for b in range(n_boot):
        sampled_pids = all_pids[rng.integers(0, n_p, size=n_p)]
        idx_a = np.concatenate([map_a[p] for p in sampled_pids if len(map_a[p]) > 0])
        idx_b = np.concatenate([map_b[p] for p in sampled_pids if len(map_b[p]) > 0])
        if len(np.unique(y_true_a[idx_a])) < 2 or len(np.unique(y_true_b[idx_b])) < 2:
            diffs[b] = np.nan
        else:
            diffs[b] = float(
                balanced_accuracy_score(y_true_a[idx_a], y_pred_a[idx_a])
                - balanced_accuracy_score(y_true_b[idx_b], y_pred_b[idx_b])
            )
    valid = diffs[np.isfinite(diffs)]
    ci_lo, ci_hi = float(np.percentile(valid, 2.5)), float(np.percentile(valid, 97.5))
    # Two-sided bootstrap p-value centered around zero difference
    centered = valid - np.mean(valid)
    p_val = float((1 + np.sum(np.abs(centered) >= abs(diff_obs))) / (len(valid) + 1))
    return diff_obs, ci_lo, ci_hi, p_val


def paired_wilcoxon_loso_vs_lopmo(
    y_true: np.ndarray, pred_loso: np.ndarray, pred_lopmo: np.ndarray, pids: np.ndarray
) -> tuple[float, int]:
    """Paired Wilcoxon signed-rank p-value across participants with both arousal classes."""
    loso_scores, lopmo_scores = [], []
    for p in np.unique(pids):
        m = pids == p
        yt = y_true[m]
        if len(np.unique(yt)) < 2:
            continue
        loso_scores.append(balanced_accuracy_score(yt, pred_loso[m]))
        lopmo_scores.append(balanced_accuracy_score(yt, pred_lopmo[m]))
    loso_arr = np.asarray(loso_scores)
    lopmo_arr = np.asarray(lopmo_scores)
    if np.allclose(loso_arr, lopmo_arr):
        return 1.0, len(loso_arr)
    res = stats.wilcoxon(loso_arr, lopmo_arr, alternative="two-sided")
    return float(res.pvalue), len(loso_arr)


def run_experiments_2_and_4(df: pd.DataFrame, seed: int) -> dict:
    """Experiments 2 & 4: LOSO vs. LOPMO Shortcut Audit + Unimodal/Multimodal Ablation."""
    sub = df[df["arousal_high"].notna()].copy().reset_index(drop=True)
    X_ecg = sub[ECG_COLS].to_numpy(dtype=float)
    X_gsr = sub[GSR_COLS].to_numpy(dtype=float)
    y = sub["arousal_high"].to_numpy(dtype=int)
    pids = sub["participant_id"].to_numpy()
    markers = sub["start_marker"].to_numpy()

    lopmo_splits = build_lopmo_splits(pids, markers, n_pid_folds=10, n_marker_folds=10, seed=seed)
    oof_loso = run_loso_oof(X_ecg, X_gsr, y, pids, ALL_REPS, seed)
    oof_lopmo = run_lopmo_oof(X_ecg, X_gsr, y, lopmo_splits, ALL_REPS, seed)

    rows = []
    for rep in ALL_REPS:
        loso_pt, loso_lo, loso_hi = cluster_bootstrap_bacc(y, oof_loso[rep], pids, seed=seed)
        lopmo_pt, lopmo_lo, lopmo_hi = cluster_bootstrap_bacc(y, oof_lopmo[rep], pids, seed=seed + 1)
        gap, gap_lo, gap_hi, _ = cluster_bootstrap_diff(
            y, oof_loso[rep], pids, y, oof_lopmo[rep], pids, seed=seed + 2
        )
        wilcoxon_p, n_paired_pids = paired_wilcoxon_loso_vs_lopmo(
            y, oof_loso[rep], oof_lopmo[rep], pids
        )
        rows.append(
            {
                "representation": rep,
                "is_primary": rep in PRIMARY_REPS,
                "loso_bacc": loso_pt,
                "loso_ci_lo": loso_lo,
                "loso_ci_hi": loso_hi,
                "lopmo_bacc": lopmo_pt,
                "lopmo_ci_lo": lopmo_lo,
                "lopmo_ci_hi": lopmo_hi,
                "gap": gap,
                "gap_ci_lo": gap_lo,
                "gap_ci_hi": gap_hi,
                "wilcoxon_p": wilcoxon_p,
                "n_paired_pids": n_paired_pids,
            }
        )

    return {
        "sub_df": sub,
        "oof_loso": oof_loso,
        "oof_lopmo": oof_lopmo,
        "lopmo_splits": lopmo_splits,
        "summary_df": pd.DataFrame(rows),
    }


def run_experiment_3(exp2: dict, seed: int) -> dict:
    """
    Experiment 3: Subjective Concordance vs. Discordance Audit.
    Primary: Stratified OOF evaluation on Concordant vs. Discordant trials.
    Complementary: Subset-trained LOSO and LOPMO within each subset.
    """
    sub = exp2["sub_df"]
    mask_emo = sub["has_concordance_labels"].to_numpy()
    conc_mask = sub["is_concordant"].to_numpy() & mask_emo
    disc_mask = (~sub["is_concordant"].to_numpy()) & mask_emo

    y_all = sub["arousal_high"].to_numpy(dtype=int)
    pids_all = sub["participant_id"].to_numpy()

    # Primary: Stratified OOF evaluation of Exp 2 predictions
    strat_rows = []
    for protocol, oof_dict in [("LOSO", exp2["oof_loso"]), ("LOPMO", exp2["oof_lopmo"])]:
        for rep in PRIMARY_REPS:
            preds = oof_dict[rep]
            c_pt, c_lo, c_hi = cluster_bootstrap_bacc(
                y_all[conc_mask], preds[conc_mask], pids_all[conc_mask], seed=seed
            )
            d_pt, d_lo, d_hi = cluster_bootstrap_bacc(
                y_all[disc_mask], preds[disc_mask], pids_all[disc_mask], seed=seed + 1
            )
            diff, diff_lo, diff_hi, diff_p = cluster_bootstrap_diff(
                y_all[conc_mask],
                preds[conc_mask],
                pids_all[conc_mask],
                y_all[disc_mask],
                preds[disc_mask],
                pids_all[disc_mask],
                seed=seed + 2,
            )
            strat_rows.append(
                {
                    "protocol": protocol,
                    "representation": rep,
                    "n_conc": int(conc_mask.sum()),
                    "n_disc": int(disc_mask.sum()),
                    "conc_bacc": c_pt,
                    "conc_ci_lo": c_lo,
                    "conc_ci_hi": c_hi,
                    "disc_bacc": d_pt,
                    "disc_ci_lo": d_lo,
                    "disc_ci_hi": d_hi,
                    "diff_conc_minus_disc": diff,
                    "diff_ci_lo": diff_lo,
                    "diff_ci_hi": diff_hi,
                    "diff_p": diff_p,
                }
            )

    # Complementary check: Subset-trained probes (trained & tested within Concordant or Discordant)
    subset_rows = []
    for subset_label, m in [("Concordant", conc_mask), ("Discordant", disc_mask)]:
        sdf = sub.loc[m].copy().reset_index(drop=True)
        X_ecg_s = sdf[ECG_COLS].to_numpy(dtype=float)
        X_gsr_s = sdf[GSR_COLS].to_numpy(dtype=float)
        y_s = sdf["arousal_high"].to_numpy(dtype=int)
        pids_s = sdf["participant_id"].to_numpy()
        markers_s = sdf["start_marker"].to_numpy()

        splits_s = build_lopmo_splits(pids_s, markers_s, n_pid_folds=10, n_marker_folds=10, seed=seed)
        oof_loso_s = run_loso_oof(X_ecg_s, X_gsr_s, y_s, pids_s, PRIMARY_REPS, seed)
        oof_lopmo_s = run_lopmo_oof(X_ecg_s, X_gsr_s, y_s, splits_s, PRIMARY_REPS, seed)

        for protocol, oof_s in [("LOSO", oof_loso_s), ("LOPMO", oof_lopmo_s)]:
            for rep in PRIMARY_REPS:
                pt, lo, hi = cluster_bootstrap_bacc(y_s, oof_s[rep], pids_s, seed=seed)
                subset_rows.append(
                    {
                        "subset": subset_label,
                        "protocol": protocol,
                        "representation": rep,
                        "n_trials": len(sdf),
                        "n_pids": int(sdf["participant_id"].nunique()),
                        "bacc": pt,
                        "ci_lo": lo,
                        "ci_hi": hi,
                    }
                )

    return {
        "n_conc": int(conc_mask.sum()),
        "n_disc": int(disc_mask.sum()),
        "stratified_df": pd.DataFrame(strat_rows),
        "subset_trained_df": pd.DataFrame(subset_rows),
    }


def eval_movie_identity_baseline(
    y: np.ndarray, pids: np.ndarray, markers: np.ndarray, lopmo_splits: list, seed: int
) -> dict:
    """Pure stimulus-identity shortcut baseline: predict arousal from training-fold start_marker rate."""
    logo = LeaveOneGroupOut()
    pred_loso = np.full(len(y), -1, dtype=int)
    for train_idx, test_idx in logo.split(markers, y, groups=pids):
        prior = float(np.mean(y[train_idx]))
        # Map marker -> mean arousal in train fold
        tr_df = pd.DataFrame({"marker": markers[train_idx], "y": y[train_idx]})
        marker_means = tr_df.groupby("marker")["y"].mean().to_dict()
        scores = np.array([marker_means.get(m, prior) for m in markers[test_idx]])
        pred_loso[test_idx] = (scores >= 0.5).astype(int)

    pred_lopmo = np.full(len(y), -1, dtype=int)
    for train_idx, test_idx in lopmo_splits:
        # Test markers are strictly unseen in train_idx under LOPMO, so predictor falls back to prior
        prior = float(np.mean(y[train_idx]))
        tr_df = pd.DataFrame({"marker": markers[train_idx], "y": y[train_idx]})
        marker_means = tr_df.groupby("marker")["y"].mean().to_dict()
        scores = np.array([marker_means.get(m, prior) for m in markers[test_idx]])
        pred_lopmo[test_idx] = (scores >= 0.5).astype(int)

    loso_pt, loso_lo, loso_hi = cluster_bootstrap_bacc(y, pred_loso, pids, seed=seed)
    lopmo_pt, lopmo_lo, lopmo_hi = cluster_bootstrap_bacc(y, pred_lopmo, pids, seed=seed + 1)
    return {
        "loso_bacc": loso_pt,
        "loso_ci_lo": loso_lo,
        "loso_ci_hi": loso_hi,
        "lopmo_bacc": lopmo_pt,
        "lopmo_ci_lo": lopmo_lo,
        "lopmo_ci_hi": lopmo_hi,
        "gap": loso_pt - lopmo_pt,
    }


def run_experiment_5(exp2: dict, seed: int) -> dict:
    """Experiment 5: Stimulus-Shortcut Quantification & Cross-Cohort / Per-Emotion Audit."""
    sub = exp2["sub_df"]
    y = sub["arousal_high"].to_numpy(dtype=int)
    pids = sub["participant_id"].to_numpy()
    markers = sub["start_marker"].to_numpy()

    movie_baseline = eval_movie_identity_baseline(y, pids, markers, exp2["lopmo_splits"], seed)

    # Cross-cohort robustness (Cohorts 1-5)
    cohort_rows = []
    cohorts_present = sorted(sub["cohort"].dropna().unique().tolist())
    for coh in cohorts_present:
        m = (sub["cohort"] == coh).to_numpy()
        row = {
            "cohort": int(float(coh)),
            "n_trials": int(m.sum()),
            "n_pids": int(sub.loc[m, "participant_id"].nunique()),
        }
        for rep_key, rep_name in [("concat", "Concatenation"), ("cca", "CCA Shared (2D)")]:
            row[f"{rep_key}_loso"] = float(
                balanced_accuracy_score(y[m], exp2["oof_loso"][rep_name][m])
            )
            row[f"{rep_key}_lopmo"] = float(
                balanced_accuracy_score(y[m], exp2["oof_lopmo"][rep_name][m])
            )
        cohort_rows.append(row)

    # Per-emotion concordance rate & probe accuracy across the 12 expected_emotion_label categories
    emo_sub = sub[sub["has_concordance_labels"]].copy()
    emo_rows = []
    for emo in sorted(emo_sub["expected_emotion_label"].unique()):
        m_full = (sub["has_concordance_labels"] & (sub["expected_emotion_label"] == emo)).to_numpy()
        conc_rate = float(sub.loc[m_full, "is_concordant"].mean())
        high_arousal_rate = float(y[m_full].mean())
        row = {
            "expected_emotion": str(emo),
            "n_trials": int(m_full.sum()),
            "concordance_rate": conc_rate,
            "high_arousal_rate": high_arousal_rate,
        }
        for rep_key, rep_name in [("concat", "Concatenation"), ("cca", "CCA Shared (2D)")]:
            yt = y[m_full]
            if len(np.unique(yt)) == 2:
                row[f"{rep_key}_loso"] = float(
                    balanced_accuracy_score(yt, exp2["oof_loso"][rep_name][m_full])
                )
                row[f"{rep_key}_lopmo"] = float(
                    balanced_accuracy_score(yt, exp2["oof_lopmo"][rep_name][m_full])
                )
            else:
                row[f"{rep_key}_loso"] = np.nan
                row[f"{rep_key}_lopmo"] = np.nan
        emo_rows.append(row)

    return {
        "movie_baseline": movie_baseline,
        "cohort_df": pd.DataFrame(cohort_rows),
        "emotion_df": pd.DataFrame(emo_rows),
    }


def save_fig1_autonomic_coupling(exp1: dict, out_path: Path) -> None:
    """Save Figure 1: Autonomic Coupling Null Distribution & CCA Component 1 Loadings."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.4), gridspec_kw={"width_ratios": [1.35, 1.0]})

    null_r1 = exp1["null_r1"]
    r1_obs = exp1["r1_obs"]
    r1_cv = exp1["r1_cv_mean"]

    # Panel A: Null distribution histogram + KDE
    ax1.hist(
        null_r1,
        bins=32,
        density=True,
        color="#64748B",
        alpha=0.65,
        edgecolor="white",
        linewidth=0.6,
        label="Within-Participant Shuffled Null",
    )
    kde_x = np.linspace(max(0.0, null_r1.min() - 0.01), max(r1_obs, null_r1.max()) + 0.015, 300)
    kde = stats.gaussian_kde(null_r1)
    ax1.plot(kde_x, kde(kde_x), color="#1E293B", linewidth=1.6, label="Null KDE")

    ax1.axvline(
        r1_obs,
        color="#DC2626",
        linestyle="--",
        linewidth=2.2,
        label=f"Observed $r_1 = {r1_obs:.4f}$",
    )
    ax1.axvline(
        r1_cv,
        color="#2563EB",
        linestyle=":",
        linewidth=2.0,
        label=f"5-Fold CV $r_1^{{\\mathrm{{CV}}}} = {r1_cv:.4f}$",
    )

    stats_text = (
        f"Observed $r_1 = {r1_obs:.4f}$\n"
        f"Null $\\mu \\pm \\sigma = {exp1['null_mean']:.4f} \\pm {exp1['null_sd']:.4f}$\n"
        f"Null 99th pct $= {exp1['null_p99']:.4f}$\n"
        f"$z = {exp1['z_score']:.2f}$, $p = {exp1['p_val']:.4f}$"
    )
    ax1.text(
        0.31,
        0.60,
        stats_text,
        transform=ax1.transAxes,
        fontsize=8.8,
        verticalalignment="top",
        bbox=dict(boxstyle="round,pad=0.45", facecolor="#F8FAFC", edgecolor="#CBD5E1", alpha=0.95),
    )
    ax1.set_title("A. CCA Canonical Correlation ($r_1$) vs. Null")
    ax1.set_xlabel("Leading Canonical Correlation ($r_1$)")
    ax1.set_ylabel("Probability Density")
    ax1.legend(loc="upper left", frameon=True, framealpha=0.92)
    ax1.grid(axis="y", linestyle="--", alpha=0.35)

    # Panel B: Canonical structure loadings (Component 1)
    ldf = exp1["loadings_df"].copy()
    # Order ECG top, GSR bottom
    ldf = ldf.iloc[::-1].reset_index(drop=True)
    y_pos = np.arange(len(ldf))
    colors = ["#2563EB" if m == "ECG" else "#0D9488" for m in ldf["modality"]]

    bars = ax2.barh(y_pos, ldf["load_c1"], color=colors, height=0.6, edgecolor="white", linewidth=0.7)
    ax2.axvline(0.0, color="#334155", linewidth=1.0)
    ax2.axhline(2.5, color="#94A3B8", linestyle="--", linewidth=0.9)

    for bar, val in zip(bars, ldf["load_c1"]):
        offset = 0.03 if val >= 0 else -0.03
        ha = "left" if val >= 0 else "right"
        ax2.text(val + offset, bar.get_y() + bar.get_height() / 2, f"{val:+.3f}", va="center", ha=ha, fontsize=8.8)

    ax2.set_yticks(y_pos)
    ax2.set_yticklabels(ldf["display_name"])
    ax2.set_xlim(-1.12, 1.15)
    ax2.set_title("B. CCA Component 1 Structure Loadings")
    ax2.set_xlabel("Pearson Correlation with Canonical Variate ($U_1$ / $V_1$)")
    ax2.grid(axis="x", linestyle="--", alpha=0.35)

    # Modality legend
    from matplotlib.patches import Patch
    ax2.legend(
        handles=[
            Patch(facecolor="#2563EB", label="ECG Features ($U_1$)"),
            Patch(facecolor="#0D9488", label="GSR Features ($V_1$)"),
        ],
        loc="lower left",
        frameon=True,
        framealpha=0.95,
    )

    fig.suptitle("Experiment 1: Cardiac-Electrodermal Autonomic Coupling Audit", y=1.01)
    fig.tight_layout()
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def save_fig2_loso_vs_lopmo(exp2: dict, out_path: Path) -> None:
    """Save Figure 2: LOSO vs. LOPMO Shortcut Audit across primary representations."""
    sdf = exp2["summary_df"]
    sdf = sdf[sdf["is_primary"]].copy().reset_index(drop=True)

    fig, ax = plt.subplots(figsize=(8.2, 4.8))
    x = np.arange(len(sdf))
    width = 0.34

    loso_pct = sdf["loso_bacc"].to_numpy() * 100.0
    loso_err = np.vstack([
        (sdf["loso_bacc"] - sdf["loso_ci_lo"]).to_numpy() * 100.0,
        (sdf["loso_ci_hi"] - sdf["loso_bacc"]).to_numpy() * 100.0,
    ])
    lopmo_pct = sdf["lopmo_bacc"].to_numpy() * 100.0
    lopmo_err = np.vstack([
        (sdf["lopmo_bacc"] - sdf["lopmo_ci_lo"]).to_numpy() * 100.0,
        (sdf["lopmo_ci_hi"] - sdf["lopmo_bacc"]).to_numpy() * 100.0,
    ])

    bars1 = ax.bar(
        x - width / 2,
        loso_pct,
        width,
        yerr=loso_err,
        capsize=4,
        color="#2563EB",
        edgecolor="white",
        label="LOSO (Participant-Out Only)",
        error_kw={"elinewidth": 1.2, "ecolor": "#1E3A8A"},
    )
    bars2 = ax.bar(
        x + width / 2,
        lopmo_pct,
        width,
        yerr=lopmo_err,
        capsize=4,
        color="#EA580C",
        edgecolor="white",
        label="LOPMO (Participant & Movie-Out)",
        error_kw={"elinewidth": 1.2, "ecolor": "#7C2D12"},
    )

    ax.axhline(50.0, color="#475569", linestyle="--", linewidth=1.2, label="Chance Level (50.0%)")

    for idx, row in sdf.iterrows():
        y1 = row["loso_ci_hi"] * 100.0
        y2 = row["lopmo_ci_hi"] * 100.0
        ax.text(
            x[idx] - width / 2,
            y1 + 0.6,
            f"{row['loso_bacc'] * 100:.1f}%",
            ha="center",
            va="bottom",
            fontsize=8.8,
            color="#1E3A8A",
            fontweight="bold",
        )
        ax.text(
            x[idx] + width / 2,
            y2 + 0.6,
            f"{row['lopmo_bacc'] * 100:.1f}%",
            ha="center",
            va="bottom",
            fontsize=8.8,
            color="#9A3412",
            fontweight="bold",
        )
        top = max(y1, y2) + 3.2
        ax.annotate(
            f"$\\Delta = {row['gap'] * 100:+.1f}$ pp",
            xy=(x[idx], top),
            ha="center",
            va="bottom",
            fontsize=9.0,
            fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.25", facecolor="#FEF3C7", edgecolor="#F59E0B", alpha=0.9),
        )

    ax.set_xticks(x)
    ax.set_xticklabels(sdf["representation"], fontweight="bold")
    ax.set_ylabel("Balanced Accuracy (%)")
    y_max = max(loso_pct.max(), lopmo_pct.max()) + 10.5
    ax.set_ylim(42.0, max(66.0, y_max))
    ax.set_title("Experiment 2: Stimulus-Shortcut Audit (LOSO vs. LOPMO Arousal Probing)")
    ax.legend(loc="upper right", frameon=True, framealpha=0.95)
    ax.grid(axis="y", linestyle="--", alpha=0.35)

    fig.tight_layout()
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def save_fig3_concordance_audit(exp3: dict, out_path: Path) -> None:
    """Save Figure 3: Concordant vs. Discordant Balanced Accuracy under LOSO and LOPMO."""
    sdf = exp3["stratified_df"]
    n_conc = exp3["n_conc"]
    n_disc = exp3["n_disc"]

    fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.6), sharey=True)
    panels = [("LOSO", "A. LOSO Protocol"), ("LOPMO", "B. LOPMO Protocol (Strict Generalization)")]

    all_hi = max(sdf["conc_ci_hi"].max(), sdf["disc_ci_hi"].max()) * 100.0
    y_lim_top = max(66.0, all_hi + 6.5)

    for ax, (protocol, title) in zip(axes, panels):
        sub = sdf[sdf["protocol"] == protocol].reset_index(drop=True)
        x = np.arange(len(sub))
        width = 0.34

        c_pct = sub["conc_bacc"].to_numpy() * 100.0
        c_err = np.vstack([
            (sub["conc_bacc"] - sub["conc_ci_lo"]).to_numpy() * 100.0,
            (sub["conc_ci_hi"] - sub["conc_bacc"]).to_numpy() * 100.0,
        ])
        d_pct = sub["disc_bacc"].to_numpy() * 100.0
        d_err = np.vstack([
            (sub["disc_bacc"] - sub["disc_ci_lo"]).to_numpy() * 100.0,
            (sub["disc_ci_hi"] - sub["disc_bacc"]).to_numpy() * 100.0,
        ])

        ax.bar(
            x - width / 2,
            c_pct,
            width,
            yerr=c_err,
            capsize=4,
            color="#0D9488",
            edgecolor="white",
            label=f"Concordant ($n={n_conc:,}$)",
            error_kw={"elinewidth": 1.2, "ecolor": "#115E59"},
        )
        ax.bar(
            x + width / 2,
            d_pct,
            width,
            yerr=d_err,
            capsize=4,
            color="#7C3AED",
            edgecolor="white",
            label=f"Discordant ($n={n_disc:,}$)",
            error_kw={"elinewidth": 1.2, "ecolor": "#4C1D95"},
        )
        ax.axhline(50.0, color="#475569", linestyle="--", linewidth=1.2, label="Chance (50.0%)")

        for idx, row in sub.iterrows():
            ax.text(
                x[idx] - width / 2,
                row["conc_ci_hi"] * 100.0 + 0.5,
                f"{row['conc_bacc'] * 100:.1f}%",
                ha="center",
                va="bottom",
                fontsize=8.5,
                color="#115E59",
                fontweight="bold",
            )
            ax.text(
                x[idx] + width / 2,
                row["disc_ci_hi"] * 100.0 + 0.5,
                f"{row['disc_bacc'] * 100:.1f}%",
                ha="center",
                va="bottom",
                fontsize=8.5,
                color="#4C1D95",
                fontweight="bold",
            )

        ax.set_xticks(x)
        ax.set_xticklabels(sub["representation"], fontweight="bold")
        ax.set_title(title)
        ax.set_ylim(42.0, y_lim_top)
        ax.grid(axis="y", linestyle="--", alpha=0.35)

    axes[0].set_ylabel("Balanced Accuracy (%)")
    axes[1].legend(loc="upper right", frameon=True, framealpha=0.95)
    fig.suptitle(
        "Experiment 3: Subjective Concordance vs. Discordance Downstream Arousal Audit",
        y=1.01,
    )
    fig.tight_layout()
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def print_console_summary(meta: dict, exp1: dict, exp2: dict, exp3: dict, exp5: dict) -> None:
    """Print clear structured results summary for all 5 experiments."""
    print("=" * 80)
    print("TRACK 1 SCIENTIFIC EXPERIMENTS SUMMARY")
    print("=" * 80)
    print(
        f"Data: {meta['n_raw']:,} raw trials ({meta['n_raw_pids']} participants) -> "
        f"dropped {meta['n_nonfinite_dropped']} non-finite, "
        f"{meta['n_small_pid_trials']} from <2-trial participants {meta['dropped_pids']}"
    )
    print(
        f"Clean dataset: {meta['n_clean']:,} trials across {meta['n_clean_pids']} participants "
        f"and {meta['n_markers']} unique start_markers"
    )
    print(
        f"Arousal median split: {meta['n_arousal']:,} labeled trials | median={meta['median_arousal']:.3f} "
        f"(High={meta['n_high_arousal']:,}, Low={meta['n_low_arousal']:,})"
    )
    print(
        f"Concordance subset: {meta['n_emo_valid']:,} trials "
        f"(Concordant={meta['n_concordant']:,} [{100 * meta['n_concordant'] / meta['n_emo_valid']:.1f}%], "
        f"Discordant={meta['n_discordant']:,})"
    )

    print("\n--- Experiment 1: Autonomic Coupling (CCA, 2 Components) & Permutation Test ---")
    print(
        f"Observed r1 = {exp1['r1_obs']:.4f}, r2 = {exp1['r2_obs']:.4f} | "
        f"5-fold GroupKFold CV r1 = {exp1['r1_cv_mean']:.4f} +/- {exp1['r1_cv_sd']:.4f}, "
        f"r2 = {exp1['r2_cv_mean']:.4f} +/- {exp1['r2_cv_sd']:.4f}"
    )
    print(
        f"Null distribution ({len(exp1['null_r1'])} within-participant shuffles): "
        f"mean = {exp1['null_mean']:.4f}, sd = {exp1['null_sd']:.4f}, "
        f"95th = {exp1['null_p95']:.4f}, 99th = {exp1['null_p99']:.4f}"
    )
    print(
        f"Exceedances = {exp1['n_exceed']}/{len(exp1['null_r1'])} | "
        f"z-score = {exp1['z_score']:.2f} | permutation p-value = {exp1['p_val']:.6f}"
    )
    print("\nCCA Structure Loadings (Exp 4):")
    print(exp1["loadings_df"].to_string(index=False))

    print("\n--- Experiments 2 & 4: Shortcut Audit (LOSO vs. LOPMO) & Unimodal Ablation ---")
    for _, r in exp2["summary_df"].iterrows():
        print(
            f"{r['representation']:16s} | "
            f"LOSO = {r['loso_bacc']*100:5.2f}% [{r['loso_ci_lo']*100:5.2f}, {r['loso_ci_hi']*100:5.2f}] | "
            f"LOPMO = {r['lopmo_bacc']*100:5.2f}% [{r['lopmo_ci_lo']*100:5.2f}, {r['lopmo_ci_hi']*100:5.2f}] | "
            f"Gap = {r['gap']*100:+5.2f} pp (Wilcoxon p = {r['wilcoxon_p']:.3e}, n={r['n_paired_pids']})"
        )

    print("\n--- Experiment 3: Subjective Concordance vs. Discordance Audit ---")
    print("Primary (Stratified OOF):")
    for _, r in exp3["stratified_df"].iterrows():
        print(
            f"{r['protocol']:5s} | {r['representation']:16s} | "
            f"Conc = {r['conc_bacc']*100:5.2f}% [{r['conc_ci_lo']*100:5.2f}, {r['conc_ci_hi']*100:5.2f}] | "
            f"Disc = {r['disc_bacc']*100:5.2f}% [{r['disc_ci_lo']*100:5.2f}, {r['disc_ci_hi']*100:5.2f}] | "
            f"Diff = {r['diff_conc_minus_disc']*100:+5.2f} pp (p = {r['diff_p']:.4f})"
        )
    print("\nComplementary (Subset-Trained Probes):")
    for _, r in exp3["subset_trained_df"].iterrows():
        print(
            f"{r['subset']:10s} | {r['protocol']:5s} | {r['representation']:16s} | "
            f"BAcc = {r['bacc']*100:5.2f}% [{r['ci_lo']*100:5.2f}, {r['ci_hi']*100:5.2f}] "
            f"(n={r['n_trials']}, pids={r['n_pids']})"
        )

    print("\n--- Experiment 5: Stimulus-Shortcut Baseline & Cross-Cohort / Per-Emotion Audit ---")
    mb = exp5["movie_baseline"]
    print(
        f"Movie-Identity Baseline (start_marker only): "
        f"LOSO = {mb['loso_bacc']*100:5.2f}% [{mb['loso_ci_lo']*100:5.2f}, {mb['loso_ci_hi']*100:5.2f}] | "
        f"LOPMO = {mb['lopmo_bacc']*100:5.2f}% [{mb['lopmo_ci_lo']*100:5.2f}, {mb['lopmo_ci_hi']*100:5.2f}] | "
        f"Gap = {mb['gap']*100:+5.2f} pp"
    )
    print("\nPer-Cohort Balanced Accuracy:")
    print(exp5["cohort_df"].to_string(index=False))
    print("\nPer-Emotion Concordance & Probe Accuracy:")
    print(exp5["emotion_df"].to_string(index=False))


def print_latex_tables(exp1: dict, exp2: dict, exp3: dict, exp5: dict) -> None:
    """Print booktabs-formatted LaTeX tables ready for Track 1 submission paper."""
    print("\n" + "=" * 80)
    print("LATEX TABLES FOR TRACK 1 SUBMISSION PAPER (requires \\usepackage{booktabs})")
    print("=" * 80)

    # Table 1: Autonomic Coupling & Canonical Loadings
    print("\n% Table 1: Autonomic Coupling & Canonical Structure Loadings (Exp 1 & 4)")
    print(r"\begin{table}[t]")
    print(r"\centering")
    print(r"\caption{Cardiac--electrodermal CCA autonomic coupling vs.\ within-participant shuffled null ($B=1{,}000$) and Component~1 structure loadings.}")
    print(r"\label{tab:autonomic_coupling}")
    print(r"\begin{tabular}{llccc}")
    print(r"\toprule")
    print(r"Analysis / Feature & Modality & Statistic / Loading $C_1$ & Null / $C_2$ & $p$-value \\")
    print(r"\midrule")
    print(
        f"CCA $r_1$ (Full / 5-fold CV) & ECG--GSR & "
        f"${exp1['r1_obs']:.4f}$ (${exp1['r1_cv_mean']:.4f} \\pm {exp1['r1_cv_sd']:.4f}$) & "
        f"${exp1['null_mean']:.4f} \\pm {exp1['null_sd']:.4f}$ & ${exp1['p_val']:.4f}$ \\\\"
    )
    print(
        f"CCA $r_2$ (Full / 5-fold CV) & ECG--GSR & "
        f"${exp1['r2_obs']:.4f}$ (${exp1['r2_cv_mean']:.4f} \\pm {exp1['r2_cv_sd']:.4f}$) & "
        f"--- & --- \\\\"
    )
    print(r"\midrule")
    for _, r in exp1["loadings_df"].iterrows():
        p_str = "< 0.0001" if r["p_c1"] < 1e-4 else f"{r['p_c1']:.4f}"
        print(
            f"{r['display_name']} & {r['modality']} & "
            f"${r['load_c1']:+.3f}$ & ${r['load_c2']:+.3f}$ & ${p_str}$ \\\\"
        )
    print(r"\bottomrule")
    print(r"\end{tabular}")
    print(r"\end{table}")

    # Table 2: Shortcut Audit (LOSO vs LOPMO) & Unimodal Ablation
    print("\n% Table 2: Shortcut Audit (LOSO vs. LOPMO) & Unimodal/Multimodal Ablation (Exp 2 & 4)")
    print(r"\begin{table}[t]")
    print(r"\centering")
    print(r"\caption{Arousal median-split balanced accuracy (\%; 95\% participant-cluster bootstrap CI) under LOSO vs.\ LOPMO evaluation.}")
    print(r"\label{tab:shortcut_audit}")
    print(r"\begin{tabular}{lcccc}")
    print(r"\toprule")
    print(r"Representation & LOSO BAcc (\%) & LOPMO BAcc (\%) & Shortcut Gap $\Delta$ (pp) & Wilcoxon $p$ \\")
    print(r"\midrule")
    for _, r in exp2["summary_df"].iterrows():
        p_str = f"{r['wilcoxon_p']:.2e}" if r["wilcoxon_p"] < 1e-3 else f"{r['wilcoxon_p']:.4f}"
        print(
            f"{r['representation']} & "
            f"${r['loso_bacc']*100:.2f}$ [{r['loso_ci_lo']*100:.2f}, {r['loso_ci_hi']*100:.2f}] & "
            f"${r['lopmo_bacc']*100:.2f}$ [{r['lopmo_ci_lo']*100:.2f}, {r['lopmo_ci_hi']*100:.2f}] & "
            f"${r['gap']*100:+.2f}$ [{r['gap_ci_lo']*100:+.2f}, {r['gap_ci_hi']*100:+.2f}] & "
            f"${p_str}$ \\\\"
        )
    mb = exp5["movie_baseline"]
    print(r"\midrule")
    print(
        f"Movie-ID Baseline (\\texttt{{start\\_marker}}) & "
        f"${mb['loso_bacc']*100:.2f}$ [{mb['loso_ci_lo']*100:.2f}, {mb['loso_ci_hi']*100:.2f}] & "
        f"${mb['lopmo_bacc']*100:.2f}$ [{mb['lopmo_ci_lo']*100:.2f}, {mb['lopmo_ci_hi']*100:.2f}] & "
        f"${mb['gap']*100:+.2f}$ & --- \\\\"
    )
    print(r"\bottomrule")
    print(r"\end{tabular}")
    print(r"\end{table}")

    # Table 3: Subjective Concordance vs Discordance Audit
    print("\n% Table 3: Subjective Concordance vs. Discordance Audit (Exp 3)")
    print(r"\begin{table}[t]")
    print(r"\centering")
    print(
        f"\\caption{{Downstream arousal balanced accuracy (\\%) partitioned into Concordant ($n={exp3['n_conc']:,}$) "
        f"vs.\\ Discordant ($n={exp3['n_disc']:,}$) emotion trials.}}"
    )
    print(r"\label{tab:concordance_audit}")
    print(r"\begin{tabular}{llcccc}")
    print(r"\toprule")
    print(r"Protocol & Representation & Concordant (\%) & Discordant (\%) & $\Delta$ (Conc $-$ Disc, pp) & $p_{\text{boot}}$ \\")
    print(r"\midrule")
    for _, r in exp3["stratified_df"].iterrows():
        print(
            f"{r['protocol']} & {r['representation']} & "
            f"${r['conc_bacc']*100:.2f}$ [{r['conc_ci_lo']*100:.2f}, {r['conc_ci_hi']*100:.2f}] & "
            f"${r['disc_bacc']*100:.2f}$ [{r['disc_ci_lo']*100:.2f}, {r['disc_ci_hi']*100:.2f}] & "
            f"${r['diff_conc_minus_disc']*100:+.2f}$ & ${r['diff_p']:.4f}$ \\\\"
        )
    print(r"\bottomrule")
    print(r"\end{tabular}")
    print(r"\end{table}")

    # Table 4: Cross-Cohort Robustness Summary
    print("\n% Table 4: Cross-Cohort Generalization Summary (Exp 5)")
    print(r"\begin{table}[t]")
    print(r"\centering")
    print(r"\caption{Cross-cohort arousal balanced accuracy (\%) across Cohorts 1--5 under LOSO and LOPMO.}")
    print(r"\label{tab:cohort_audit}")
    print(r"\begin{tabular}{cccccc} ")
    print(r"\toprule")
    print(r"Cohort & $n_{\text{trials}}$ ($n_{\text{pids}}$) & Concat LOSO (\%) & Concat LOPMO (\%) & CCA LOSO (\%) & CCA LOPMO (\%) \\")
    print(r"\midrule")
    for _, r in exp5["cohort_df"].iterrows():
        print(
            f"{int(r['cohort'])} & {int(r['n_trials']):,} ({int(r['n_pids'])}) & "
            f"${r['concat_loso']*100:.2f}$ & ${r['concat_lopmo']*100:.2f}$ & "
            f"${r['cca_loso']*100:.2f}$ & ${r['cca_lopmo']*100:.2f}$ \\\\"
        )
    print(r"\bottomrule")
    print(r"\end{tabular}")
    print(r"\end{table}")


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    df, meta = load_and_preprocess(args.input)
    exp1 = run_experiment_1(df, n_permutations=args.n_permutations, seed=args.seed)
    exp2 = run_experiments_2_and_4(df, seed=args.seed)
    exp3 = run_experiment_3(exp2, seed=args.seed)
    exp5 = run_experiment_5(exp2, seed=args.seed)

    fig1_path = args.output_dir / "fig1_autonomic_coupling_null.png"
    fig2_path = args.output_dir / "fig2_loso_vs_lopmo_shortcut.png"
    fig3_path = args.output_dir / "fig3_concordance_audit.png"

    save_fig1_autonomic_coupling(exp1, fig1_path)
    save_fig2_loso_vs_lopmo(exp2, fig2_path)
    save_fig3_concordance_audit(exp3, fig3_path)

    print_console_summary(meta, exp1, exp2, exp3, exp5)
    print_latex_tables(exp1, exp2, exp3, exp5)

    print("\nSaved figures:")
    for p in (fig1_path, fig2_path, fig3_path):
        print(f"  - {p} ({p.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()
