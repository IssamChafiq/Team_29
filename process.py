"""Reproduction de l'expérience HABS (Stimulus Confound vs Emotion Decoding)
dans un fichier unique process.py.
"""

import json
import sys
from pathlib import Path
import time

import numpy as np
import pandas as pd
from scipy.signal import butter, find_peaks, sosfiltfilt
from sklearn.metrics import accuracy_score, balanced_accuracy_score
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.feature_selection import SelectKBest, f_classif

try:
    import lightgbm as lgb
    HAS_LGBM = True
except ImportError:
    HAS_LGBM = False

sys.path.insert(0, str(Path(__file__).resolve().parent / "starting_notebooks"))
from bdf_loader import load_bdf  # noqa: E402

# Paramètres de contrôle (augmenter MAX_PARTICIPANTS sur GPU, ex: 100 ou None pour tout)
MAX_PARTICIPANTS = None
USE_PREPROCESSED = True  # Utilise PREPROCESSED pour éviter de refaire l'ICA
TRIAL_DURATION_S = 10.0  # Durée standard d'une vidéo dans HABS
WINDOW_S = 2.0           # Fenêtres de 2s (5 fenêtres par vidéo de 10s)

FREQ_BANDS = {
    "delta": (1.0, 4.0),
    "theta": (4.0, 8.0),
    "alpha": (8.0, 13.0),
    "beta": (13.0, 30.0),
    "gamma": (30.0, 45.0),
}

TO_VOLTS = {"V": 1.0, "mV": 1e-3, "uV": 1e-6, "µV": 1e-6, "μV": 1e-6, "nV": 1e-9}

# Paires d'électrodes homologues gauche/droite (système 10-20 / 64 canaux) pour l'asymétrie hémisphérique
HEMISPHERIC_PAIRS = [
    ("Fp1", "Fp2"), ("AF3", "AF4"), ("AF7", "AF8"),
    ("F1", "F2"), ("F3", "F4"), ("F5", "F6"), ("F7", "F8"),
    ("FC1", "FC2"), ("FC3", "FC4"), ("FC5", "FC6"), ("FT7", "FT8"),
    ("C1", "C2"), ("C3", "C4"), ("C5", "C6"), ("T7", "T8"),
    ("CP1", "CP2"), ("CP3", "CP4"), ("CP5", "CP6"), ("TP7", "TP8"),
    ("P1", "P2"), ("P3", "P4"), ("P5", "P6"), ("P7", "P8"),
    ("PO3", "PO4"), ("PO7", "PO8"), ("O1", "O2"),
]


def compute_eeg_affective_features(
    eeg_trial: np.ndarray, sfreq: float, eeg_chans: list[str]
) -> np.ndarray:
    """Extrait la DE moyenne, la pente temporelle de DE et l'asymétrie inter-hémisphérique."""
    n_chans, n_samples = eeg_trial.shape
    half = n_samples // 2
    if half < int(sfreq):
        return np.array([])

    ch_to_idx = {ch: idx for idx, ch in enumerate(eeg_chans)}
    valid_pairs = [
        (ch_to_idx[l], ch_to_idx[r])
        for l, r in HEMISPHERIC_PAIRS
        if l in ch_to_idx and r in ch_to_idx
    ]

    de_first_list, de_second_list, asym_list, corr_list, var_list = [], [], [], [], []

    for band_name, (low, high) in FREQ_BANDS.items():
        sos = butter(4, [low, high], btype="bandpass", fs=sfreq, output="sos")
        filtered = sosfiltfilt(sos, eeg_trial, axis=1)

        # Puissance et Differential Entropy sur la 1re et la 2e moitié de la fenêtre (5s + 5s)
        var_1 = np.var(filtered[:, :half], axis=1) + 1e-12
        var_2 = np.var(filtered[:, half:], axis=1) + 1e-12
        var_total = 0.5 * (var_1 + var_2)
        var_list.append(var_total)

        de_1 = 0.5 * np.log(2.0 * np.pi * np.e * var_1)
        de_2 = 0.5 * np.log(2.0 * np.pi * np.e * var_2)

        de_mean = 0.5 * (de_1 + de_2)
        de_slope = de_2 - de_1  # Évolution dynamique de l'activation corticale

        de_first_list.append(de_mean)
        de_second_list.append(de_slope)

        # Asymétrie frontale/pariétale (Gauche - Droite) sur la fenêtre complète
        if valid_pairs:
            asym = np.array([de_mean[l] - de_mean[r] for l, r in valid_pairs])
            asym_list.append(asym)

            if band_name in ("alpha", "beta"):
                pair_corrs = []
                for l, r in valid_pairs:
                    sl, sr = filtered[l], filtered[r]
                    denom = (np.linalg.norm(sl) * np.linalg.norm(sr)) + 1e-12
                    pair_corrs.append(float(np.dot(sl, sr) / denom))
                corr_list.append(np.array(pair_corrs))

    feats = [np.concatenate(de_first_list), np.concatenate(de_second_list)]
    if asym_list:
        feats.append(np.concatenate(asym_list))
    if corr_list:
        feats.append(np.concatenate(corr_list))

    # Indexation dans FREQ_BANDS : 0=delta, 1=theta, 2=alpha, 3=beta, 4=gamma
    theta_de, alpha_de, beta_de = de_first_list[1], de_first_list[2], de_first_list[3]
    feats.append(beta_de - alpha_de)   # Ratio log-puissance Beta / Alpha (arousal)
    feats.append(theta_de - beta_de)   # Ratio log-puissance Theta / Beta (contrôle exécutif)

    # Log-puissance relative par bande (normalisée par l'énergie totale 1-45 Hz)
    total_power = np.sum(var_list, axis=0) + 1e-12
    rel_power_list = [np.log(v / total_power + 1e-12) for v in var_list]
    feats.append(np.concatenate(rel_power_list))

    # --- NOUVEAU : Paramètres de Hjorth (Mobilité et Complexité) par électrode ---
    dx1 = np.diff(eeg_trial, axis=1)
    dx2 = np.diff(dx1, axis=1)
    var_x0 = np.var(eeg_trial, axis=1) + 1e-12
    var_x1 = np.var(dx1, axis=1) + 1e-12
    var_x2 = np.var(dx2, axis=1) + 1e-12
    
    hjorth_mobility = np.sqrt(var_x1 / var_x0)
    hjorth_complexity = np.sqrt(var_x2 / var_x1) / (hjorth_mobility + 1e-12)
    feats.append(np.log(hjorth_mobility + 1e-12))
    feats.append(np.log(hjorth_complexity + 1e-12))

    # Agrégats régionaux macroscopiques (Frontal G/D & Gradient Antéro-Postérieur)
    ch_upper = [c.upper() for c in eeg_chans]
    f_left_idx = [i for i, c in enumerate(ch_upper) if c in ("FP1", "AF3", "F3", "F5", "F7", "FC3", "FC5")]
    f_right_idx = [i for i, c in enumerate(ch_upper) if c in ("FP2", "AF4", "F4", "F6", "F8", "FC4", "FC6")]
    post_idx = [i for i, c in enumerate(ch_upper) if c in ("P3", "P4", "PZ", "PO3", "PO4", "O1", "O2", "OZ")]

    regional_feats = []
    if f_left_idx and f_right_idx and post_idx:
        for b_idx in range(5):  # delta, theta, alpha, beta, gamma
            band_de = de_first_list[b_idx]
            fl = float(np.mean(band_de[f_left_idx]))
            fr = float(np.mean(band_de[f_right_idx]))
            post = float(np.mean(band_de[post_idx]))
            f_asym = fl - fr                     # Asymétrie préfrontale robuste
            ap_grad = 0.5 * (fl + fr) - post     # Gradient antéro-postérieur
            regional_feats.extend([f_asym, ap_grad])
        feats.append(np.array(regional_feats))   # +10 features très propres

    return np.nan_to_num(np.concatenate(feats), nan=0.0, posinf=0.0, neginf=0.0)


def _extract_ecg_features(sig: np.ndarray, sfreq: float) -> np.ndarray:
    """Extrait BPM moyen, variabilité SDNN et tonus vagal RMSSD à partir des pics R."""
    valid = sig[~np.isnan(sig)]
    if valid.size < int(3 * sfreq):
        return np.zeros(4)

    # Filtrage passe-bande QRS (5-20 Hz) pour isoler les pics R
    sos = butter(3, [5.0, 20.0], btype="bandpass", fs=sfreq, output="sos")
    qrs = sosfiltfilt(sos, valid)
    qrs_norm = (qrs - np.mean(qrs)) / (np.std(qrs) + 1e-8)

    # Distance minimale de 0.35s entre deux battements (max ~170 BPM)
    peaks, _ = find_peaks(qrs_norm, height=1.2, distance=int(0.35 * sfreq))
    if peaks.size < 3:
        return np.zeros(4)

    rr_s = np.diff(peaks) / sfreq
    rr_s = rr_s[(rr_s > 0.35) & (rr_s < 1.6)]  # Filtrage des faux pics physiologiquement impossibles
    if rr_s.size < 2:
        return np.zeros(4)

    bpm_mean = 60.0 / np.mean(rr_s)
    sdnn = np.std(rr_s) * 1000.0  # en ms
    rmssd = np.sqrt(np.mean(np.diff(rr_s) ** 2)) * 1000.0  # en ms (marqueur parasympathique)
    bpm_delta = (60.0 / np.mean(rr_s[len(rr_s) // 2 :])) - (60.0 / np.mean(rr_s[: len(rr_s) // 2]))
    pnn50 = float(np.mean(np.abs(np.diff(rr_s)) > 0.05)) * 100.0
    return np.array([bpm_mean, sdnn, rmssd, bpm_delta, pnn50])


def _extract_gsr_features(sig: np.ndarray, sfreq: float) -> np.ndarray:
    """Sépare composante tonique lente et réponse phasique rapide (SCR) de conductance cutanée."""
    valid = sig[~np.isnan(sig)]
    if valid.size < int(3 * sfreq):
        return np.zeros(7)

    tonic_med = np.median(valid)
    half = valid.size // 2
    tonic_delta = np.median(valid[half:]) - np.median(valid[:half])

    sos_hp = butter(2, 0.05, btype="highpass", fs=sfreq, output="sos")
    phasic = sosfiltfilt(sos_hp, valid)
    phasic_std = np.std(phasic)
    phasic_max = np.max(phasic)
    peaks, _ = find_peaks(phasic, prominence=0.15, distance=int(1.0 * sfreq))

    diff_gsr = np.diff(phasic) * sfreq
    gsr_rise_rate = float(np.mean(np.maximum(0.0, diff_gsr)))  # Vitesse moyenne de montée SCR
    gsr_peak_rise = float(np.percentile(np.maximum(0.0, diff_gsr), 95))  # Intensité des pics soudains

    return np.array([
        tonic_med,
        tonic_delta,
        phasic_std,
        phasic_max,
        float(peaks.size),
        gsr_rise_rate,
        gsr_peak_rise,
    ])

def _extract_resp_features(sig: np.ndarray, sfreq: float) -> np.ndarray:
    """Extrait rythme respiratoire, variabilité et ratio Inspiration/Expiration."""
    valid = sig[~np.isnan(sig)]
    if valid.size < int(4 * sfreq):
        return np.zeros(6)

    sos_resp = butter(2, [0.08, 0.7], btype="bandpass", fs=sfreq, output="sos")
    resp_filt = sosfiltfilt(sos_resp, valid)

    peaks, _ = find_peaks(resp_filt, distance=int(1.2 * sfreq), prominence=0.2)

    if peaks.size >= 2:
        rr_intervals = np.diff(peaks) / sfreq
        resp_bpm = 60.0 / (np.mean(rr_intervals) + 1e-8)
        resp_rr_std = float(np.std(rr_intervals))
    else:
        resp_bpm = 0.0
        resp_rr_std = 0.0

    resp_amp = float(np.percentile(resp_filt, 90) - np.percentile(resp_filt, 10))
    # Ratio d'asymétrie entre phase ascendante (inspiration) et descendante (expiration)
    d_resp = np.diff(resp_filt)
    insp_vel = float(np.mean(np.maximum(0.0, d_resp)))
    exp_vel = float(np.mean(np.maximum(0.0, -d_resp)))
    ie_vel_ratio = float(np.log((insp_vel + 1e-8) / (exp_vel + 1e-8)))

    return np.array([resp_bpm, resp_rr_std, resp_amp, insp_vel, exp_vel, ie_vel_ratio])


def _extract_generic_autonomic(sig: np.ndarray) -> np.ndarray:
    """Statistiques robustes aux légers décalages temporels (Pupille, Respiration)."""
    valid = sig[~np.isnan(sig)]
    if valid.size == 0:
        return np.zeros(5)

    med = np.median(valid)
    q75, q25 = np.percentile(valid, [75, 25])
    iqr = q75 - q25
    std = np.std(valid)

    half = sig.size // 2
    v1 = sig[:half][~np.isnan(sig[:half])]
    v2 = sig[half:][~np.isnan(sig[half:])]
    delta = (np.median(v2) - np.median(v1)) if (v1.size > 0 and v2.size > 0) else 0.0

    # Vitesse moyenne de montée (dilatation pupillaire)
    rise_vel = float(np.mean(np.maximum(0.0, np.diff(valid)))) if valid.size > 1 else 0.0

    return np.array([med, iqr, std, delta, rise_vel])

def _extract_pupil_features(sig: np.ndarray, sfreq: float) -> np.ndarray:
    """Extrait dynamique pupillaire filtrée (dilatation/constriction) et taux de clignements."""
    valid = sig[~np.isnan(sig)]
    if valid.size < int(3 * sfreq):
        return np.zeros(7)

    # 1. Estimation des clignements sur le signal normalisé (chutes brusques < -2.5 std)
    z_sig = (valid - np.median(valid)) / (np.std(valid) + 1e-8)
    is_blink = (z_sig < -2.5).astype(int)
    blink_onsets = np.sum(np.diff(is_blink) == 1)
    blink_rate = float(blink_onsets) / (valid.size / sfreq)

    # 2. Remplacement des artefacts de clignement par la médiane + passe-bas 4 Hz
    clean = np.where(z_sig < -2.5, np.median(valid), valid)
    nyq = 0.5 * sfreq
    if nyq > 4.5:
        sos_lp = butter(2, 4.0, btype="lowpass", fs=sfreq, output="sos")
        pupil_filt = sosfiltfilt(sos_lp, clean)
    else:
        pupil_filt = clean

    med = float(np.median(pupil_filt))
    iqr = float(np.percentile(pupil_filt, 75) - np.percentile(pupil_filt, 25))

    half = pupil_filt.size // 2
    delta = float(np.median(pupil_filt[half:]) - np.median(pupil_filt[:half]))
    peak_gain = float(np.percentile(pupil_filt, 95) - np.percentile(pupil_filt, 10))

    d_pupil = np.diff(pupil_filt) * sfreq
    dilation_vel = float(np.mean(np.maximum(0.0, d_pupil)))
    constriction_vel = float(np.mean(np.maximum(0.0, -d_pupil)))

    return np.array([med, iqr, delta, peak_gain, dilation_vel, constriction_vel, blink_rate])

def _extract_gaze_entropy(gx: np.ndarray, gy: np.ndarray, sfreq: float, grid_size: int = 5) -> np.ndarray:
    """
    Calcule la Stationary Gaze Entropy (SGE) et la Gaze Transition Entropy (GTE)
    sur une grille normalisée par essai (invariante à la position absolue à l'écran).
    """
    valid = (~np.isnan(gx)) & (~np.isnan(gy))
    if np.sum(valid) < int(3 * sfreq):
        return np.zeros(4)

    gx_v = gx[valid]
    gy_v = gy[valid]

    # Normalisation robuste par rapport au centre du regard de l'essai (centrage sur la médiane)
    # pour mesurer la dispersion relative plutôt que les coordonnées absolues de la vidéo
    gx_rel = gx_v - np.median(gx_v)
    gy_rel = gy_v - np.median(gy_v)
    scale = max(np.percentile(np.hypot(gx_rel, gy_rel), 95), 1e-6)
    gx_norm = np.clip(gx_rel / scale, -1.0, 1.0)
    gy_norm = np.clip(gy_rel / scale, -1.0, 1.0)

    # 1. Stationary Gaze Entropy (SGE) sur grille grid_size x grid_size
    hist, _, _ = np.histogram2d(gx_norm, gy_norm, bins=grid_size, range=[[-1.0, 1.0], [-1.0, 1.0]])
    probs = hist.ravel() / (np.sum(hist) + 1e-12)
    probs_nz = probs[probs > 0]
    sge = -np.sum(probs_nz * np.log2(probs_nz)) / np.log2(grid_size * grid_size)  # Normalisé entre 0 et 1

    # 2. Gaze Transition Entropy (GTE) : entropie des transitions entre cases successives
    bx = np.clip(((gx_norm + 1.0) * 0.5 * grid_size).astype(int), 0, grid_size - 1)
    by = np.clip(((gy_norm + 1.0) * 0.5 * grid_size).astype(int), 0, grid_size - 1)
    cell_ids = bx * grid_size + by

    n_cells = grid_size * grid_size
    trans_counts = np.zeros((n_cells, n_cells), dtype=np.float64)
    np.add.at(trans_counts, (cell_ids[:-1], cell_ids[1:]), 1.0)
    row_sums = trans_counts.sum(axis=1, keepdims=True)
    valid_rows = row_sums.ravel() > 0
    if np.any(valid_rows):
        trans_probs = np.divide(trans_counts, row_sums, out=np.zeros_like(trans_counts), where=row_sums > 0)
        p_i = probs.reshape(-1, 1)
        mask = trans_probs > 0
        gte = -np.sum(p_i * np.where(mask, trans_probs * np.log2(np.where(mask, trans_probs, 1.0)), 0.0))
        gte /= np.log2(n_cells)
    else:
        gte = 0.0

    # 3. Évolution temporelle de la SGE (2e moitié - 1re moitié de la fenêtre)
    half = gx_norm.size // 2
    if half > 10:
        h1, _, _ = np.histogram2d(gx_norm[:half], gy_norm[:half], bins=grid_size, range=[[-1.0, 1.0], [-1.0, 1.0]])
        h2, _, _ = np.histogram2d(gx_norm[half:], gy_norm[half:], bins=grid_size, range=[[-1.0, 1.0], [-1.0, 1.0]])
        p1 = h1.ravel() / (np.sum(h1) + 1e-12)
        p2 = h2.ravel() / (np.sum(h2) + 1e-12)
        sge_1 = -np.sum(p1[p1 > 0] * np.log2(p1[p1 > 0])) / np.log2(n_cells)
        sge_2 = -np.sum(p2[p2 > 0] * np.log2(p2[p2 > 0])) / np.log2(n_cells)
        sge_delta = sge_2 - sge_1
    else:
        sge_delta = 0.0

    # Indicateur de présence valide de l'eye-tracker (1.0 = signal valide, 0.0 = capteur absent)
    return np.array([sge, gte, sge_delta, 1.0])

def compute_domain_peripheral_features(
    periph_trial: np.ndarray, periph_chans: list[str], sfreq: float
) -> np.ndarray:
    """Applique l'extraction physiologique adaptée à chaque modalité autonome."""
    if periph_trial.size == 0:
        return np.array([])

    feats = []
    for i, ch_name in enumerate(periph_chans):
        sig = periph_trial[i]
        name = ch_name.lower()
        if "ecg" in name:
            feats.append(_extract_ecg_features(sig, sfreq))
        elif "gsr" in name or "eda" in name:
            feats.append(_extract_gsr_features(sig, sfreq))
        elif "resp" in name:
            feats.append(_extract_resp_features(sig, sfreq))
        elif "pupil" in name:
            feats.append(_extract_pupil_features(sig, sfreq))
        else:
            # Pupille
            feats.append(_extract_generic_autonomic(sig))

    return np.nan_to_num(np.concatenate(feats), nan=0.0, posinf=0.0, neginf=0.0)

def _compute_multimodal_coupling(
    eeg_feat: np.ndarray, periph_feat: np.ndarray, periph_chans: list[str]
) -> np.ndarray:
    """5 interactions explicites entre activation corticale (EEG) et réponse autonome."""
    if eeg_feat.size < 310 or periph_feat.size == 0:
        return np.zeros(5)

    # Sur 62 canaux : delta=[0:62], theta=[62:124], alpha=[124:186], beta=[186:248]
    n_c = 62 if eeg_feat.size >= 310 else eeg_feat.size // 5
    alpha_mean = float(np.mean(eeg_feat[2 * n_c : 3 * n_c]))
    beta_mean = float(np.mean(eeg_feat[3 * n_c : 4 * n_c]))
    cortical_arousal = beta_mean - alpha_mean  # Ratio global Beta/Alpha

    # Asymétrie globale (si présente après de_mean et de_slope = 10 * n_c)
    asym_alpha = float(np.mean(eeg_feat[10 * n_c : 10 * n_c + 26])) if eeg_feat.size > 10 * n_c + 26 else 0.0

    # 2. Repérage dynamique des marqueurs autonomes dans periph_feat
    ecg_bpm, ecg_rmssd = 0.0, 0.0
    gsr_rise, gsr_tonic_delta = 0.0, 0.0
    pupil_vel, pupil_delta = 0.0, 0.0
    offset = 0
    for ch in periph_chans:
        name = ch.lower()
        if "ecg" in name:
            # [bpm, sdnn, rmssd, bpm_delta, pnn50] -> taille 5
            if offset + 5 <= periph_feat.size:
                ecg_bpm = float(periph_feat[offset])
                ecg_rmssd = float(periph_feat[offset + 2])
            offset += 5
        elif "gsr" in name or "eda" in name:
            # [tonic_med, tonic_delta, phasic_std, phasic_max, peaks, gsr_rise_rate, gsr_peak_rise] -> taille 7
            if offset + 7 <= periph_feat.size:
                gsr_tonic_delta = float(periph_feat[offset + 1])
                gsr_rise = float(periph_feat[offset + 5])
            offset += 7
        elif "resp" in name:
            # [resp_bpm, resp_rr_std, resp_amp, insp_vel, exp_vel, ie_vel_ratio] -> taille 6
            offset += 6
        else:
            # [med, iqr, delta, peak_gain, dilation_vel, constriction_vel, blink_rate] -> taille 7
            if "pupil" in name and offset + 7 <= periph_feat.size:
                pupil_delta = float(periph_feat[offset + 2])
                pupil_vel = float(periph_feat[offset + 4])
            offset += 7

    # 3. Les 4 couplages Cerveau <-> Autonome
    c1_arousal_gsr = cortical_arousal * gsr_rise          # Éveil cortical chaud (sympathique)
    c2_arousal_bpm = cortical_arousal * (ecg_bpm / 100.0) # Co-activation cortex-cœur
    c3_approach_vagal = asym_alpha * ecg_rmssd            # Valence approche (asymétrie) x frein vagal
    c4_orienting_pupil = (beta_mean - alpha_mean) * pupil_vel  # Réponse d'orientation noradrénergique
    c5_delayed_autonomic = cortical_arousal * (gsr_tonic_delta + pupil_delta) # Activation corticale retardée par la réponse autonome lente

    return np.nan_to_num(
        np.array([c1_arousal_gsr, c2_arousal_bpm, c3_approach_vagal, c4_orienting_pupil, c5_delayed_autonomic]),
        nan=0.0, posinf=0.0, neginf=0.0
    )

def extract_session_features(
    data_dir: Path, participant_id: str, day: int, session_labels: pd.DataFrame
) -> list[dict]:
    """Charge un BDF emotion-video et extrait EEG (DE + asymétrie) + signaux autonomes (sans gaze)."""
    base_folder = "PREPROCESSED" if USE_PREPROCESSED else "CURATED"
    p_dir = data_dir / base_folder / participant_id
    if not p_dir.exists():
        p_dir = data_dir / "CURATED" / participant_id

    bdf_candidates = list(p_dir.glob(f"{participant_id}_day-{day}_task-emotion-video*.bdf"))
    meta_path = p_dir / f"{participant_id}_day-{day}_metadata.json"
    if not meta_path.exists():
        meta_path = data_dir / "CURATED" / participant_id / f"{participant_id}_day-{day}_metadata.json"

    if not bdf_candidates or not meta_path.exists():
        return []

    with open(meta_path, "r", encoding="utf-8") as f:
        metadata = json.load(f)

    ev_seg = metadata.get("dataset_export", {}).get("segments", {}).get("emotion-video", {})
    if "metadata_time_origin_s" not in ev_seg:
        return []
    time_origin = float(ev_seg["metadata_time_origin_s"])

    events = metadata.get("events", [])
    raw, signals, channels = load_bdf(bdf_candidates[0])
    sfreq = float(raw.info["sfreq"])

    # --- 1. EEG : Normalisation intra-session ---
    eeg_chans = [
        ch for ch in channels.loc[channels.mne_type == "eeg", "bdf_label"].tolist()
        if ch not in ("T9", "T10")
    ]
    units = channels.set_index("bdf_label")["header_unit"].to_dict()
    eeg_matrix = np.vstack(
        [signals[ch].to_numpy(dtype=np.float64) * TO_VOLTS.get(units[ch], 1e-6) for ch in eeg_chans]
    )
    eeg_matrix = (eeg_matrix - np.mean(eeg_matrix, axis=1, keepdims=True)) / (
        np.std(eeg_matrix, axis=1, keepdims=True) + 1e-12
    )

    lbl_lower = channels.bdf_label.str.lower()
    is_periph_type = ~channels.mne_type.isin(["eeg", "stim"])
    is_not_status = ~lbl_lower.str.contains("status|marker|trig", na=False)

    # 1. Canaux autonomes sans coordonnées de regard (ECG, GSR, Resp, Pupille)
    is_autonomic = (~lbl_lower.str.contains("eye|gaze|screen|pos", na=False)) | (
        lbl_lower.str.contains("pupil", na=False)
    )
    periph_chans = sorted(channels.loc[is_periph_type & is_not_status & is_autonomic, "bdf_label"].tolist())

    # 2. Canaux de coordonnées du regard (Gaze X et Gaze Y) pour l'étude d'ablation (removed for now)
    #is_gaze_xy = (
    #    is_periph_type
    #    & is_not_status
    #    & lbl_lower.str.contains("gaze|eye_x|eye_y|pos_x|pos_y", na=False)
    #    & (~lbl_lower.str.contains("pupil", na=False))
    #)
    #gaze_chans = sorted(channels.loc[is_gaze_xy, "bdf_label"].tolist())

    # Chargement et normalisation des matrices
    if periph_chans:
        periph_matrix = np.vstack([signals[ch].to_numpy(dtype=np.float64) for ch in periph_chans])
        periph_matrix = (periph_matrix - np.nanmean(periph_matrix, axis=1, keepdims=True)) / (
            np.nanstd(periph_matrix, axis=1, keepdims=True) + 1e-8
        )
    else:
        periph_matrix = np.empty((0, eeg_matrix.shape[1]))

    #if len(gaze_chans) >= 2:
    #    # On prend la première paire (X, Y) disponible (ou moyenne binoculaire si 4 canaux)
    #    x_chans = [c for c in gaze_chans if "x" in c.lower()]
    #    y_chans = [c for c in gaze_chans if "y" in c.lower()]
    #    if x_chans and y_chans:
    #        gx_sig = np.nanmean(np.vstack([signals[c].to_numpy(dtype=np.float64) for c in x_chans]), axis=0)
    #        gy_sig = np.nanmean(np.vstack([signals[c].to_numpy(dtype=np.float64) for c in y_chans]), axis=0)
    #        # Normalisation par session pour ramener à la résolution d'écran
    #        gx_sig = (gx_sig - np.nanmean(gx_sig)) / (np.nanstd(gx_sig) + 1e-8)
    #        gy_sig = (gy_sig - np.nanmean(gy_sig)) / (np.nanstd(gy_sig) + 1e-8)
    #    else:
    #        gx_sig, gy_sig = None, None
    #else:
    #    gx_sig, gy_sig = None, None

    n_total_samples = eeg_matrix.shape[1]
    extracted_trials = []

    for _, row in session_labels.iterrows():
        marker = int(float(row["start_marker"]))
        video_stem = Path(str(row["video"])).stem

        matched_events = [
            ev for ev in events
            if ev.get("media_file") and video_stem in str(ev.get("media_file"))
        ]
        if not matched_events:
            matched_events = [
                ev for ev in events
                if ev.get("marker_id") is not None and int(float(ev["marker_id"])) == marker
            ]
        if not matched_events:
            continue

        ev = matched_events[0]
        onset_rel_s = float(ev["onset_s"]) - time_origin
        dur_s = float(ev.get("duration_s", TRIAL_DURATION_S))
        start_s = onset_rel_s + max(0.0, dur_s - TRIAL_DURATION_S)

        start_idx = int(round(start_s * sfreq))
        end_idx = start_idx + int(round(TRIAL_DURATION_S * sfreq))

        if start_idx < 0 or end_idx > n_total_samples:
            continue

        eeg_feat = compute_eeg_affective_features(eeg_matrix[:, start_idx:end_idx], sfreq, eeg_chans)
        if eeg_feat.size == 0:
            continue

        periph_feat = compute_domain_peripheral_features(
            periph_matrix[:, start_idx:end_idx], periph_chans, sfreq
        )
        coupling_feat = _compute_multimodal_coupling(eeg_feat, periph_feat, periph_chans)
        periph_feat = np.concatenate([periph_feat, coupling_feat])

        #gaze_feat = (
        #    _extract_gaze_entropy(gx_sig[start_idx:end_idx], gy_sig[start_idx:end_idx], sfreq)
        #    if gx_sig is not None
        #    else np.zeros(4)
        #)

        extracted_trials.append({
            "participant_id": participant_id,
            "day": day,
            "video": str(row["video"]),
            "video_theme": row["video_theme"],
            "default_emotion": row["default_emotion_label"],
            "final_emotion": row["final_emotion_label"],
            "rating_valence": pd.to_numeric(row.get("rating_valence", np.nan), errors="coerce"),
            "rating_arousal": pd.to_numeric(row.get("rating_arousal", np.nan), errors="coerce"),
            "is_concordant": row["final_emotion_label"] == row["default_emotion_label"],
            "eeg_features": eeg_feat,
            "periph_features": periph_feat,
        })

    return extracted_trials

class GradientReversalFunction(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, alpha: float) -> torch.Tensor:
        ctx.alpha = alpha
        return x.view_as(x)

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        return -ctx.alpha * grad_output, None


class GradientReversalLayer(nn.Module):
    def __init__(self):
        super().__init__()
        self.alpha = 0.0

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return GradientReversalFunction.apply(x, self.alpha)

# DANN code (not used anymore but kept here in case i want to use it again)
class DomainAdversarialEmotionMLP(nn.Module):
    """
    Encodeur partagé + tête d'émotion + discriminateur adversarial de vidéo (DANN).
    Punit l'encodeur s'il encode l'identité de la vidéo plutôt que l'état physiologique.
    """

    def __init__(self, in_dim: int, n_classes: int, n_videos: int, drop1: float = 0.45, drop2: float = 0.35):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(in_dim, 256),
            nn.BatchNorm1d(256),
            nn.SiLU(),
            nn.Dropout(drop1), #0.45
            nn.Linear(256, 128),
            nn.BatchNorm1d(128),
            nn.SiLU(),
            nn.Dropout(drop2), #0.35
        )
        self.emotion_head = nn.Linear(128, n_classes)

        self.grl = GradientReversalLayer()
        self.video_adversary = nn.Sequential(
            nn.Linear(128, 64),
            nn.SiLU(),
            nn.Linear(64, n_videos),
        )

    def forward(self, x: torch.Tensor, alpha: float = 0.0):
        h = self.encoder(x)
        emo_logits = self.emotion_head(h)
        self.grl.alpha = alpha
        vid_logits = self.video_adversary(self.grl(h))
        return emo_logits, vid_logits

class EmotionMLP(nn.Module):
    """Perceptron multicouche régularisé pour la classification affective."""

    def __init__(self, in_dim: int, n_classes: int, drop1: float = 0.45, drop2: float = 0.35):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, 256),
            nn.BatchNorm1d(256),
            nn.SiLU(),
            nn.Dropout(drop1),
            nn.Linear(256, 128),
            nn.BatchNorm1d(128),
            nn.SiLU(),
            nn.Dropout(drop2),
            nn.Linear(128, n_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)

class ResLayerNormMLP(nn.Module):
    """MLP résiduel avec LayerNorm (normalisation par essai) et GELU."""

    def __init__(self, in_dim: int, n_classes: int, drop1: float = 0.45, drop2: float = 0.35):
        super().__init__()
        self.input_proj = nn.Sequential(
            nn.Linear(in_dim, 256),
            nn.LayerNorm(256),
            nn.GELU(),
            nn.Dropout(drop1),
        )
        self.res_block = nn.Sequential(
            nn.Linear(256, 256),
            nn.LayerNorm(256),
            nn.GELU(),
            nn.Dropout(drop2),
            nn.Linear(256, 256),
            nn.LayerNorm(256),
        )
        self.act = nn.GELU()
        self.head = nn.Linear(256, n_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.input_proj(x)
        h = self.act(h + self.res_block(h))
        return self.head(h)

def _train_predict_mlp(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    X_te: np.ndarray,
    n_classes: int,
    seed: int,
    drop1: float = 0.45,
    drop2: float = 0.35,
    n_epochs: int = 28,
    arch: str = "bn",
) -> np.ndarray:
    """Entraîne un EmotionMLP sur GPU et retourne les probabilités prédites sur X_te."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(seed)

    if arch == "res_ln":
        model = ResLayerNormMLP(X_tr.shape[1], n_classes, drop1=drop1, drop2=drop2).to(device)
    else:
        model = EmotionMLP(X_tr.shape[1], n_classes, drop1=drop1, drop2=drop2).to(device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-2)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=n_epochs)
    criterion = nn.CrossEntropyLoss(label_smoothing=0.05)

    train_ds = TensorDataset(
        torch.tensor(X_tr, dtype=torch.float32),
        torch.tensor(y_tr, dtype=torch.long),
    )
    train_loader = DataLoader(train_ds, batch_size=256, shuffle=True)

    model.train()
    for _ in range(n_epochs):
        for bx, by in train_loader:
            bx, by = bx.to(device), by.to(device)
            optimizer.zero_grad()
            loss = criterion(model(bx), by)
            loss.backward()
            optimizer.step()
        scheduler.step()

    model.eval()
    with torch.no_grad():
        logits = model(torch.tensor(X_te, dtype=torch.float32, device=device))
        probs = torch.softmax(logits, dim=1).cpu().numpy()
    return probs


def _train_predict_gbdt(
    X_tr: np.ndarray, y_tr: np.ndarray, X_te: np.ndarray, n_classes: int, seed: int
) -> np.ndarray:
    """Entraîne LightGBM (ou HistGradientBoosting en fallback) et retourne les probabilités."""
    n_trees = 220 if n_classes > 2 else 300
    if HAS_LGBM:
        clf = lgb.LGBMClassifier(
            objective="multiclass" if n_classes > 2 else "binary",
            n_estimators=n_trees,
            learning_rate=0.04,
            num_leaves=15,
            max_depth=4,
            max_bin=127,
            colsample_bytree=0.35,
            subsample=0.8,
            subsample_freq=1,
            reg_alpha=2.0,
            reg_lambda=10.0,
            min_child_samples=40,
            n_jobs=-1,
            random_state=seed,
            verbose=-1,
        )
    else:
        clf = HistGradientBoostingClassifier(
            max_iter=n_trees,
            learning_rate=0.04,
            max_leaf_nodes=15,
            max_depth=4,
            max_bins=127,
            l2_regularization=10.0,
            min_samples_leaf=40,
            random_state=seed,
        )
    clf.fit(X_tr, y_tr)
    return clf.predict_proba(X_te)


def _train_predict_logreg(
    X_tr: np.ndarray, y_tr: np.ndarray, X_te: np.ndarray, seed: int, C: float = 0.03
) -> np.ndarray:
    """Entraîne une Régression Logistique fortement régularisée (L2)."""
    clf = LogisticRegression(C=C, max_iter=600, random_state=seed)
    clf.fit(X_tr, y_tr)
    return clf.predict_proba(X_te)


def normalize_ratings_per_subject(
    ratings: np.ndarray, participant_ids: np.ndarray
) -> np.ndarray:
    """Centre les notes subjectives (Valence / Arousal) par participant."""
    normed = np.full_like(ratings, np.nan, dtype=np.float64)
    for pid in np.unique(participant_ids):
        mask = (participant_ids == pid) & (~np.isnan(ratings))
        if np.any(mask):
            normed[mask] = ratings[mask] - np.median(ratings[mask])
    return normed


def evaluate_heterogeneous_ensemble(
    X: np.ndarray,
    y: np.ndarray,
    groups: np.ndarray,
    is_concordant: np.ndarray,
    modality_name: str,
    task_name: str,
    split_name: str,
    continuous_target: bool = False,
) -> list[dict]:
    """Évalue MLP, GBDT, LogReg L2 et leurs combinaisons sur les 5 plis GroupKFold."""
    gkf = GroupKFold(n_splits=5)

    if continuous_target:
        valid_mask = ~np.isnan(y)
        X, y, groups, is_concordant = (
            X[valid_mask], y[valid_mask], groups[valid_mask], is_concordant[valid_mask]
        )
        oof_true = np.empty(len(y), dtype=int)
        n_classes = 2
    else:
        classes, y_int = np.unique(y, return_inverse=True)
        n_classes = len(classes)
        oof_true = y_int

    oof_probs_mlp_high = np.zeros((len(y), n_classes), dtype=np.float64)
    oof_probs_mlp_med = np.zeros((len(y), n_classes), dtype=np.float64)
    oof_probs_mlp_low = np.zeros((len(y), n_classes), dtype=np.float64)
    oof_probs_res_ln = np.zeros((len(y), n_classes), dtype=np.float64)
    oof_probs_gbdt = np.zeros((len(y), n_classes), dtype=np.float64)
    oof_probs_lr_strongest = np.zeros((len(y), n_classes), dtype=np.float64)

    for fold, (train_idx, test_idx) in enumerate(gkf.split(X, y, groups)):
        scaler = StandardScaler()
        X_tr = scaler.fit_transform(X[train_idx])
        X_te = scaler.transform(X[test_idx])

        if continuous_target:
            thresh = np.median(y[train_idx])
            y_tr_fold = (y[train_idx] >= thresh).astype(int)
            oof_true[test_idx] = (y[test_idx] >= thresh).astype(int)
        else:
            y_tr_fold = y_int[train_idx]

        seed = 42 + fold
        oof_probs_mlp_high[test_idx] = _train_predict_mlp(
            X_tr, y_tr_fold, X_te, n_classes, seed=seed + 200, drop1=0.55, drop2=0.45
        )
        oof_probs_mlp_med[test_idx] = _train_predict_mlp(
            X_tr, y_tr_fold, X_te, n_classes, seed=seed, drop1=0.45, drop2=0.35
        )
        oof_probs_mlp_low[test_idx] = _train_predict_mlp(
            X_tr, y_tr_fold, X_te, n_classes, seed=seed + 100, drop1=0.25, drop2=0.15
        )
        oof_probs_res_ln[test_idx] = _train_predict_mlp(
            X_tr, y_tr_fold, X_te, n_classes, seed=seed + 300, drop1=0.45, drop2=0.35, arch="res_ln"
        )
        # HistGBDT moyenné sur 3 seeds (réduit la variance des arbres sur 100 % des features)
        gbdt_seeds = [seed, seed + 982, seed + 1983]
        oof_probs_gbdt[test_idx] = np.mean(
            [
                _train_predict_gbdt(X_tr, y_tr_fold, X_te, n_classes, seed=s)
                for s in gbdt_seeds
            ],
            axis=0,
        )

        gbdt_sharp = np.power(np.clip(oof_probs_gbdt, 1e-12, 1.0), 1.4)
        gbdt_sharp /= gbdt_sharp.sum(axis=1, keepdims=True)

        # LogReg L2 reçoit uniquement le top 700 (meilleur quand les colonnes bruitées sont filtrées)
        k_lr = min(700, X_tr.shape[1])
        selector_lr = SelectKBest(f_classif, k=k_lr)
        X_tr_lr = selector_lr.fit_transform(X_tr, y_tr_fold)
        X_te_lr = selector_lr.transform(X_te)

        oof_probs_lr_strongest[test_idx] = _train_predict_logreg(
            X_tr_lr, y_tr_fold, X_te_lr, seed=seed, C=0.01
        )

    def _geom_blend(weights_and_probs: list[tuple[float, np.ndarray]]) -> np.ndarray:
        log_sum = sum(w * np.log(np.clip(p, 1e-7, 1.0)) for w, p in weights_and_probs)
        return np.exp(log_sum)

    gbdt_tag = "LightGBM" if HAS_LGBM else "HistGBDT"
    candidates = [
        ("1_MLP_High_0.55_0.45", oof_probs_mlp_high),
        ("2_MLP_Med_0.45_0.35", oof_probs_mlp_med),
        ("3_MLP_Low_0.25_0.15", oof_probs_mlp_low),
        ("4_ResLayerNormMLP_0.45_0.35", oof_probs_res_ln),
        (f"5_{gbdt_tag}_Only", gbdt_sharp),
        ("6_LogReg_L2_C0.01_Strongest", oof_probs_lr_strongest),
        (
            f"7_Arith_TriArch(MLP_Med+ResLN+High=0.60)+{gbdt_tag}(0.25)+LR(0.15)",
            0.25 * oof_probs_mlp_med
            + 0.20 * oof_probs_res_ln
            + 0.15 * oof_probs_mlp_high
            + 0.25 * gbdt_sharp
            + 0.15 * oof_probs_lr_strongest,
        ),
        (
            f"8_Arith_CrossSubj_Opt(MLP+ResLN=0.45)+{gbdt_tag}(0.25)+LR_C0.03(0.30)",
            0.25 * oof_probs_mlp_med
            + 0.20 * oof_probs_res_ln
            + 0.25 * gbdt_sharp
            + 0.30 * oof_probs_lr_strongest,
        ),

        # --- Ensembles Géométriques ---
        (
            f"9_Geom_MLP_Med(0.55)+{gbdt_tag}(0.30)+LR(0.15)",
            _geom_blend([
                (0.55, oof_probs_mlp_med),
                (0.30, gbdt_sharp),
                (0.15, oof_probs_lr_strongest),
            ]),
        ),
        (
            f"10_Geom_HighMedMLP(0.55)+{gbdt_tag}(0.30)+LR(0.15)",
            _geom_blend([
                (0.35, oof_probs_mlp_med),
                (0.20, oof_probs_mlp_high),
                (0.30, gbdt_sharp),
                (0.15, oof_probs_lr_strongest),
            ]),
        ),
        (
            f"11_Geom_TriArch(MLP_Med+ResLN+High=0.60)+{gbdt_tag}(0.25)+LR(0.15)",
            _geom_blend([
                (0.25, oof_probs_mlp_med),
                (0.20, oof_probs_res_ln),
                (0.15, oof_probs_mlp_high),
                (0.25, gbdt_sharp),
                (0.15, oof_probs_lr_strongest),
            ]),
        ),
        (
            f"12_Geom_CrossSubj_Opt(MLP+ResLN=0.45)+{gbdt_tag}(0.25)+LR_C0.03(0.30)",
            _geom_blend([
                (0.25, oof_probs_mlp_med),
                (0.20, oof_probs_res_ln),
                (0.25, gbdt_sharp),
                (0.30, oof_probs_lr_strongest),
            ]),
        ),
        (
            f"13_Geom_Balanced_4Models(Med0.35+ResLN0.20+Low0.10)+{gbdt_tag}(0.20)+LR(0.15)",
            _geom_blend([
                (0.35, oof_probs_mlp_med),
                (0.20, oof_probs_res_ln),
                (0.10, oof_probs_mlp_low),
                (0.20, gbdt_sharp),
                (0.15, oof_probs_lr_strongest),
            ]),
        ),
        (
            f"14_Ens_TriMLP(0.55)+{gbdt_tag}(0.30)+LR(0.15)",
            0.20 * oof_probs_mlp_high
            + 0.20 * oof_probs_mlp_med
            + 0.15 * oof_probs_mlp_low
            + 0.30 * gbdt_sharp
            + 0.15 * oof_probs_lr_strongest,
        ),
        (
            f"15_Ens_TriMLP(0.65)+{gbdt_tag}(0.20)+LR(0.15)",
            0.25 * oof_probs_mlp_high
            + 0.25 * oof_probs_mlp_med
            + 0.15 * oof_probs_mlp_low
            + 0.20 * gbdt_sharp
            + 0.15 * oof_probs_lr_strongest,
        ),
        (
            f"16_Ens_HighMedMLP(0.60)+{gbdt_tag}(0.25)+LR(0.15)",
            0.30 * oof_probs_mlp_high
            + 0.30 * oof_probs_mlp_med
            + 0.25 * gbdt_sharp
            + 0.15 * oof_probs_lr_strongest,
        ),
        (
            f"17_GeomMean_TriMLP(0.55)+{gbdt_tag}(0.30)+LR(0.15)",
            np.exp(
                0.20 * np.log(np.clip(oof_probs_mlp_high, 1e-7, 1.0))
                + 0.20 * np.log(np.clip(oof_probs_mlp_med, 1e-7, 1.0))
                + 0.15 * np.log(np.clip(oof_probs_mlp_low, 1e-7, 1.0))
                + 0.30 * np.log(np.clip(gbdt_sharp, 1e-7, 1.0))
                + 0.15 * np.log(np.clip(oof_probs_lr_strongest, 1e-7, 1.0))
            ),
        ),
        (
            f"18_Geom_TriArch(ResLN0.30+Med0.18+High0.14)+{gbdt_tag}(0.26)+LR_C0.01(0.12)",
            _geom_blend([
                (0.18, oof_probs_mlp_med),
                (0.30, oof_probs_res_ln),
                (0.14, oof_probs_mlp_high),
                (0.26, gbdt_sharp),
                (0.12, oof_probs_lr_strongest),
            ]),
        ),
        (
            f"19_Geom_ResLN_Focus(ResLN0.32+Med0.25)+{gbdt_tag}(0.28)+LR_C0.01(0.15)",
            _geom_blend([
                (0.32, oof_probs_res_ln),
                (0.25, oof_probs_mlp_med),
                (0.28, gbdt_sharp),
                (0.15, oof_probs_lr_strongest),
            ]),
        ),
        (
            f"20_Geom_CrossSubj_Opt(High0.22+Med0.20+ResLN0.18)+{gbdt_tag}(0.28)+LR_C0.01(0.12)",
            _geom_blend([
                (0.22, oof_probs_mlp_high),
                (0.20, oof_probs_mlp_med),
                (0.18, oof_probs_res_ln),
                (0.28, gbdt_sharp),
                (0.12, oof_probs_lr_strongest),
            ]),
        ),
    ]

    rows = []
    for model_name, probs in candidates:
        oof_pred = probs.argmax(axis=1)
        rows.append({
            "modality": modality_name,
            "model": model_name,
            "task": task_name,
            "split_strategy": split_name,
            "n_trials": len(oof_true),
            "accuracy_overall_pct": round(float(accuracy_score(oof_true, oof_pred)) * 100, 2),
            "balanced_acc_overall_pct": round(float(balanced_accuracy_score(oof_true, oof_pred)) * 100, 2),
            "accuracy_concordant_pct": round(float(accuracy_score(oof_true[is_concordant], oof_pred[is_concordant])) * 100, 2),
            "accuracy_discordant_pct": round(float(accuracy_score(oof_true[~is_concordant], oof_pred[~is_concordant])) * 100, 2),
        })
    return rows

# DANN evaluate
def evaluate_adversarial_split(
    X: np.ndarray,
    y: np.ndarray,
    video_ids: np.ndarray,
    groups: np.ndarray,
    is_concordant: np.ndarray,
    task_name: str,
    split_name: str,
    continuous_target: bool = False,
    adv_weight: float = 0.2,
    drop1: float = 0.45,
    drop2: float = 0.35
) -> dict:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    gkf = GroupKFold(n_splits=5)

    if continuous_target:
        valid_mask = ~np.isnan(y)
        X, y, video_ids, groups, is_concordant = (
            X[valid_mask], y[valid_mask], video_ids[valid_mask], groups[valid_mask], is_concordant[valid_mask]
        )
        oof_true = np.empty(len(y), dtype=int)
        oof_pred = np.empty(len(y), dtype=int)
        n_classes = 2
    else:
        classes, y_int = np.unique(y, return_inverse=True)
        n_classes = len(classes)
        oof_true = y_int
        oof_pred = np.empty_like(y_int)

    n_epochs = 25

    for fold, (train_idx, test_idx) in enumerate(gkf.split(X, y, groups)):
        scaler = StandardScaler()
        X_tr = scaler.fit_transform(X[train_idx])
        X_te = scaler.transform(X[test_idx])

        if continuous_target:
            thresh = np.median(y[train_idx])
            y_tr_fold = (y[train_idx] >= thresh).astype(int)
            oof_true[test_idx] = (y[test_idx] >= thresh).astype(int)
        else:
            y_tr_fold = y_int[train_idx]

        # Encodage des vidéos présentes uniquement dans le train
        _, vid_tr_int = np.unique(video_ids[train_idx], return_inverse=True)
        n_train_videos = int(vid_tr_int.max()) + 1

        torch.manual_seed(42 + fold)
        model = DomainAdversarialEmotionMLP(X.shape[1], n_classes, n_train_videos, drop1=drop1, drop2=drop2).to(device)
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-2)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=n_epochs)
        crit_emo = nn.CrossEntropyLoss(label_smoothing=0.05)
        crit_vid = nn.CrossEntropyLoss()

        train_ds = TensorDataset(
            torch.tensor(X_tr, dtype=torch.float32),
            torch.tensor(y_tr_fold, dtype=torch.long),
            torch.tensor(vid_tr_int, dtype=torch.long),
        )
        train_loader = DataLoader(train_ds, batch_size=256, shuffle=True)

        model.train()
        warmup_epochs = 8
        for epoch in range(n_epochs):
            # 1. Warmup sur les émotions seules, puis montée douce de la punition
            if epoch < warmup_epochs:
                alpha = 0.0
            else:
                p = float(epoch - warmup_epochs) / float(n_epochs - warmup_epochs)
                alpha = adv_weight * (2.0 / (1.0 + np.exp(-10.0 * p)) - 1.0)

            for bx, by, bv in train_loader:
                bx, by, bv = bx.to(device), by.to(device), bv.to(device)
                optimizer.zero_grad()
                emo_logits, vid_logits = model(bx, alpha=alpha)
                loss_emo = crit_emo(emo_logits, by)
                # On n'applique la perte adversariale qu'après le warmup
                loss = loss_emo + (crit_vid(vid_logits, bv) if alpha > 0.0 else 0.0)
                loss.backward()
                optimizer.step()
            scheduler.step()

        model.eval()
        with torch.no_grad():
            emo_logits, _ = model(torch.tensor(X_te, dtype=torch.float32, device=device), alpha=0.0)
            oof_pred[test_idx] = emo_logits.argmax(dim=1).cpu().numpy()

    return {
        "task": task_name,
        "split_strategy": split_name,
        "n_trials": len(oof_true),
        "accuracy_overall_pct": round(float(accuracy_score(oof_true, oof_pred)) * 100, 2),
        "balanced_acc_overall_pct": round(float(balanced_accuracy_score(oof_true, oof_pred)) * 100, 2),
        "accuracy_concordant_pct": round(float(accuracy_score(oof_true[is_concordant], oof_pred[is_concordant])) * 100, 2),
        "accuracy_discordant_pct": round(float(accuracy_score(oof_true[~is_concordant], oof_pred[~is_concordant])) * 100, 2),
    }

def process(data_dir: Path, out_dir: Path) -> None:
    """Point d'entrée principal exécuté par le workflow HABS."""
    t0 = time.perf_counter()
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Chargement et nettoyage des annotations (gestion de TESTSUBJECT et outliers)
    labels = pd.read_csv(data_dir / "labels_train.csv", na_values=["TESTSUBJECT"])
    labels = labels.dropna(subset=["final_emotion_label", "video", "start_marker"])
    if "flagged_outliers" in labels.columns:
        labels = labels[labels["flagged_outliers"].fillna(0) == 0]

    # 2. Détection automatique des participants disponibles physiquement sur le disque
    target_folder = data_dir / ("PREPROCESSED" if USE_PREPROCESSED else "CURATED")
    if not target_folder.exists():
        target_folder = data_dir / "CURATED"

    # On ne retient que les dossiers P* qui possèdent au moins un enregistrement emotion-video
    available_pids = {
        p.name
        for p in target_folder.glob("P*")
        if p.is_dir() and list(p.glob("*_task-emotion-video*.bdf"))
    }

    # Intersection avec les participants annotés dans labels_train.csv
    participants = sorted(set(labels["participant_id"].unique()) & available_pids)
    if MAX_PARTICIPANTS is not None:
        participants = participants[:MAX_PARTICIPANTS]

    print(f"{len(available_pids)} participant(s) avec BDF emotion-video détectés dans {target_folder.name}.")
    print(f"Extraction des features DE sur {len(participants)} participant(s)...")
    all_records = []
    for pid in participants:
        p_labels = labels[labels["participant_id"] == pid]
        for day, day_labels in p_labels.groupby("day"):
            records = extract_session_features(data_dir, pid, int(day), day_labels)
            all_records.extend(records)

    if not all_records:
        raise RuntimeError("Aucun essai valide extrait. Vérifiez les chemins BDF / metadata.")
    
    print(f"Extraction BDF terminée en {time.perf_counter() - t0:.1f}s.", flush=True)

    df_trials = pd.DataFrame(all_records)

    # Remplace l'ancien filtrage sur "features" : on vérifie l'homogénéité des deux modalités
    dim_eeg = df_trials["eeg_features"].apply(len).mode()[0]
    dim_periph = df_trials["periph_features"].apply(len).mode()[0]
    df_trials = df_trials[
        (df_trials["eeg_features"].apply(len) == dim_eeg)
        & (df_trials["periph_features"].apply(len) == dim_periph)
    ].reset_index(drop=True)

    X_eeg = np.vstack(df_trials["eeg_features"].to_numpy())
    X_periph = np.vstack(df_trials["periph_features"].to_numpy())

    X_multi = np.hstack([X_eeg, X_periph])

    y_emotion = df_trials["final_emotion"].to_numpy()
    pids = df_trials["participant_id"].to_numpy()
    y_valence_norm = normalize_ratings_per_subject(df_trials["rating_valence"].to_numpy(dtype=float), pids)
    y_arousal_norm = normalize_ratings_per_subject(df_trials["rating_arousal"].to_numpy(dtype=float), pids)
    is_conc = df_trials["is_concordant"].to_numpy()
    video_ids = df_trials["video"].to_numpy()

    tasks = [
        ("12_Emotions", y_emotion, False),
        #("Valence_Binary_Norm", y_valence_norm, True),
        #("Arousal_Binary_Norm", y_arousal_norm, True),
    ]

    print(
        f"\nDataset prêt : {len(df_trials)} essais | "
        f"EEG dim : {X_eeg.shape[1]} | Périph dim : {X_periph.shape[1]} | "
        f"Multi dim : {X_multi.shape[1]}",
        flush=True,
    )
    print(
        f"      -> Concordants : {is_conc.mean() * 100:.1f}% | Discordants : {(~is_conc).mean() * 100:.1f}%",
        flush=True,
    )

    modalities = [
        ("Multimodal", X_multi),
    ]

    splits = [
        ("Cross-Subject (Videos partagees)", df_trials["participant_id"].to_numpy()),
        ("Cross-Video (Videos inedites)", df_trials["video"].to_numpy()),
        #("Cross-Theme (Themes inedits)", df_trials["video_theme"].to_numpy()),
    ]

    adv_configs = [
        ("MLP_Standard", 0.0),
        #("DANN_Medium_0.15", 0.15),
        #("DANN_Large_0.3", 0.3),
    ]


    results = []
    for task_name, y_target, is_cont in tasks:
        for mod_name, X_mod in modalities:
            for split_name, grp in splits:
                print(
                    f"      -> [{task_name}] | [{mod_name}] | [{split_name}]...",
                    flush=True,
                )
                res = evaluate_heterogeneous_ensemble(
                    X_mod,
                    y_target,
                    grp,
                    is_conc,
                    mod_name,
                    task_name,
                    split_name,
                    continuous_target=is_cont,
                )
                results.extend(res)

    results_df = pd.DataFrame(results)
    # Réordonner les colonnes pour mettre 'modality' en premier
    #cols = ["modality"] + [c for c in results_df.columns if c != "modality"]
    #results_df = results_df[cols]

    print("\n--- RÉSULTATS COMPARATIFS PAR MODALITÉ ---", flush=True)
    print(results_df.to_string(index=False), flush=True)

    results_df.to_csv(out_dir / "habs_reproduction_results.csv", index=False)
    df_trials.drop(
        columns=["eeg_features", "periph_features"]
    ).to_csv(out_dir / "extracted_trials_metadata.csv", index=False)
    print(f"Fichiers sauvegardés dans {out_dir}.", flush=True)