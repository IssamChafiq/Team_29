"""Reproduction de l'expérience HABS (Stimulus Confound vs Emotion Decoding)
dans un fichier unique process.py.
"""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.signal import butter, sosfiltfilt
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, balanced_accuracy_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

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


def compute_differential_entropy(eeg_trial: np.ndarray, sfreq: float) -> np.ndarray:
    """Calcule la Differential Entropy (DE) par bande de fréquence et par fenêtre de 2s.
    eeg_trial : shape (n_channels, n_samples)
    Retourne : vecteur 1D aplati (n_windows * n_channels * n_bands)
    """
    n_channels, n_samples = eeg_trial.shape
    win_samples = int(WINDOW_S * sfreq)
    n_windows = n_samples // win_samples

    if n_windows == 0:
        return np.array([])

    # Découpage en fenêtres non chevauchantes de 2s
    trimmed = eeg_trial[:, : n_windows * win_samples]
    windows = trimmed.reshape(n_channels, n_windows, win_samples)

    de_features = []
    for low, high in FREQ_BANDS.values():
        sos = butter(4, [low, high], btype="bandpass", fs=sfreq, output="sos")
        filtered = sosfiltfilt(sos, windows, axis=-1)
        # Variance par canal et fenêtre -> DE = 0.5 * log(2 * pi * e * var)
        var = np.var(filtered, axis=-1) + 1e-12
        de = 0.5 * np.log(2 * np.pi * np.e * var)
        de_features.append(de)

    # Shape finale : (n_bands, n_channels, n_windows) -> moyenne temporelle ou concaténation
    # Ici on prend la moyenne sur les fenêtres (standard DE par essai) : (n_bands * n_channels,)
    de_stack = np.stack(de_features, axis=0)  # (5, n_channels, n_windows)
    return de_stack.mean(axis=-1).flatten()


def compute_peripheral_features(periph_trial: np.ndarray) -> np.ndarray:
    """Extrait des statistiques robustes aux légers décalages temporels (ECG, GSR, Resp, Pupille)."""
    if periph_trial.size == 0:
        return np.array([])

    n_chans, n_samples = periph_trial.shape
    half = n_samples // 2

    med_all = np.zeros(n_chans)
    iqr_all = np.zeros(n_chans)
    std_all = np.zeros(n_chans)
    delta_response = np.zeros(n_chans)

    for i in range(n_chans):
        sig = periph_trial[i]
        valid = sig[~np.isnan(sig)]
        if valid.size == 0:
            continue

        med_all[i] = np.median(valid)
        q75, q25 = np.percentile(valid, [75, 25])
        iqr_all[i] = q75 - q25
        std_all[i] = np.std(valid)

        v1 = sig[:half][~np.isnan(sig[:half])]
        v2 = sig[half:][~np.isnan(sig[half:])]
        if v1.size > 0 and v2.size > 0:
            delta_response[i] = np.median(v2) - np.median(v1)

    return np.concatenate([med_all, iqr_all, std_all, delta_response])


def extract_session_features(
    data_dir: Path, participant_id: str, day: int, session_labels: pd.DataFrame
) -> list[dict]:
    """Charge un BDF emotion-video et extrait EEG (DE normalisée) + signaux autonomes (sans gaze)."""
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

    # --- 1. EEG : Normalisation intra-session pour réduire la variabilité inter-sujets ---
    eeg_chans = [
        ch for ch in channels.loc[channels.mne_type == "eeg", "bdf_label"].tolist()
        if ch not in ("T9", "T10")
    ]
    units = channels.set_index("bdf_label")["header_unit"].to_dict()
    eeg_matrix = np.vstack(
        [signals[ch].to_numpy(dtype=np.float64) * TO_VOLTS.get(units[ch], 1e-6) for ch in eeg_chans]
    )
    eeg_mean = np.mean(eeg_matrix, axis=1, keepdims=True)
    eeg_std = np.std(eeg_matrix, axis=1, keepdims=True) + 1e-12
    eeg_matrix = (eeg_matrix - eeg_mean) / eeg_std

    # --- 2. Périphérique : ECG, GSR, Respiration, Pupille (EXCLUSION explicite du Gaze) ---
    lbl_lower = channels.bdf_label.str.lower()
    periph_mask = (
        (~channels.mne_type.isin(["eeg", "stim"]))
        & (~lbl_lower.str.contains("status|marker|trig|gaze|eye_x|eye_y|pos_x|pos_y", na=False))
    )
    periph_chans = sorted(channels.loc[periph_mask, "bdf_label"].tolist())

    if periph_chans:
        periph_matrix = np.vstack(
            [signals[ch].to_numpy(dtype=np.float64) for ch in periph_chans]
        )
        p_mean = np.nanmean(periph_matrix, axis=1, keepdims=True)
        p_std = np.nanstd(periph_matrix, axis=1, keepdims=True) + 1e-8
        periph_matrix = (periph_matrix - p_mean) / p_std
    else:
        periph_matrix = np.empty((0, eeg_matrix.shape[1]))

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

        # On cible les 10 dernières secondes de la vidéo (pic émotionnel), sans rallonger le calcul
        if dur_s > TRIAL_DURATION_S:
            start_s = onset_rel_s + (dur_s - TRIAL_DURATION_S)
        else:
            start_s = onset_rel_s

        start_idx = int(round(start_s * sfreq))
        end_idx = start_idx + int(round(TRIAL_DURATION_S * sfreq))

        if start_idx < 0 or end_idx > n_total_samples:
            continue

        eeg_feat = compute_differential_entropy(eeg_matrix[:, start_idx:end_idx], sfreq)
        if eeg_feat.size == 0:
            continue

        periph_feat = compute_peripheral_features(periph_matrix[:, start_idx:end_idx])

        extracted_trials.append({
            "participant_id": participant_id,
            "day": day,
            "video": str(row["video"]),
            "video_theme": row["video_theme"],
            "default_emotion": row["default_emotion_label"],
            "expected_emotion": row["expected_emotion_label"],
            "final_emotion": row["final_emotion_label"],
            "is_concordant": row["final_emotion_label"] == row["default_emotion_label"],
            "eeg_features": eeg_feat,
            "periph_features": periph_feat,
        })

    return extracted_trials


class EmotionMLP(nn.Module):
    """MLP léger avec régularisation forte pour données physiologiques multimodales."""

    def __init__(self, in_dim: int, n_classes: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, 256),
            nn.BatchNorm1d(256),
            nn.SiLU(),
            nn.Dropout(0.45),
            nn.Linear(256, 128),
            nn.BatchNorm1d(128),
            nn.SiLU(),
            nn.Dropout(0.35),
            nn.Linear(128, n_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def evaluate_split(
    X: np.ndarray, y: np.ndarray, groups: np.ndarray, is_concordant: np.ndarray, split_name: str
) -> dict:
    """Évalue un MLP PyTorch sur GPU avec GroupKFold (5 plis) et pondération des classes."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    classes, y_int = np.unique(y, return_inverse=True)
    n_classes = len(classes)

    gkf = GroupKFold(n_splits=5)
    oof_preds_int = np.empty_like(y_int)

    for fold, (train_idx, test_idx) in enumerate(gkf.split(X, y_int, groups)):
        scaler = StandardScaler()
        X_tr = scaler.fit_transform(X[train_idx])
        X_te = scaler.transform(X[test_idx])

        # Poids inverses à la fréquence des classes pour compenser le déséquilibre
        counts = np.bincount(y_int[train_idx], minlength=n_classes).astype(np.float32)
        weights = len(train_idx) / (n_classes * np.maximum(counts, 1.0))
        class_weights = torch.tensor(weights, dtype=torch.float32, device=device)

        torch.manual_seed(42 + fold)
        model = EmotionMLP(X.shape[1], n_classes).to(device)
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-2)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=25)
        criterion = nn.CrossEntropyLoss(weight=class_weights, label_smoothing=0.05)

        train_ds = TensorDataset(
            torch.tensor(X_tr, dtype=torch.float32),
            torch.tensor(y_int[train_idx], dtype=torch.long),
        )
        train_loader = DataLoader(train_ds, batch_size=256, shuffle=True)

        model.train()
        for _ in range(25):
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
            oof_preds_int[test_idx] = logits.argmax(dim=1).cpu().numpy()

    oof_preds = classes[oof_preds_int]

    return {
        "split_strategy": split_name,
        "n_trials": len(y),
        "n_concordant": int(is_concordant.sum()),
        "n_discordant": int((~is_concordant).sum()),
        "accuracy_overall_pct": round(float(accuracy_score(y, oof_preds)) * 100, 2),
        "balanced_acc_overall_pct": round(float(balanced_accuracy_score(y, oof_preds)) * 100, 2),
        "accuracy_concordant_pct": round(float(accuracy_score(y[is_concordant], oof_preds[is_concordant])) * 100, 2),
        "accuracy_discordant_pct": round(float(accuracy_score(y[~is_concordant], oof_preds[~is_concordant])) * 100, 2),
    }


def process(data_dir: Path, out_dir: Path) -> None:
    """Point d'entrée principal exécuté par le workflow HABS."""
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

    df_trials = pd.DataFrame(all_records)

    # Remplace l'ancien filtrage sur "features" : on vérifie l'homogénéité des deux modalités
    dim_eeg = df_trials["eeg_features"].apply(len).mode()[0]
    dim_periph = df_trials["periph_features"].apply(len).mode()[0]
    df_trials = df_trials[
        (df_trials["eeg_features"].apply(len) == dim_eeg)
        & (df_trials["periph_features"].apply(len) == dim_periph)
    ].reset_index(drop=True)

    # Construction des 3 matrices d'entrée (EEG seul, Périphérique seul, Fusion multimodale)
    X_eeg = np.vstack(df_trials["eeg_features"].to_numpy())
    X_periph = np.vstack(df_trials["periph_features"].to_numpy())
    X_multi = np.hstack([X_eeg, X_periph])

    y = df_trials["final_emotion"].to_numpy()
    is_conc = df_trials["is_concordant"].to_numpy()

    print(
        f"\nDataset prêt : {len(df_trials)} essais | "
        f"EEG: {X_eeg.shape[1]} feats | Periph: {X_periph.shape[1]} feats | Multi: {X_multi.shape[1]} feats",
        flush=True,
    )
    print(
        f"      -> Concordants : {is_conc.mean() * 100:.1f}% | Discordants : {(~is_conc).mean() * 100:.1f}%",
        flush=True,
    )

    modalities = [
        ("EEG_only", X_eeg),
        ("Peripheral_only", X_periph),
        ("Multimodal_EEG+Periph", X_multi),
    ]

    splits = [
        ("Cross-Subject (Videos partagees)", df_trials["participant_id"].to_numpy()),
        ("Cross-Video (Videos inedites)", df_trials["video"].to_numpy()),
        ("Cross-Theme (Themes inedits)", df_trials["video_theme"].to_numpy()),
    ]

    results = []
    for mod_name, X_mod in modalities:
        for split_name, grp in splits:
            print(f"      -> Évaluation [{mod_name}] sur [{split_name}]...", flush=True)
            res = evaluate_split(X_mod, y, grp, is_conc, split_name)
            res["modality"] = mod_name
            results.append(res)

    results_df = pd.DataFrame(results)
    # Réordonner les colonnes pour mettre 'modality' en premier
    cols = ["modality"] + [c for c in results_df.columns if c != "modality"]
    results_df = results_df[cols]

    print("\n--- RÉSULTATS COMPARATIFS PAR MODALITÉ ---", flush=True)
    print(results_df.to_string(index=False), flush=True)

    results_df.to_csv(out_dir / "habs_reproduction_results.csv", index=False)
    df_trials.drop(columns=["eeg_features", "periph_features"]).to_csv(
        out_dir / "extracted_trials_metadata.csv", index=False
    )
    print(f"Fichiers sauvegardés dans {out_dir}.", flush=True)