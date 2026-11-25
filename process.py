"""The only file you need to change.

This one is the notebook's example feature, run over many recordings instead
of one: load a resting-state recording with the dataset's own loader, take the
Welch power spectrum of every electrode, and integrate 8-12 Hz to get absolute
alpha power in uV^2. Explore in starting_notebooks/bdf_exploration.ipynb, then
change this file -- it is the same computation, so the numbers agree.

It is a starting point, not a suggestion about what to study.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import mne
import numpy as np
import pandas as pd
import pyedflib
from scipy.signal import butter, find_peaks, sosfiltfilt

SCRIPT_DIR = Path(__file__).resolve().parent
STARTING_NOTEBOOKS_DIR = SCRIPT_DIR / "starting_notebooks"
if str(STARTING_NOTEBOOKS_DIR) not in sys.path:
    sys.path.insert(0, str(STARTING_NOTEBOOKS_DIR))

from bdf_loader import uV_to_uS  # noqa: E402

mne.set_log_level("ERROR")

TRIAL_S = 10.0
BASELINE_S = 2.0
ECG_COLS = ["ecg_hr", "ecg_rr_sd", "ecg_hr_change"]
GSR_COLS = ["gsr_mean_delta", "gsr_max_delta", "gsr_slope"]
LABEL_COLS = [
    "cohort",
    "participant_id",
    "day",
    "start_marker",
    "rating_arousal",
    "expected_emotion_label",
    "self_reported_emotion_1",
]
MERGE_KEYS = ["participant_id", "day", "start_marker"]


def resolve_data_root(data_dir: Path | None = None) -> Path:
    """Locate the dataset root (HABS server /data by default, else local sample)."""
    if data_dir is not None:
        return data_dir.resolve()
    for candidate in (Path("/data"), SCRIPT_DIR / "sample", Path.cwd()):
        if (candidate / "PREPROCESSED").is_dir():
            return candidate.resolve()
    raise FileNotFoundError(
        "Could not locate PREPROCESSED/ directory. Pass --data-dir explicitly."
    )


def resolve_markers_path(data_root: Path, markers_path: Path | None = None) -> Path:
    """Locate markers.csv in data_root or starting_notebooks/."""
    if markers_path is not None:
        if not markers_path.is_file():
            raise FileNotFoundError(f"Markers file not found: {markers_path}")
        return markers_path.resolve()
    for candidate in (data_root / "markers.csv", STARTING_NOTEBOOKS_DIR / "markers.csv"):
        if candidate.is_file():
            return candidate.resolve()
    raise FileNotFoundError(
        f"markers.csv not found in {data_root} or {STARTING_NOTEBOOKS_DIR}."
    )


def load_end_marker_map(markers_path: Path) -> dict[int, int]:
    """Load video start-to-end marker lookup (Start Marker >= 10100)."""
    marker_key = pd.read_csv(markers_path)
    video_key = marker_key.loc[marker_key["Start Marker"] >= 10100].set_index(
        "Start Marker"
    )
    return video_key["End Marker"].to_dict()


def load_labels(labels_path: Path) -> pd.DataFrame:
    """Load and normalize trial labels for merging on (participant_id, day, start_marker)."""
    if not labels_path.is_file():
        raise FileNotFoundError(f"labels_train.csv not found at {labels_path}")

    labels = pd.read_csv(
        labels_path,
        na_values=["TESTSUBJECT"],
        usecols=LABEL_COLS,
    )
    labels["participant_id"] = labels["participant_id"].astype(str).str.strip()
    labels["day"] = pd.to_numeric(
        labels["day"].astype(str).str.extract(r"(\d+)")[0], errors="coerce"
    )
    labels["start_marker"] = pd.to_numeric(labels["start_marker"], errors="coerce")
    labels["rating_arousal"] = pd.to_numeric(labels["rating_arousal"], errors="coerce")
    labels["cohort"] = pd.to_numeric(labels["cohort"], errors="coerce").astype("Int64")

    labels = labels.dropna(subset=["day", "start_marker"]).copy()
    labels[["day", "start_marker"]] = labels[["day", "start_marker"]].astype(int)

    if labels.duplicated(MERGE_KEYS).any():
        raise ValueError(
            "Ambiguous trial markers in labels_train.csv; duplicate (participant_id, day, start_marker) keys found."
        )
    return labels


def detect_beats(ecg: np.ndarray, fs: float) -> np.ndarray:
    """Approximate R-peak sample indices: 5-20 Hz band-pass, rectify, smooth, find peaks."""
    sos = butter(2, (5, 20), btype="bandpass", fs=fs, output="sos")
    width = max(1, round(0.08 * fs))
    envelope = np.convolve(
        np.abs(sosfiltfilt(sos, ecg)), np.ones(width) / width, mode="same"
    )
    prominence = float(np.std(envelope))
    if prominence <= 0.0 or not np.isfinite(prominence):
        return np.array([], dtype=int)
    peaks, _ = find_peaks(envelope, distance=round(0.4 * fs), prominence=prominence)
    return peaks


def extract_ecg_features(ecg: np.ndarray, fs: float) -> dict[str, float] | None:
    """Compute ecg_hr, ecg_rr_sd (ms), and ecg_hr_change, or None if unparseable."""
    if ecg.size == 0 or not np.isfinite(ecg).all():
        return None
    try:
        peaks = detect_beats(ecg, fs)
    except ValueError:
        return None
    if len(peaks) < 2:
        return None

    rr = np.diff(peaks) / fs
    plausible = (rr >= 0.4) & (rr <= 1.5)  # 40-150 bpm
    hr = 60.0 / rr[plausible]
    beat_s = peaks[1:][plausible] / fs
    late = beat_s >= TRIAL_S / 2.0
    if plausible.sum() < 6 or late.all() or not late.any():
        return None

    return {
        "ecg_hr": float(np.median(hr)),
        "ecg_rr_sd": float(1000.0 * np.std(rr[plausible])),
        "ecg_hr_change": float(hr[late].mean() - hr[~late].mean()),
    }


def extract_gsr_features(gsr: np.ndarray, fs: float) -> dict[str, float]:
    """Compute baseline-relative GSR mean delta, max delta (uS), and slope (uS/s)."""
    n_baseline = round(BASELINE_S * fs)
    response = gsr[n_baseline:] - gsr[:n_baseline].mean()
    seconds = np.arange(len(response)) / fs
    post_latency = seconds >= 2.0
    mean_delta = (
        float(response[post_latency].mean())
        if post_latency.any()
        else float(response.mean())
    )
    step = 20 if len(seconds[::20]) >= 2 else 1
    slope = float(np.polyfit(seconds[::step], response[::step], 1)[0])
    return {
        "gsr_mean_delta": mean_delta,
        "gsr_max_delta": float(response.max()),
        "gsr_slope": slope,
    }


def video_intervals(
    bdf_path: Path, end_marker: dict[int, int]
) -> list[tuple[float, float, int]]:
    """Pair each video start marker with the immediately following matching end marker."""
    raw = mne.io.read_raw_bdf(bdf_path, preload=False, verbose="ERROR")
    try:
        events = (
            pd.DataFrame(
                {
                    "time": raw.annotations.onset - raw.first_time,
                    "code": pd.to_numeric(raw.annotations.description, errors="coerce"),
                }
            )
            .dropna()
            .reset_index(drop=True)
        )
    finally:
        raw.close()

    pairs: list[tuple[float, float, int]] = []
    for i in range(len(events) - 1):
        start, end = events.iloc[i], events.iloc[i + 1]
        marker = int(start.code)
        if (
            marker in end_marker
            and end.code == end_marker[marker]
            and end.time > start.time
        ):
            pairs.append((float(start.time), float(end.time), marker))
    return pairs


def process_bdf(
    bdf_path: Path, end_marker: dict[int, int]
) -> tuple[list[dict], list[dict]]:
    """Extract valid trial features and quality log entries for one day-1 BDF."""
    participant = bdf_path.parent.name
    intervals = video_intervals(bdf_path, end_marker)
    rows: list[dict] = []
    log_entries: list[dict] = []

    with pyedflib.EdfReader(str(bdf_path)) as reader:
        names = reader.getSignalLabels()
        if "ECG" not in names or "GSR" not in names:
            log_entries.append(
                {
                    "participant_id": participant,
                    "start_marker": None,
                    "status": "missing ECG or GSR channel",
                }
            )
            return rows, log_entries

        ecg_id, gsr_id = names.index("ECG"), names.index("GSR")
        ecg_fs = float(reader.getSampleFrequency(ecg_id))
        gsr_fs = float(reader.getSampleFrequency(gsr_id))
        n_ecg_samples = int(reader.getNSamples()[ecg_id])

        gsr_unit = (
            reader.getPhysicalDimension(gsr_id)
            .strip()
            .replace("µ", "u")
            .replace("μ", "u")
        )
        if gsr_unit != "uV":
            log_entries.append(
                {
                    "participant_id": participant,
                    "start_marker": None,
                    "status": f"unexpected GSR unit ({gsr_unit!r})",
                }
            )
            return rows, log_entries

        gsr_uV = reader.readSignal(gsr_id)
        gsr_uS = uV_to_uS(gsr_uV)
        floor, ceiling = float(np.nanmin(gsr_uV)), float(np.nanmax(gsr_uV))
        gsr_duration_s = len(gsr_uS) / gsr_fs
        ecg_duration_s = n_ecg_samples / ecg_fs

        for order, (start_s, end_s, marker) in enumerate(intervals):
            ecg_feats = None
            gsr_feats = None

            if end_s - start_s < TRIAL_S - 0.1:
                status = "video shorter than 10 s"
            elif start_s < BASELINE_S:
                status = "no pre-video baseline"
            elif start_s + TRIAL_S > gsr_duration_s or start_s + TRIAL_S > ecg_duration_s:
                status = "window exceeds recording"
            else:
                first = round((start_s - BASELINE_S) * gsr_fs)
                last = round((start_s + TRIAL_S) * gsr_fs)
                gsr_window = gsr_uS[first:last]
                raw_window = gsr_uV[first:last]

                if (
                    first < 0
                    or len(gsr_window) <= round(BASELINE_S * gsr_fs)
                    or not np.isfinite(gsr_window).all()
                ):
                    status = "GSR non-finite"
                elif (
                    np.mean(np.diff(gsr_window) == 0) > 0.5
                    or np.mean((raw_window <= floor) | (raw_window >= ceiling)) > 0.01
                ):
                    status = "GSR flat or clipped"
                else:
                    ecg_start = round(start_s * ecg_fs)
                    ecg_len = round(TRIAL_S * ecg_fs)
                    ecg_window = reader.readSignal(ecg_id, ecg_start, ecg_len)
                    ecg_feats = extract_ecg_features(ecg_window, ecg_fs)
                    if ecg_feats is None:
                        status = "unparseable ECG beats"
                    else:
                        gsr_feats = extract_gsr_features(gsr_window, gsr_fs)
                        all_vals = list(ecg_feats.values()) + list(gsr_feats.values())
                        if not np.isfinite(all_vals).all():
                            status = "non-finite features"
                            ecg_feats = None
                            gsr_feats = None
                        else:
                            status = "kept"

            log_entries.append(
                {"participant_id": participant, "start_marker": marker, "status": status}
            )
            if status == "kept" and ecg_feats is not None and gsr_feats is not None:
                rows.append(
                    {
                        "participant_id": participant,
                        "day": 1,
                        "start_marker": marker,
                        "trial_order": order,
                        **ecg_feats,
                        **gsr_feats,
                    }
                )

    return rows, log_entries


def process(
    data_dir: Path,
    out_dir: Path,
    markers_path: Path | None = None,
    output_filename: str = "trials_features.csv",
) -> pd.DataFrame:
    """Run full day-1 ECG/GSR feature extraction and merge with labels_train.csv."""
    data_root = resolve_data_root(data_dir)
    bdf_root = data_root / "PREPROCESSED"
    bdfs = sorted(bdf_root.glob("P*/P*_day-1_task-emotion-video_multimodal.bdf"))
    if not bdfs:
        raise FileNotFoundError(
            f"No day-1 emotion-video BDF files found under {bdf_root}."
        )

    resolved_markers = resolve_markers_path(data_root, markers_path)
    end_marker = load_end_marker_map(resolved_markers)
    labels = load_labels(data_root / "labels_train.csv")

    print(f"Data root: {data_root}")
    print(f"Found {len(bdfs)} day-1 emotion-video BDF file(s).")

    all_rows: list[dict] = []
    all_logs: list[dict] = []
    for idx, bdf_path in enumerate(bdfs, start=1):
        participant = bdf_path.parent.name
        try:
            rows, log_entries = process_bdf(bdf_path, end_marker)
            all_rows.extend(rows)
            all_logs.extend(log_entries)
            kept_n = len(rows)
            total_n = sum(1 for entry in log_entries if entry["start_marker"] is not None)
            print(f"[{idx}/{len(bdfs)}] {participant}: kept {kept_n}/{total_n} trials")
        except Exception as exc:  # noqa: BLE001
            print(
                f"[{idx}/{len(bdfs)}] {participant}: skipped due to error: {exc}",
                file=sys.stderr,
            )
            all_logs.append(
                {
                    "participant_id": participant,
                    "start_marker": None,
                    "status": f"error: {type(exc).__name__}",
                }
            )

    if not all_rows:
        raise RuntimeError(
            "No valid trials extracted across all BDFs; inspect quality log."
        )

    features_df = pd.DataFrame(all_rows)
    n_dup_trials = int(features_df.duplicated(MERGE_KEYS).sum())
    if n_dup_trials:
        print(
            f"Warning: {n_dup_trials} duplicate (participant_id, day, start_marker) rows in extracted trials.",
            file=sys.stderr,
        )

    merged = features_df.merge(
        labels,
        on=MERGE_KEYS,
        how="left",
        validate="many_to_one",
    )

    ordered_cols = [
        "participant_id",
        "day",
        "start_marker",
        "trial_order",
        "cohort",
        *ECG_COLS,
        *GSR_COLS,
        "rating_arousal",
        "expected_emotion_label",
        "self_reported_emotion_1",
    ]
    merged = merged[ordered_cols]

    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / output_filename
    merged.to_csv(out_path, index=False)

    log_df = pd.DataFrame(all_logs)
    print("\n--- Extraction Summary ---")
    print(f"Output CSV: {out_path}")
    print(f"Total trial intervals inspected: {int(log_df['start_marker'].notna().sum())}")
    print("Quality decisions:")
    for status, count in log_df["status"].value_counts().items():
        print(f"  {status}: {count}")

    n_participants = merged["participant_id"].nunique()
    n_rated = int(merged["rating_arousal"].notna().sum())
    n_matched = int(merged["cohort"].notna().sum())
    print(
        f"Retained trials: {len(merged)} across {n_participants} participant(s) "
        f"({n_matched} matched in labels_train.csv, {n_rated} with rating_arousal)."
    )
    print("\nFeature summary statistics:")
    print(merged[ECG_COLS + GSR_COLS + ["rating_arousal"]].describe().round(3).to_string())

    return merged


def resolve_out_dir(out_dir: Path | None = None) -> Path:
    """Locate the output directory (/out on HABS server, else ./out)."""
    if out_dir is not None:
        return out_dir.resolve()
    if Path("/out").is_dir():
        return Path("/out")
    return (SCRIPT_DIR / "out").resolve()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Extract HABS day-1 ECG & GSR trial features and merge with labels_train.csv."
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=None,
        help="Dataset root containing PREPROCESSED/ and labels_train.csv (defaults to /data or ./sample).",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=None,
        help="Directory where trials_features.csv will be saved (defaults to /out or ./out).",
    )
    parser.add_argument(
        "--markers-csv",
        type=Path,
        default=None,
        help="Optional path to markers.csv.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    data_root = resolve_data_root(args.data_dir)
    out_dir = resolve_out_dir(args.out_dir)
    process(
        data_dir=data_root,
        out_dir=out_dir,
        markers_path=args.markers_csv,
    )


if __name__ == "__main__":
    main()

'''import sys
from pathlib import Path

import numpy as np
import pandas as pd

#: The loader that comes with the notebook travels with your job, because
#: `habs submit` uploads this repository. It reads the .record_map beside a
#: recording, so it knows which of the 84 channels are electrodes and which
#: are ECG, respiration, skin conductance or gaze -- and it puts the 166 Hz
#: gaze samples on the same timeline as the 1 kHz signals.
sys.path.insert(0, str(Path(__file__).resolve().parent / "starting_notebooks"))
from bdf_loader import load_bdf  # noqa: E402

#: BDF headers do not agree on a unit. MNE wants volts.
TO_VOLTS = {"V": 1.0, "mV": 1e-3, "uV": 1e-6, "µV": 1e-6, "μV": 1e-6, "nV": 1e-9}

BAND = (8.0, 12.0)          # alpha
RECORDINGS = 3              # raise it once you know how long yours take


def alpha_power(bdf: Path) -> pd.DataFrame:
    """Absolute alpha power per electrode, in uV^2. Notebook section 6."""
    import mne
    from scipy.integrate import trapezoid

    raw, signals, channels = load_bdf(bdf)
    electrodes = channels.loc[channels.mne_type == "eeg", "bdf_label"].tolist()
    units = channels.set_index("bdf_label")["header_unit"].to_dict()
    rate = float(raw.info["sfreq"])

    volts = np.vstack([signals[ch].to_numpy() * TO_VOLTS[units[ch]] for ch in electrodes])
    eeg = mne.io.RawArray(volts, mne.create_info(electrodes, rate, "eeg"), verbose="ERROR")

    # A two-second window: long enough to resolve the alpha peak, short enough
    # that Welch averages over many of them.
    window = min(round(2 * rate), eeg.n_times)
    spectrum = eeg.compute_psd(method="welch", fmin=0.5, fmax=min(48.0, rate / 2),
                               n_fft=window, n_per_seg=window, n_overlap=window // 2,
                               verbose=False)
    psd, freqs = spectrum.get_data(return_freqs=True)
    psd = psd * 1e12                                   # V^2/Hz -> uV^2/Hz
    band = (freqs >= BAND[0]) & (freqs <= BAND[1])

    return pd.DataFrame({
        "channel": electrodes,
        "alpha_uV2": trapezoid(psd[:, band], x=freqs[band], axis=1),
        "seconds": eeg.n_times / rate,
    })


def process(data_dir: Path, out_dir: Path) -> None:
    """Read recordings from data_dir, write your results into out_dir.

    data_dir is the dataset root, read-only and identical for every team:
    data_dir/CURATED/P001/..., and on the platform also labels_train.csv,
    markers.csv and participants_train.csv. Anything you write into out_dir
    is kept.

    The same code runs against sample/, which has the same layout.
    """
    # Named rather than globbed over everything. The dataset is 351 GB: the
    # emotion-video recordings are 150-280 MB each, resting-state about 20.
    recordings = sorted(data_dir.glob("CURATED/P*/P*_task-resting-state_*.bdf"))
    print(f"{len(recordings)} resting-state recording(s) found; "
          f"using up to {RECORDINGS}")

    per_channel, summary = [], []
    for bdf in recordings[:RECORDINGS]:
        table = alpha_power(bdf)
        table.insert(0, "recording", bdf.stem)
        per_channel.append(table)

        strongest = table.loc[table.alpha_uV2.idxmax()]
        summary.append({
            "recording": bdf.stem,
            "participant": bdf.parent.name,
            "seconds": round(float(table.seconds.iloc[0]), 1),
            "electrodes": len(table),
            "alpha_uV2_mean": float(table.alpha_uV2.mean()),
            "strongest_channel": strongest.channel,
            "strongest_uV2": float(strongest.alpha_uV2),
        })
        print(f"  {bdf.stem}: {summary[-1]['alpha_uV2_mean']:.1f} uV^2 mean, "
              f"strongest {strongest.channel} at {strongest.alpha_uV2:.1f}")

    pd.DataFrame(summary).to_csv(out_dir / "alpha.tsv", sep="\t", index=False)
    pd.concat(per_channel).to_csv(out_dir / "alpha_by_channel.tsv", sep="\t", index=False)
    print(f"\nwrote alpha.tsv ({len(summary)} recordings) and alpha_by_channel.tsv")
'''