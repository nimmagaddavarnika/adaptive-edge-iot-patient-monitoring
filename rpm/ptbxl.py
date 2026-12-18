"""PTB-XL: 21,799 real 10-second 12-lead ECGs from 18,869 patients, labelled by cardiologists.

Wagner et al., "PTB-XL, a large publicly available electrocardiography dataset",
Scientific Data 7, 154 (2020). https://physionet.org/content/ptb-xl/1.0.3/

We keep ONE lead (what a single-lead wearable sees), convert it to the device's ADC
scale, optionally down-sample it to the device's sampling rate, and extract exactly the
features the live device computes.
"""

import ast
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy.signal import decimate

from .config import DATA_DIR
from .ecg_features import FEATURE_NAMES, ecg_feature_vector, mv_to_adc

PTBXL_DIR = DATA_DIR / "ptb-xl-a-large-publicly-available-electrocardiography-dataset-1.0.3"

CLASSES = ["NORMAL", "HEART ATTACK (MI)", "ISCHEMIA / ST-T CHANGE", "ARRHYTHMIA (AF/FLUTTER)"]
ARRHYTHMIA_CODES = {"AFIB", "AFLT"}


def load_labels(root: Path = PTBXL_DIR) -> pd.DataFrame:
    db = pd.read_csv(root / "ptbxl_database.csv", index_col="ecg_id")
    db["scp_codes"] = db["scp_codes"].apply(ast.literal_eval)
    scp = pd.read_csv(root / "scp_statements.csv", index_col=0)
    diag_class = scp[scp["diagnostic"] == 1]["diagnostic_class"].to_dict()

    def label(codes: dict):
        supers = {diag_class[c] for c in codes if c in diag_class}
        if "MI" in supers:
            return 1
        if ARRHYTHMIA_CODES & set(codes):
            return 3
        if "STTC" in supers:
            return 2
        if supers == {"NORM"}:
            return 0
        return -1  # conduction / hypertrophy only, or unlabelled: not part of this study

    db["label"] = db["scp_codes"].apply(label)
    db["mi_location"] = db["scp_codes"].apply(
        lambda c: next((k for k in c if k in {"IMI", "ILMI", "IPLMI", "IPMI", "INJIN", "INJIL"}), None) and "inferior"
        or next((k for k in c if k in {"AMI", "ASMI", "ALMI", "INJAS", "INJAL", "INJLA"}), None) and "anterior"
        or next((k for k in c if k in {"LMI", "PMI"}), None) and "lateral/posterior" or None)
    return db[db["label"] >= 0]


def _features_for(root: Path, filename: str, lead: str, fs: int):
    import wfdb
    signal, fields = wfdb.rdsamp(str(root / filename), channel_names=[lead])
    x = signal[:, 0]
    src_fs = fields["fs"]
    if fs < src_fs:
        x = decimate(x, int(src_fs // fs), zero_phase=True)
    x = np.nan_to_num(x)
    times = np.arange(len(x)) * 1000.0 / fs
    return ecg_feature_vector(times, mv_to_adc(x))


def build_features(lead: str = "II", fs: int = 100, root: Path = PTBXL_DIR,
                   n_jobs: int = -1, cache: bool = True) -> pd.DataFrame:
    cache_path = DATA_DIR / f"ptbxl_features_{lead}_{fs}hz.csv"
    if cache and cache_path.exists():
        return pd.read_csv(cache_path, index_col="ecg_id")
    db = load_labels(root)
    rows = Parallel(n_jobs=n_jobs, batch_size=64)(
        delayed(_features_for)(root, fn, lead, fs) for fn in db["filename_lr"])
    feats = pd.DataFrame([r if r else {k: np.nan for k in FEATURE_NAMES} for r in rows], index=db.index)
    out = feats.join(db[["label", "strat_fold", "patient_id", "age", "sex", "mi_location"]])
    out["usable"] = feats.notna().all(axis=1)
    if cache:
        out.to_csv(cache_path)
    return out
