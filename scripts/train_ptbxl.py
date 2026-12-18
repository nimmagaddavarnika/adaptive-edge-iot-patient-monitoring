"""Train and evaluate the ECG model on REAL data (PTB-XL), single lead, patient-wise split.

Usage:
    python scripts/train_ptbxl.py                 # lead II at 100 Hz (main result)
    python scripts/train_ptbxl.py --compare       # also lead I/II x 100/50 Hz table

Split: PTB-XL's recommended stratified folds. Folds 1-8 train, 9 validation (model
selection), 10 test. A patient never appears in more than one fold, so the test score
measures performance on people the model has never seen.

Outputs: models/ecg_model_ptbxl_<lead>_<fs>hz.joblib and reports/ptbxl/ (metrics, charts, RESULTS.md).
"""

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import joblib  # noqa: E402
import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier  # noqa: E402
from sklearn.metrics import (ConfusionMatrixDisplay, balanced_accuracy_score,  # noqa: E402
                             classification_report, confusion_matrix, roc_auc_score, roc_curve)

from rpm.ecg_features import FEATURE_LABELS, FEATURE_NAMES  # noqa: E402
from rpm.ptbxl import CLASSES, PTBXL_DIR, build_features  # noqa: E402

REPORT_DIR = ROOT / "reports" / "ptbxl"


def split(df):
    df = df[df["usable"]]
    tr, va, te = df[df.strat_fold <= 8], df[df.strat_fold == 9], df[df.strat_fold == 10]
    return [(d[FEATURE_NAMES], d["label"].astype(int)) for d in (tr, va, te)] + [te]


def candidates():
    return {
        "Random Forest": RandomForestClassifier(n_estimators=400, min_samples_leaf=2, class_weight="balanced",
                                                n_jobs=-1, random_state=0),
        "Gradient Boosting": HistGradientBoostingClassifier(max_iter=400, learning_rate=0.05,
                                                            class_weight="balanced", random_state=0),
    }


def binary_stats(y_true_bin, score, threshold=0.5):
    pred = score >= threshold
    tp, fn = np.sum(pred & y_true_bin), np.sum(~pred & y_true_bin)
    tn, fp = np.sum(~pred & ~y_true_bin), np.sum(pred & ~y_true_bin)
    return {"auc": roc_auc_score(y_true_bin, score), "sensitivity": tp / (tp + fn), "specificity": tn / (tn + fp)}


def evaluate(model, X, y):
    proba = model.predict_proba(X)
    pred = proba.argmax(1)
    yb = y.values
    mi_vs_norm = np.isin(yb, [0, 1])
    abnormal = 1 - proba[:, 0]
    return proba, pred, {
        "accuracy": float(np.mean(pred == yb)),
        "balanced_accuracy": float(balanced_accuracy_score(yb, pred)),
        "macro_auc": float(roc_auc_score(yb, proba, multi_class="ovr", average="macro")),
        "per_class_auc": {CLASSES[k]: float(roc_auc_score(yb == k, proba[:, k])) for k in range(len(CLASSES))},
        "mi_vs_normal": {k: float(v) for k, v in binary_stats(
            yb[mi_vs_norm] == 1, proba[mi_vs_norm, 1] / (proba[mi_vs_norm, 0] + proba[mi_vs_norm, 1])).items()},
        "abnormal_vs_normal": {k: float(v) for k, v in binary_stats(yb != 0, abnormal).items()},
        "report": classification_report(yb, pred, target_names=CLASSES, output_dict=True, zero_division=0),
    }


def run(lead, fs, verbose=True):
    df = build_features(lead, fs)
    (Xtr, ytr), (Xva, yva), (Xte, yte), test_df = split(df)
    scores = {}
    for name, model in candidates().items():
        model.fit(Xtr, ytr)
        scores[name] = (roc_auc_score(yva, model.predict_proba(Xva), multi_class="ovr"), model)
        if verbose:
            print(f"  validation macro-AUC  {name:18s} {scores[name][0]:.3f}")
    best_name = max(scores, key=lambda k: scores[k][0])
    best = scores[best_name][1]
    proba, pred, metrics = evaluate(best, Xte, yte)
    metrics.update(model=best_name, lead=lead, fs=fs, n_train=len(Xtr), n_val=len(Xva), n_test=len(Xte),
                   usable_fraction=float(df["usable"].mean()),
                   class_counts={CLASSES[k]: int(v) for k, v in df[df.usable]["label"].value_counts().sort_index().items()})
    # MI sensitivity by infarct location: a single lead cannot see every wall of the heart.
    mi = test_df.assign(pred=pred)[yte.values == 1]
    metrics["mi_detected_by_location"] = {
        loc: float(np.mean(g["pred"] != 0)) for loc, g in mi.groupby(mi["mi_location"].fillna("unspecified"))}
    return best, metrics, (Xtr, Xte, yte, proba, pred)


def save_charts(model, metrics, Xtr, Xte, yte, proba, pred):
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    short = ["Normal", "Heart attack\n(MI)", "Ischemia /\nST-T", "Arrhythmia\n(AF)"]

    fig, ax = plt.subplots(figsize=(6.5, 5.5))
    ConfusionMatrixDisplay(confusion_matrix(yte, pred, normalize="true"), display_labels=short).plot(
        ax=ax, cmap="Blues", values_format=".0%", colorbar=False)
    ax.set_title("Confusion matrix (test patients, row-normalised)")
    fig.tight_layout(); fig.savefig(REPORT_DIR / "confusion_matrix.png", dpi=150); plt.close(fig)

    fig, ax = plt.subplots(figsize=(6, 5.5))
    for k, name in enumerate(short):
        fpr, tpr, _ = roc_curve(yte == k, proba[:, k])
        ax.plot(fpr, tpr, label=f"{name.replace(chr(10), ' ')}  AUC={metrics['per_class_auc'][CLASSES[k]]:.2f}")
    ax.plot([0, 1], [0, 1], "k--", lw=0.8)
    ax.set_xlabel("False positive rate (1 - specificity)"); ax.set_ylabel("True positive rate (sensitivity)")
    ax.set_title("ROC curves, one class vs rest"); ax.legend(loc="lower right", fontsize=8)
    fig.tight_layout(); fig.savefig(REPORT_DIR / "roc_curves.png", dpi=150); plt.close(fig)

    import shap
    sample = Xte.sample(min(400, len(Xte)), random_state=0)
    sv = shap.TreeExplainer(model).shap_values(sample)
    sv_mi = sv[1] if isinstance(sv, list) else sv[:, :, 1]
    imp = pd.Series(np.abs(sv_mi).mean(0), index=[FEATURE_LABELS[f] for f in FEATURE_NAMES]).sort_values()
    fig, ax = plt.subplots(figsize=(6.5, 5))
    imp.plot.barh(ax=ax, color="#c62828")
    ax.set_title("What the model looks at to flag a heart attack\n(mean |SHAP| for the MI class)")
    ax.set_xlabel("average impact on MI probability")
    fig.tight_layout(); fig.savefig(REPORT_DIR / "shap_mi_importance.png", dpi=150); plt.close(fig)
    return imp.sort_values(ascending=False)


def _md_table(df):
    head = "| " + " | ".join(df.columns) + " |\n|" + "---|" * len(df.columns)
    return head + "".join("\n| " + " | ".join(str(v) for v in row) + " |" for row in df.values)


def write_results_md(m, shap_rank, comparison):
    r = m["report"]
    lines = [
        "# PTB-XL results — single-lead ECG model",
        "",
        f"Lead **{m['lead']}** at **{m['fs']} Hz**, model: **{m['model']}**. "
        f"Train {m['n_train']} / validation {m['n_val']} / test {m['n_test']} recordings "
        "(patient-wise PTB-XL folds 1-8 / 9 / 10).",
        "",
        "## Headline numbers (test patients never seen in training)",
        "",
        "| Task | AUC | Sensitivity | Specificity |",
        "|---|---|---|---|",
        f"| Heart attack (MI) vs normal | {m['mi_vs_normal']['auc']:.3f} | {m['mi_vs_normal']['sensitivity']:.1%} "
        f"| {m['mi_vs_normal']['specificity']:.1%} |",
        f"| Any abnormality vs normal | {m['abnormal_vs_normal']['auc']:.3f} | "
        f"{m['abnormal_vs_normal']['sensitivity']:.1%} | {m['abnormal_vs_normal']['specificity']:.1%} |",
        "",
        f"4-class accuracy **{m['accuracy']:.1%}**, balanced accuracy **{m['balanced_accuracy']:.1%}**, "
        f"macro AUC **{m['macro_auc']:.3f}**.",
        "",
        "| Class | Precision | Recall | F1 | AUC | Test n |",
        "|---|---|---|---|---|---|",
    ]
    for c in CLASSES:
        lines.append(f"| {c} | {r[c]['precision']:.2f} | {r[c]['recall']:.2f} | {r[c]['f1-score']:.2f} | "
                     f"{m['per_class_auc'][c]:.3f} | {int(r[c]['support'])} |")
    lines += ["", "## Heart attacks caught, by location of the damage", "",
              "| Infarct location | Flagged as abnormal |", "|---|---|"]
    lines += [f"| {k} | {v:.0%} |" for k, v in m["mi_detected_by_location"].items()]
    lines += ["", "## What drives the heart-attack prediction (SHAP)", ""]
    lines += [f"{i + 1}. {name}" for i, name in enumerate(shap_rank.index[:6])]
    if comparison is not None:
        lines += ["", "## Lead and sampling-rate comparison", "", _md_table(comparison)]
    lines += ["", "![Confusion matrix](confusion_matrix.png)", "![ROC](roc_curves.png)",
              "![SHAP](shap_mi_importance.png)"]
    (REPORT_DIR / "RESULTS.md").write_text("\n".join(lines) + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lead", default="II")
    ap.add_argument("--fs", type=int, default=100, choices=[100, 50])
    ap.add_argument("--compare", action="store_true")
    ap.add_argument("--no-report", action="store_true", help="only save the model, keep reports/ as is")
    args = ap.parse_args()
    if not PTBXL_DIR.exists():
        sys.exit(f"PTB-XL not found at {PTBXL_DIR}. See README for the download link.")

    print(f"Extracting features from PTB-XL (lead {args.lead}, {args.fs} Hz) — first run takes a few minutes...")
    model, m, (Xtr, Xte, yte, proba, pred) = run(args.lead, args.fs)

    comparison = None
    if args.compare:
        rows = []
        for lead in ["I", "II"]:
            for fs in [100, 50]:
                print(f"Comparison run: lead {lead}, {fs} Hz")
                _, mm, _ = run(lead, fs, verbose=False)
                rows.append({"Lead": lead, "Hz": fs, "MI vs normal AUC": round(mm["mi_vs_normal"]["auc"], 3),
                             "MI sensitivity": f"{mm['mi_vs_normal']['sensitivity']:.1%}",
                             "MI specificity": f"{mm['mi_vs_normal']['specificity']:.1%}",
                             "4-class macro AUC": round(mm["macro_auc"], 3)})
        comparison = pd.DataFrame(rows)
        print(comparison.to_string(index=False))

    if not args.no_report:
        shap_rank = save_charts(model, m, Xtr, Xte, yte, proba, pred)
        (REPORT_DIR / "metrics.json").write_text(json.dumps(m, indent=2))
        write_results_md(m, shap_rank, comparison)
    model_out = ROOT / "models" / f"ecg_model_ptbxl_{args.lead}_{args.fs}hz.joblib"
    joblib.dump({"model": model, "features": FEATURE_NAMES, "classes": CLASSES, "metrics": m,
                 "background": Xtr.sample(min(400, len(Xtr)), random_state=0),
                 "data_note": "Trained on PTB-XL (real, cardiologist-labelled ECGs), single lead."}, model_out, compress=3)

    print("\n" + "=" * 64)
    print(f"TEST RESULTS  (lead {m['lead']}, {m['fs']} Hz, {m['model']}, {m['n_test']} unseen-patient ECGs)")
    print("=" * 64)
    print(f"Heart attack vs normal : AUC {m['mi_vs_normal']['auc']:.3f}  "
          f"sensitivity {m['mi_vs_normal']['sensitivity']:.1%}  specificity {m['mi_vs_normal']['specificity']:.1%}")
    print(f"Abnormal vs normal     : AUC {m['abnormal_vs_normal']['auc']:.3f}  "
          f"sensitivity {m['abnormal_vs_normal']['sensitivity']:.1%}  "
          f"specificity {m['abnormal_vs_normal']['specificity']:.1%}")
    print(f"4-class accuracy {m['accuracy']:.1%}   balanced accuracy {m['balanced_accuracy']:.1%}   "
          f"macro AUC {m['macro_auc']:.3f}")
    print("Per-class AUC:", {k: round(v, 3) for k, v in m["per_class_auc"].items()})
    print("MI flagged by location:", {k: f"{v:.0%}" for k, v in m["mi_detected_by_location"].items()})
    if not args.no_report:
        print(f"\nReport: {REPORT_DIR / 'RESULTS.md'}")
    print(f"Model:  {model_out}")


if __name__ == "__main__":
    main()
