# PTB-XL results — single-lead ECG model

Lead **II** at **100 Hz**, model: **Random Forest**. Train 14713 / validation 1832 / test 1838 recordings (patient-wise PTB-XL folds 1-8 / 9 / 10).

## Headline numbers (test patients never seen in training)

| Task | AUC | Sensitivity | Specificity |
|---|---|---|---|
| Heart attack (MI) vs normal | 0.894 | 73.9% | 88.6% |
| Any abnormality vs normal | 0.891 | 85.4% | 72.7% |

4-class accuracy **68.1%**, balanced accuracy **64.8%**, macro AUC **0.866**.

| Class | Precision | Recall | F1 | AUC | Test n |
|---|---|---|---|---|---|
| NORMAL | 0.79 | 0.83 | 0.81 | 0.891 | 907 |
| HEART ATTACK (MI) | 0.63 | 0.51 | 0.56 | 0.799 | 529 |
| ISCHEMIA / ST-T CHANGE | 0.52 | 0.53 | 0.52 | 0.818 | 330 |
| ARRHYTHMIA (AF/FLUTTER) | 0.44 | 0.72 | 0.55 | 0.955 | 72 |

## Heart attacks caught, by location of the damage

| Infarct location | Flagged as abnormal |
|---|---|
| anterior | 77% |
| inferior | 76% |
| lateral/posterior | 77% |

## What drives the heart-attack prediction (SHAP)

1. Q-wave depth
2. T-wave height (neg = inverted)
3. P-wave height
4. ST slope
5. QRS width (ms)
6. HRV – SDNN (ms)

## Lead and sampling-rate comparison

| Lead | Hz | MI vs normal AUC | MI sensitivity | MI specificity | 4-class macro AUC |
|---|---|---|---|---|---|
| I | 100 | 0.878 | 69.0% | 90.3% | 0.851 |
| I | 50 | 0.881 | 70.5% | 91.1% | 0.852 |
| II | 100 | 0.894 | 73.9% | 88.6% | 0.866 |
| II | 50 | 0.883 | 72.7% | 88.1% | 0.862 |

![Confusion matrix](confusion_matrix.png)
![ROC](roc_curves.png)
![SHAP](shap_mi_importance.png)
