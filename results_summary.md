# Results Summary

## Dataset
- **Name:** Protein Data
- **Source page:** https://archive.ics.uci.edu/dataset/154/protein+data
- **DOI:** https://doi.org/10.24432/C5N88K
- **Download archive:** https://archive.ics.uci.edu/ml/machine-learning-databases/protein/protein.zip
- **Samples:** 21617
- **Features:** 130
- **Classes:** 3
- **Class distribution:**
- _: 11786 (54.52%)
- e: 4381 (20.27%)
- h: 5450 (25.21%)

## Experimental Settings
- Random Forest: n_estimators=100, max_depth=15, min_samples_split=5, random_state=42
- Linear SVM: Pipeline(StandardScaler -> SVC(kernel='linear', C=1.0, probability=True, random_state=42))
- Gaussian Naive Bayes: default parameters
- Calibration bins: 10 (top-label confidence reliability diagram)
- Split: stratified train/test with test_size=0.30 and random_state=42
- Cross-validation: StratifiedKFold(n_splits=5, shuffle=True, random_state=42) on training split only

## Test Set Metrics
| model | accuracy | macro_precision | macro_recall | macro_f1 | ece |
| --- | --- | --- | --- | --- | --- |
| Random Forest | 0.5591 | 0.5639 | 0.3615 | 0.3000 | 0.0681 |
| Linear SVM | 0.5981 | 0.5401 | 0.4830 | 0.4922 | 0.0104 |
| Gaussian Naive Bayes | 0.3714 | 0.5258 | 0.4597 | 0.3553 | 0.5852 |

## Cross-Validation Stability (Train Split Only; mean +/- std)
| model | accuracy | macro_precision | macro_recall | macro_f1 |
| --- | --- | --- | --- | --- |
| Random Forest | 0.5642 +/- 0.0031 | 0.6061 +/- 0.0369 | 0.3678 +/- 0.0044 | 0.3107 +/- 0.0082 |
| Linear SVM | 0.6030 +/- 0.0051 | 0.5437 +/- 0.0104 | 0.4862 +/- 0.0054 | 0.4951 +/- 0.0065 |
| Gaussian Naive Bayes | 0.3633 +/- 0.0038 | 0.5090 +/- 0.0075 | 0.4517 +/- 0.0165 | 0.3456 +/- 0.0091 |

## Key Findings
- On this dataset, **Linear SVM** achieved the highest test accuracy (0.5981).
- Macro-averaged F1 was highest for **Linear SVM** (0.4922).
- The lowest expected calibration error was observed for **Linear SVM** (ECE=0.0104).
- Cross-validation was stable overall (accuracy std: 0.0031 to 0.0051; macro-F1 std: 0.0065 to 0.0091).
- This benchmark is intended as a classical-model baseline on a public dataset, not as a state-of-the-art protein structure prediction system.

## Outputs
- Generated figures, CSVs, and LaTeX tables: `results/`
