# Results Summary

## Dataset
- **Name:** UCI Protein Secondary Structure Data
- **Source:** https://archive.ics.uci.edu/ml/machine-learning-databases/protein/protein.zip
- **Samples:** 21617
- **Features:** 130
- **Classes:** 3
- **Class distribution:**
- _: 11786 (54.52%)
- e: 4381 (20.27%)
- h: 5450 (25.21%)

## Experimental Settings
- Random Forest: n_estimators=100, max_depth=15, min_samples_split=5, random_state=42
- Linear SVM: Pipeline(StandardScaler → SVC(kernel='linear', C=1.0, probability=True, random_state=42))
- Gaussian Naive Bayes: GaussianNB() (default parameters)
- Calibration bins: 10 (top-label confidence reliability diagram); ECE computed with 10 bins
- Split: stratified train/test with test_size=0.30 and random_state=42
- Cross-validation: StratifiedKFold(n_splits=5, shuffle=True, random_state=42) on training split only

## Test Set Metrics
| model                |   accuracy |   macro_precision |   macro_recall |   macro_f1 |       ece |
|:---------------------|-----------:|------------------:|---------------:|-----------:|----------:|
| Random Forest        |   0.55905  |          0.563854 |       0.361514 |   0.300006 | 0.0680516 |
| Linear SVM           |   0.598366 |          0.54087  |       0.483446 |   0.492682 | 0.0103103 |
| Gaussian Naive Bayes |   0.371415 |          0.525769 |       0.459704 |   0.355308 | 0.585165  |

## Cross-Validation Stability (Train Split Only; mean ± std)
| model                | accuracy        | macro_precision   | macro_recall    | macro_f1        |
|:---------------------|:----------------|:------------------|:----------------|:----------------|
| Random Forest        | 0.5643 ± 0.0029 | 0.6076 ± 0.0342   | 0.3679 ± 0.0043 | 0.3109 ± 0.0082 |
| Linear SVM           | 0.6029 ± 0.0052 | 0.5436 ± 0.0106   | 0.4862 ± 0.0055 | 0.4951 ± 0.0065 |
| Gaussian Naive Bayes | 0.3633 ± 0.0038 | 0.5090 ± 0.0075   | 0.4517 ± 0.0165 | 0.3456 ± 0.0091 |

## Key Findings (Conservative)
- On this dataset, **Linear SVM** achieved the highest test accuracy (0.5984) among the evaluated classical models.
- Macro-averaged F1 was highest for **Linear SVM** (0.4927), indicating the strongest overall balance of precision and recall across classes.
- Calibration (top-label reliability) varied across models; the lowest ECE was observed for **Linear SVM** (ECE=0.0103).
- Across 5-fold stratified cross-validation on the training split, performance was generally stable (accuracy std range: 0.0029–0.0052; macro-F1 std range: 0.0065–0.0091).
- This study is a methodological benchmark of classical supervised classifiers on a public dataset; results should be interpreted as dataset-specific and not as state-of-the-art protein structure prediction.

## Outputs (for paper)
- Figures and CSVs: `results/`
- Paper-ready copies + LaTeX tables: `paper_assets/`
