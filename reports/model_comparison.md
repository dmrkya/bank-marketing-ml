# Model Comparison

## Evaluation setup

- The data is split chronologically into train, validation, and test segments.
- Models are trained on past rows and evaluated on later rows.
- The positive class is `yes`.
- The provisional threshold criterion is: achieve recall of at least 0.50, then maximize precision.
- The final 15% test segment was inspected during development. Its results are exploratory and must not be used to tune model settings.

## Single validation split

| Model | `pdays` representation | AP | ROC-AUC | Selected threshold | Precision | Recall |
|---|---|---:|---:|---:|---:|---:|
| Logistic Regression, unweighted | Raw | 0.171 | 0.628 | 0.20 | 0.156 | 0.523 |
| Logistic Regression, balanced | Raw | 0.154 | 0.613 | 0.79 | 0.139 | 0.565 |
| Decision Tree | Raw | 0.144 | 0.593 | 0.14 | 0.144 | 0.605 |
| Random Forest | Raw | 0.123 | 0.533 | 0.22 | 0.115 | 0.518 |
| Logistic Regression, unweighted | Engineered | 0.164 | 0.609 | 0.19 | 0.130 | 0.594 |

The engineered `pdays` representation consists of `previously_contacted` and `days_since_previous_contact`.

## Expanding-window validation

Three forward-moving validation windows were evaluated using the first 85% of rows. The last 15% was excluded from these folds.

| `pdays` representation | Fold | Validation `yes` rate | AP | ROC-AUC |
|---|---:|---:|---:|---:|
| Engineered | 1 | 0.083 | 0.059 | 0.292 |
| Engineered | 2 | 0.156 | 0.222 | 0.592 |
| Engineered | 3 | 0.070 | 0.101 | 0.586 |
| **Engineered mean** |  |  | **0.127** | **0.490** |
| Raw | 1 | 0.083 | 0.058 | 0.292 |
| Raw | 2 | 0.156 | 0.238 | 0.626 |
| Raw | 3 | 0.070 | 0.110 | 0.586 |
| **Raw mean** |  |  | **0.136** | **0.501** |

The raw `pdays` version is slightly higher on the three-fold mean metrics. The difference is small, and both versions vary considerably by time period. Fold 1 has ROC-AUC below 0.50 for both versions.

### Fixed-threshold results by forward window

The thresholds below were selected on the original validation split and then held fixed across the forward windows. They were not retuned per fold.

| `pdays` representation | Fold | Threshold | Precision | Recall | FP | TP |
|---|---:|---:|---:|---:|---:|---:|
| Raw | 1 | 0.20 | 0.000 | 0.000 | 0 | 0 |
| Raw | 2 | 0.20 | 0.178 | 0.835 | 2,104 | 457 |
| Raw | 3 | 0.20 | 0.117 | 0.114 | 212 | 28 |
| Engineered | 1 | 0.19 | 0.000 | 0.000 | 0 | 0 |
| Engineered | 2 | 0.19 | 0.172 | 0.788 | 2,079 | 431 |
| Engineered | 3 | 0.19 | 0.100 | 0.127 | 278 | 31 |

The raw representation is slightly ahead on mean AP and ROC-AUC, while neither version meets the recall target consistently across all three periods. Fold 2 is the strongest window, but its high false-positive count and the weaker results in folds 1 and 3 show that performance is time-dependent.


## Exploratory test results

The test segment has a positive-class rate of 0.385, substantially higher than the validation segment. The logistic regression test runs produced:

| Feature version | Threshold used | Test AP | Test ROC-AUC |
|---|---:|---:|---:|
| Raw `pdays` | 0.20 | 0.361 | 0.458 |
| Engineered `pdays` | 0.20 | 0.377 | 0.471 |

The engineered-feature validation threshold was 0.19, while the exploratory test run used 0.20. These test results are retained as historical observations, not as a basis for further tuning.

## Current interpretation

- The unweighted logistic regression with raw `pdays` leads under the provisional validation threshold criterion.
- The raw `pdays` representation has a small advantage in the expanding-window mean, but neither representation is stable across periods.
- The large changes in target and feature distributions across chronological segments limit future-period generalization.
- No model is considered ready for real campaign use based on these results.

## Class Weighting Comparison

Both logistic regression models used the same raw-pdays features
and chronological expanding-window folds.

| Metric | Unweighted | Class-weighted |
|---|---:|---:|
| Mean AP | 0.136 | 0.132 |
| Mean ROC-AUC | 0.501 | 0.502 |
| Selected threshold | 0.20 | 0.79 |

### Decision

The unweighted logistic regression is retained as the baseline
because it achieved slightly higher mean AP and uses a simpler
training configuration.

Both models showed unstable performance across time windows.
Mean ROC-AUC was close to the random baseline of 0.500.

Threshold-based results are diagnostic because the threshold
selection period overlaps with some validation folds.

Class weighting did not provide a clear overall improvement.

## Model Limitations

### Temporal Distribution Shift

The positive-class rate increased from 5.57% in training
to 10.65% in validation and 38.45% in the test split.

Customer characteristics and economic indicators also
varied across the chronological splits. These changes may
reduce the model's ability to generalize to future periods.

The dataset does not provide full timestamps. Original row
order is used as an approximation of chronological order.

### Inconsistent Performance Across Time Windows

The unweighted logistic regression achieved a mean
ROC-AUC of 0.501 and a mean Average Precision of 0.136
across expanding-window folds.

Performance varied substantially between folds.
At the selected threshold of 0.20, recall ranged
from 0.000 to 0.835.

Threshold-based fold results are diagnostic because
the threshold selection period overlaps with some
validation folds.

### Practical Use

The model demonstrates a reproducible classification
workflow. Its observed temporal performance does not
support reliable deployment for real campaign decisions
without further validation on independent future data.

### Data and Pre-Campaign Assumptions

The feature audit found no excluded columns in the model's
feature list.

The model excludes current campaign contact information,
including call duration and contact count. Previous campaign
history is used as available historical information.

Economic indicators are assumed to be available at prediction
time. A real deployment would require checking their publication
dates to prevent future information from entering predictions.

The dataset contains unknown categories and duplicate rows.
Without customer identifiers, identical rows cannot reliably
be attributed to the same customer.

The data comes from historical phone campaigns at a Portuguese
bank. Results may not generalize to other banks or populations.