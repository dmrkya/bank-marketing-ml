# Bank Marketing ML

An educational machine learning project for predicting term deposit
subscriptions using historical bank marketing data.

The project includes data preparation, chronological model evaluation,
CSV predictions, and a Streamlit interface.

## Selected Model

The project uses an unweighted Logistic Regression model with
raw `pdays` as an input feature.

Class-weighted Logistic Regression was evaluated using the same
chronological folds. The unweighted model achieved slightly higher
mean Average Precision, while both models had similar mean ROC-AUC.

The decision threshold was selected on validation data by maximizing
precision subject to a minimum recall of 0.50. The selected threshold
was 0.20.

Temporal performance was unstable. The model is intended as an
educational prototype and requires further validation before real
campaign use.

See `reports/model_comparison.md` for the evaluation results.

## Installation

### 1. Create a virtual environment

Run the following commands from the project root.

macOS and Linux

```bash
python3 -m venv .venv
source .venv/bin/activate
```

Windows PowerShell

```powershell
py -m venv .venv
.venv\Scripts\Activate.ps1
```

### 2. Install dependencies

```bash
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

### 3. Download the dataset

Download `bank-additional-full.csv` from the
[UCI Bank Marketing dataset](https://archive.ics.uci.edu/dataset/222/bank+marketing).

Place the file in the following location.

```text
data/
└── raw/
    └── bank-additional-full.csv
```

### 4. Train the model

```bash
python src/train_model.py
```

The training script fits the model using the training split,
selects a decision threshold using the validation split,
and saves the trained pipeline to the following location.

```text
models/bank_marketing_logistic.joblib
```

## CSV Prediction

Create or prepare `data/new_customers.csv` with the required
customer features.

Run the prediction script from the project root.

```bash
python src/predict.py
```

The predictions are saved to `data/predictions.csv`.

The output includes the subscription probability, decision
threshold, and predicted class for each customer.

## Streamlit Interface

After training the model, launch the interactive interface.

```bash
python -m streamlit run src/app.py
```

Open the local URL displayed in the terminal.

The interface allows users to enter customer information
and view the estimated subscription probability and
threshold-based prediction.

## Automated Tests

Install the development dependencies.

```bash
python -m pip install -r requirements-dev.txt
```

Run the test suite from the project root.

```bash
python -m pytest -q
```

## Important Note

This project is intended for educational purposes.
Historical data distributions vary substantially across
time periods, and the model requires further validation
before use in real marketing decisions.

## Dataset License and Attribution

This project uses the Bank Marketing dataset from the
UCI Machine Learning Repository.

- **Authors** — S. Moro, P. Rita, and P. Cortez (2014)
- **Source** — [UCI Bank Marketing](https://archive.ics.uci.edu/dataset/222/bank+marketing)
- **DOI** — [10.24432/C5K306](https://doi.org/10.24432/C5K306)
- **License** — [Creative Commons Attribution 4.0 International](https://creativecommons.org/licenses/by/4.0/)

The project applies preprocessing and feature engineering
to the original dataset. The raw dataset is downloaded
separately and is not included in this repository.

## Project License

The project code is licensed under the MIT License.
See [LICENSE.md](LICENSE.md) for details.

The Bank Marketing dataset is separately licensed under
CC BY 4.0. See the dataset attribution section above.