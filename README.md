# Hospital Readmission Prediction

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/ravitejakummera777-alt/hospital-readmission-prediction/blob/main/Hospital_readmission.ipynb)

Machine learning models that estimate whether a diabetic patient will be readmitted to hospital **within 30 days of discharge**, using data recorded during the hospital stay.

## Objective

Early readmissions are costly and can signal gaps in care. The project frames the problem as binary classification:

- **1**: readmitted in under 30 days (`readmitted == "<30"`)
- **0**: readmitted after 30 days, or no recorded readmission

Only 11.16% of encounters are positive, so accuracy alone is misleading. ROC-AUC and the recall, precision and F1 of the readmitted class matter more.

## Dataset

[Diabetes 130-US Hospitals for Years 1999-2008](https://archive.ics.uci.edu/dataset/296/diabetes+130-us+hospitals+for+years+1999-2008), UCI Machine Learning Repository.

| Property | Value |
|---|---|
| Encounters | 101,766 |
| Unique patients | 71,518 (16,773 with more than one encounter) |
| Columns | 50 |
| Positive class | 11,357 (11.16%) |

The data covers demographics, admission and discharge details, diagnoses, prior visits and diabetes medications. **It is not included in this repository.** See [How to run](#how-to-run).

## Methodology

1. **Exploration**: class balance, missing values, correlations, distributions and readmission rate by category.
2. **Cleaning**: replaced `?` with missing values; dropped `weight`, `max_glu_serum`, `A1Cresult` and `medical_specialty` (49-97% missing); converted `payer_code` to a missing-value flag; filled missing `race` and diagnosis codes with `Unknown`; dropped the ID columns.
3. **Splitting**: stratified 80/20 train/test split (81,412 / 20,354). The training set was split 80/20 again for validation (65,129 / 16,283).
4. **Preprocessing**: `OneHotEncoder` for categorical features and `StandardScaler` for numerical ones, fitted on training data only.
5. **Imbalance handling**: class weights (`class_weight='balanced'`, `scale_pos_weight`).
6. **Tuning**: `RandomizedSearchCV` with 10 candidates, 3-fold cross-validation and ROC-AUC scoring, followed by threshold and class-weight comparisons on the validation set.
7. **Feature engineering experiment**: grouped ICD-9 diagnosis codes, medication counts, medication changes and total prior visits.

## Algorithms

- Logistic Regression (balanced class weights)
- Random Forest (200 trees, balanced class weights)
- XGBoost: baseline, tuned, engineered-feature and recall-oriented variants

Best parameters from the search: `n_estimators=300`, `max_depth=5`, `learning_rate=0.03`, `subsample=0.8`, `colsample_bytree=0.6`, `min_child_weight=3`.

## Results

All figures come from the outputs saved in the notebook. Precision, recall and F1 are for the readmitted class at a 0.50 threshold.

### Test set (20,354 encounters)

| Model | ROC-AUC | Precision | Recall | F1 | Accuracy |
|---|---|---|---|---|---|
| Logistic Regression | 0.671 | 0.181 | 0.575 | 0.275 | 0.662 |
| Random Forest | 0.675 | 0.688 | 0.005 | 0.010 | 0.889 |
| XGBoost (baseline) | **0.688** | 0.186 | 0.606 | **0.285** | 0.661 |
| XGBoost (tuned) | 0.687 | 0.185 | 0.604 | 0.283 | 0.659 |
| XGBoost (recall-oriented, `scale_pos_weight=10`) | 0.686 | 0.160 | **0.745** | 0.264 | 0.535 |

### Validation set (16,283 encounters)

| Model | ROC-AUC | Precision | Recall | F1 |
|---|---|---|---|---|
| XGBoost (depth 4) | 0.679 | 0.186 | 0.581 | 0.282 |
| XGBoost (tuned) | 0.678 | 0.185 | 0.570 | 0.279 |
| XGBoost (engineered features) | 0.675 | 0.182 | 0.552 | 0.273 |

The best cross-validated ROC-AUC during the search was 0.673.

### What the results show

- The notebook's final model is the recall-oriented XGBoost. It catches 1,693 of 2,271 early readmissions (74.5%), but flags 52% of all encounters, and only 16% of those flags are correct.
- Random Forest has the highest accuracy (88.9%) yet finds just 11 of 2,271 readmissions. Always predicting "not readmitted" would score about the same.
- Neither tuning nor the engineered features improved on the simpler XGBoost models.
- Prior inpatient visits (`number_inpatient`) was the most important feature in the tuned model, followed by several discharge disposition codes.

## Limitations

- **Modest performance.** A ROC-AUC of about 0.69 and low precision make this unsuitable for clinical use.
- **Patient overlap between splits.** The split is by encounter, so one patient can appear in both training and test data. Scores may be optimistic; a patient-grouped split would be more reliable.
- **Patients who could not be readmitted are included.** Encounters ending in death or hospice were not filtered out.
- **Informative missing values.** `max_glu_serum` and `A1Cresult` use `None` to mean "not measured". Pandas read this as missing, and the columns were dropped.
- **Engineered-feature run is not a like-for-like comparison.** A misspelled parameter (`colsamplle_bytree`) was ignored by XGBoost, so column sampling stayed at its default.
- **Saved files do not match.** The last cell saves a model trained on 2,319 features with a preprocessor that outputs 2,233. To use them together, save `final_preprocessor` instead of `preprocessor`.
- **No external validation, probability calibration or fairness analysis.** The data is also from 1999-2008 US hospitals and may not reflect current practice.

## How to run

### Google Colab

1. Open the notebook with the badge above.
2. Download the dataset from [UCI](https://archive.ics.uci.edu/dataset/296/diabetes+130-us+hospitals+for+years+1999-2008) and extract `diabetic_data.csv`.
3. Upload it to Colab's `/content/` folder.
4. Select **Runtime > Run all**.

### Locally

```bash
git clone https://github.com/ravitejakummera777-alt/hospital-readmission-prediction.git
cd hospital-readmission-prediction
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install "pandas<3" numpy matplotlib seaborn scikit-learn xgboost joblib jupyter
jupyter notebook Hospital_readmission.ipynb
```

Place `diabetic_data.csv` in the project folder and change the path in the second cell from `/content/diabetic_data.csv` to `diabetic_data.csv`.

The saved run used XGBoost 3.4.1; other package versions were not recorded, so results may differ slightly. The last cell writes `final_xgb_model.pkl` and `preprocessor.pkl`, which Git ignores.

## Repository structure

```
.
├── Hospital_readmission.ipynb   # Analysis, training and evaluation
├── README.md
├── LICENSE
└── .gitignore
```

The published notebook's code is unchanged. Account metadata and previews of individual patient records were removed from its saved outputs, so a few cells show no output until you run them.

## Citation

Clore, J., Cios, K., DeShazo, J., & Strack, B. (2014). *Diabetes 130-US Hospitals for Years 1999-2008* [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C5230J (CC BY 4.0)

## License

The code is released under the [MIT License](LICENSE). The dataset has its own license (CC BY 4.0).

**Disclaimer:** this is an educational project, not a medical device. Do not use it for clinical decisions.
