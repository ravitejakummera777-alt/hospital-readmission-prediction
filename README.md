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
3. **Splitting**: stratified 80/20 train/test split (81,413 / 20,353), grouped by patient so nobody appears on both sides. The training set was split the same way for validation (65,051 / 16,362).
4. **Preprocessing**: `OneHotEncoder` for categorical features and `StandardScaler` for numerical ones, fitted on training data only.
5. **Imbalance handling**: class weights (`class_weight='balanced'`, `scale_pos_weight`).
6. **Tuning**: `RandomizedSearchCV` with 10 candidates, 3-fold patient-grouped cross-validation and ROC-AUC scoring, followed by threshold and class-weight comparisons on the validation set.
7. **Feature engineering experiment**: grouped ICD-9 diagnosis codes, medication counts, medication changes and total prior visits.

## Algorithms

- Logistic Regression (balanced class weights)
- Random Forest (200 trees, balanced class weights)
- XGBoost: baseline, tuned, engineered-feature and recall-oriented variants

Best parameters from the search: `n_estimators=300`, `max_depth=5`, `learning_rate=0.03`, `subsample=0.8`, `colsample_bytree=0.6`, `min_child_weight=3`.

## Results

All figures come from the outputs saved in the notebook. Precision, recall and F1 are for the readmitted class at a 0.50 threshold.

### Test set (20,353 encounters)

| Model | ROC-AUC | Precision | Recall | F1 | Accuracy |
|---|---|---|---|---|---|
| Logistic Regression | 0.660 | 0.183 | 0.547 | 0.275 | 0.668 |
| Random Forest | 0.666 | 0.000 | 0.000 | 0.000 | 0.885 |
| XGBoost (baseline) | 0.674 | 0.188 | 0.572 | 0.283 | 0.667 |
| XGBoost (tuned) | **0.675** | **0.189** | 0.580 | **0.285** | 0.666 |
| XGBoost (recall-oriented, `scale_pos_weight=10`) | **0.675** | 0.161 | **0.714** | 0.263 | 0.541 |

### Validation set (16,362 encounters)

| Model | ROC-AUC | Precision | Recall | F1 |
|---|---|---|---|---|
| XGBoost (depth 4) | 0.686 | 0.186 | 0.598 | 0.284 |
| XGBoost (tuned) | 0.686 | 0.186 | 0.586 | 0.282 |
| XGBoost (engineered features) | 0.683 | 0.185 | 0.584 | 0.281 |

The best cross-validated ROC-AUC during the search was 0.676.

### What the results show

- The notebook's final model is the recall-oriented XGBoost. It catches 1,666 of 2,334 early readmissions (71.4%), but flags 51% of all encounters, and only 16% of those flags are correct.
- Random Forest has the highest accuracy (88.5%) yet finds none of the 2,334 readmissions at this threshold. Always predicting "not readmitted" would score the same.
- Tuning made almost no difference, and the engineered features did not improve on the original ones.
- Prior inpatient visits (`number_inpatient`) was the most important feature in the tuned model, followed by several discharge disposition codes.

## Limitations

- **Modest performance.** A ROC-AUC of about 0.68 and low precision make this unsuitable for clinical use.
- **Patients who could not be readmitted are included.** Encounters ending in death or hospice were not filtered out.
- **Informative missing values.** `max_glu_serum` and `A1Cresult` use `None` to mean "not measured". Pandas read this as missing, and the columns were dropped.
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
pip install pandas==2.3.3 scikit-learn==1.6.1 xgboost==3.4.1 numpy matplotlib seaborn joblib jupyter
jupyter notebook Hospital_readmission.ipynb
```

Place `diabetic_data.csv` in the project folder and change the path in the second cell from `/content/diabetic_data.csv` to `diabetic_data.csv`.

These are the versions used for the saved run. Newer scikit-learn versions can change the Random Forest results. The last cell writes `final_xgb_model.pkl` and `preprocessor.pkl`, which Git ignores.

## Repository structure

```
.
├── Hospital_readmission.ipynb   # Analysis, training and evaluation
├── README.md
├── LICENSE
└── .gitignore
```

Previews of individual patient records were removed from the saved outputs, so a few cells show no output until you run them.

## Citation

Clore, J., Cios, K., DeShazo, J., & Strack, B. (2014). *Diabetes 130-US Hospitals for Years 1999-2008* [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C5230J (CC BY 4.0)

## License

The code is released under the [MIT License](LICENSE). The dataset has its own license (CC BY 4.0).

**Disclaimer:** this is an educational project, not a medical device. Do not use it for clinical decisions.
