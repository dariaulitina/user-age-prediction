# User Age Group Prediction from Online Behavior

Multiclass classification of age groups using anonymized online behavioral data. The datasets are not included in this repository.

## Methodology

- Aggregate website visits into user profiles and combine six data sources.
- Explore behavioral features, class imbalance and correlations.
- Compare logistic regression and SVM using multiclass strategies and cross-validation.
- Select features and tune hyperparameters with GridSearchCV.
- Calibrate probabilities on a separate calibration set and serialize model artifacts.

## Results

The selected RBF SVC with One-vs-One classification achieved a test macro F1 of 0.881 before additional calibration, exceeding the target of 0.75. The baseline macro F1 was 0.205 on cross-validation. Sigmoid calibration reduced Brier score from 0.246 to 0.184 and ECE from 0.211 to 0.034, while MCE increased from 0.404 to 0.536.

## Usage

Install dependencies with `pip install -r requirements.txt` and open `user_age_prediction.ipynb` in Jupyter. Reproduction requires authorized access to the original data sources.
