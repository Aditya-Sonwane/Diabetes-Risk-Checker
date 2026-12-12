# Diabetes Risk Checker

A machine learning web app that estimates an adult's chance of having diabetes from 11 simple, self-reportable answers. It works for both women and men and needs no blood test.

The user answers plain-language questions in a Streamlit form and receives a risk band (lower, moderate or higher), an estimated percentage, a comparison with people of the same sex and age group, and a few factors they can influence. The model is a histogram gradient boosting classifier trained on 249,049 survey respondents.

> **Disclaimer:** this is an educational screening tool, not a medical diagnostic tool. Only a blood test can confirm diabetes.

![Python](https://img.shields.io/badge/python-3.9%2B-blue)
![scikit-learn](https://img.shields.io/badge/scikit--learn-gradient%20boosting-orange)
![Streamlit](https://img.shields.io/badge/app-Streamlit-red)

## Table of Contents

- [Features](#features)
- [Project Structure](#project-structure)
- [Installation](#installation)
- [Usage](#usage)
- [Dataset](#dataset)
- [Methodology](#methodology)
- [Results](#results)
- [Limitations](#limitations)
- [Tech Stack](#tech-stack)


## Features

- Single-page form with plain-language questions; metric or US units, with BMI calculated from height and weight.
- Risk band, estimated percentage, and comparison with people of the same sex and age group.
- Suggestions for risk factors the person can influence.
- Works for women and men.
- The model trains automatically on first launch if no saved model is found.

## Project Structure

```
diabetes-risk-checker/
├── app.py                     # Streamlit application
├── train.py                   # Tuning, evaluation, saves model and metrics
├── requirements.txt           # Python dependencies
├── src/
│   └── model.py               # Data loading, pipeline, risk bands, age mapping
├── data/
│   └── diabetes_survey.csv    # Cleaned survey data (11 inputs and diabetes label)
└── models/                    # Created by train.py (model.joblib, metrics.json)
```

## Installation

Requires Python 3.9 or newer.

```bash
git clone https://github.com/Aditya-Sonwane/Diabetes-Risk-Checker.git
cd diabetes-risk-checker

python -m venv .venv

pip install -r requirements.txt
```

## Usage

Train the model, then start the app:

```bash
python train.py
streamlit run app.py
```

The app opens at `http://localhost:8501`. Running `train.py` first is optional: the app trains the model itself on first launch.

### Inputs

Age, sex, BMI, high blood pressure, high cholesterol, smoked 100 or more cigarettes, physically active, heart disease or heart attack, stroke, general health, and difficulty walking.

### Output

| Estimated probability | Risk band |
|---|---|
| Under 10% | Lower |
| 10% – 25% | Moderate |
| 25% or more | Higher |

## Dataset

BRFSS 2015 (CDC Behavioral Risk Factor Surveillance System), distributed as the "Diabetes Health Indicators" dataset: 249,049 US adults, 56% female and 44% male.

- **Label:** told by a doctor that they have diabetes (1) or not (0). About 14.2% of respondents have diabetes.
- The 4,631 prediabetes respondents are removed.
- Age is stored in 5-year survey bands; the app converts the age typed by the user.
- Rows that look identical are different respondents and are kept.
- No lab values are used, so the model does not predict a glucose-based diagnosis from glucose.

## Methodology

1. **Split:** 80% training (199,239) / 20% test (49,810), stratified, `random_state=42`.
2. **Model:** scikit-learn `HistGradientBoostingClassifier`, tuned with 3-fold stratified cross-validation on ROC AUC and compared with logistic regression. Selected: learning rate 0.05, max depth 4, 300 iterations.
3. **No rebalancing:** probabilities are not adjusted for the class imbalance, so the percentage shown is a realistic estimate of risk rather than an inflated one.
4. **Risk bands:** applied to the estimated probability, with cut-offs at 10% and 25%.
5. **Evaluation:** the test set is used once. The final model is refit on all rows for the app.

## Results

Held-out test set (49,810 adults):

| Measure | Value |
|---|---|
| ROC AUC | 0.832 (cross-validation 0.830) |
| ROC AUC, logistic regression baseline | 0.823 |
| ROC AUC, women / men | 0.841 / 0.821 |
| Accuracy at a 0.5 cut-off | 86.5% (always answering "no" gives 85.8%) |
| Moderate or higher: share of people with diabetes caught | 87.2% |
| Moderate or higher: share of people without diabetes not flagged | 62.3% |

How well the bands separate people:

| Band | Share of people | Actual diabetes rate |
|---|---|---|
| Lower | 55.3% | 3.3% |
| Moderate | 23.9% | 16.9% |
| Higher | 20.9% | 40.0% |

Plain accuracy is not a useful headline here because only 14% of people have diabetes. The band table is the better evidence: the higher band has about 12 times the diabetes rate of the lower band. The gain over logistic regression is small (0.832 against 0.823), so most of the signal comes from simple risk factors.

## Limitations

- **Self-reported US survey data from 2015.** Results may differ in other populations or years.
- **No diabetes type.** The data does not distinguish type 1 from type 2.
- **Limited individual precision.** Without lab values, the model cannot be very precise for one person. About 38% of people without diabetes are flagged as moderate or higher.
- **Screening only.** It indicates who may benefit from a blood test, not who has diabetes.

## Tech Stack

Python, scikit-learn, pandas, NumPy, joblib, Streamlit.

