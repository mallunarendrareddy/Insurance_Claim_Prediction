# Insurance Claim Prediction -- Customer Purchase Prediction

## Project Overview

This project uses machine learning to estimate whether a customer is
likely to purchase an insurance policy. It is designed to support
insurance marketing teams by identifying potential customers, exploring
customer and vehicle-related patterns, and helping prioritize marketing
outreach.

> **Target meaning:** In the notebook, `target = 0` represents a
> customer who did not purchase insurance, and `target = 1` represents a
> customer who purchased insurance. Although the project folder and
> notebook use the phrase "Insurance Claim Prediction" in some places,
> the implemented target is insurance product purchase behaviour, not
> the occurrence or cost of an insurance claim.

## Business Objectives

-   Identify customers who are more likely to purchase an insurance
    product.
-   Explore factors associated with customer purchase behaviour.
-   Support more focused marketing campaigns.
-   Reduce unnecessary outreach to customers with a lower predicted
    likelihood.
-   Compare classification algorithms and select a model using an
    imbalance-aware metric.

## Dataset

The notebook uses `train.csv` from the insurance customer dataset. The
dataset contains **595,212 rows** and **59 columns** in the notebook's
initial inspection. The modelling features are created by dropping
`target` and `id`, leaving **57 input features**.

The features are anonymized and include customer-indicator, regional,
vehicle-related and calculated attributes. Examples include:

-   `ps_ind_*` -- customer indicator features
-   `ps_reg_*` -- regional features
-   `ps_car_*` -- vehicle-related features
-   `ps_calc_*` -- calculated features

The dataset is not included in this repository. Place the source CSV in
your project data folder and update the notebook's data-loading path to
match your computer.

## Workflow

1.  **Data loading and inspection** -- load the CSV and inspect
    dimensions, data types, descriptive statistics and feature values.
2.  **Exploratory data analysis** -- examine the target distribution,
    feature distributions and relationships between variables.
3.  **Preprocessing** -- separate the target and ID from the input
    features; identify categorical columns using the `_cat` and `_bin`
    suffixes.
4.  **Missing-value handling** -- convert the dataset's `-1`
    missing-value markers to `NaN`.
5.  **Train/test split** -- use an 80:20 split with `random_state=42`
    and stratification.
6.  **Feature transformation** -- impute numerical values with the
    median and scale them; impute categorical values with the most
    frequent value and apply one-hot encoding.
7.  **Model training** -- train Logistic Regression, Random Forest and
    XGBoost classifiers.
8.  **Evaluation and comparison** -- compare Accuracy, Precision,
    Recall, F1-score, ROC-AUC and PR-AUC.
9.  **Threshold tuning** -- test multiple XGBoost probability thresholds
    and select the threshold with the best F1-score in the notebook's
    threshold search.
10. **Explainability** -- use XGBoost feature importance and SHAP
    analysis to investigate model behaviour.
11. **Model export and app development** -- save the trained model,
    preprocessing object and selected threshold for use by the Streamlit
    application.

## Machine Learning Models

  -----------------------------------------------------------------------
  Model                               Purpose
  ----------------------------------- -----------------------------------
  Logistic Regression                 Baseline binary classification
                                      model

  Random Forest Classifier            Tree-based ensemble classifier

  XGBoost Classifier                  Gradient-boosted tree model;
                                      selected by the notebook using
                                      PR-AUC
  -----------------------------------------------------------------------

The notebook's comparison selected **XGBoost** as the best model by
PR-AUC. Its recorded PR-AUC is **0.066175**, compared with 0.060166 for
Logistic Regression and 0.054731 for Random Forest.

### Recorded model comparison

The following values are from the saved notebook outputs:

  -------------------------------------------------------------------------------
  Model          Accuracy   Precision     Recall   F1-score    ROC-AUC     PR-AUC
  ------------ ---------- ----------- ---------- ---------- ---------- ----------
  Logistic       0.621103    0.052789   0.554506   0.096400   0.627308   0.060166
  Regression                                                           

  Random         0.902632    0.066579   0.128371   0.087682   0.609060   0.054731
  Forest                                                               

  XGBoost        0.659820    0.055778   0.523162   0.100808   0.636607   0.066175
  -------------------------------------------------------------------------------

The notebook then selects an XGBoost threshold of approximately **0.60**
by maximizing F1-score over the tested thresholds. At that threshold,
the recorded positive-class metrics are:

-   Precision: **0.0777**
-   Recall: **0.2496**
-   F1-score: **0.1185**

The dataset is highly imbalanced, so accuracy alone is not a sufficient
measure of model quality. The positive-class precision and recall should
be considered carefully before using predictions in a real marketing
workflow. The threshold is a modelling choice from this experiment, not
a universal business rule.

## Explainability

The notebook includes:

-   XGBoost feature-importance analysis.
-   A ranking and visualization of the top 20 features.
-   SHAP TreeExplainer setup for model interpretation.

These analyses can help investigate which input variables influence
model predictions. Feature importance and SHAP values describe model
behaviour; they do not establish that a feature causes a customer to
purchase insurance.

## Streamlit Application

A Streamlit interface is prepared in the notebook. It loads the saved
XGBoost model, preprocessing pipeline and threshold, collects customer
feature values, transforms the input and displays a purchase prediction
and probability. The later app code also includes custom styling and
input controls.

The notebook creates an application file at `streamlit_app/app.py`. The
Streamlit app requires the three saved model files listed below. The app
code should be run as a Python script from the project directory, not
executed cell-by-cell as ordinary notebook code.

## Saved Model Files

The notebook saves these artifacts:

``` text
models/
├── insurance_xgboost_model.pkl
├── insurance_preprocessor.pkl
└── insurance_threshold.pkl
```

-   `insurance_xgboost_model.pkl` -- trained XGBoost classifier.
-   `insurance_preprocessor.pkl` -- fitted preprocessing transformer.
-   `insurance_threshold.pkl` -- selected probability threshold
    (approximately 0.60).

These files are generated when the relevant notebook cells run
successfully. They are not automatically included just by downloading
this README.

## Project Structure

A suggested project layout is:

``` text
Insurance_Claim_Prediction/
│
├── Data/
│   └── train.csv
│
├── models/
│   ├── insurance_xgboost_model.pkl
│   ├── insurance_preprocessor.pkl
│   └── insurance_threshold.pkl
│
├── streamlit_app/
│   └── app.py
│
├── Insurance_Claim_Prediction.ipynb
├── README.md
└── requirements.txt
```

Your actual folder names may differ. Keep the paths in the notebook and
app consistent with your local structure.

## Installation

Use Python 3.9 or later (the notebook's exact Python version is not
specified). Create and activate a virtual environment if desired.

``` bash
python -m venv venv
```

Windows:

``` bash
venv\Scripts\activate
```

Install the main libraries used in the notebook:

``` bash
pip install pandas numpy matplotlib seaborn scikit-learn openpyxl joblib xgboost shap streamlit
```

## Run the Project

### 1. Run the notebook

Open `Insurance_Claim_Prediction.ipynb` in Jupyter Notebook or
JupyterLab. Update the CSV path in the data-loading cell, then run the
notebook cells in order. Ensure the model artifacts are successfully
saved in the `models` folder.

### 2. Run the Streamlit application

From the project root folder, run:

``` bash
python -m streamlit run streamlit_app/app.py
```

If the app file or model files are in a different location, adjust the
paths in `app.py` accordingly.

## Limitations and Responsible Use

-   The input variables are anonymized, which limits direct business
    interpretation.
-   The target is imbalanced; a high overall accuracy may hide weak
    performance on customers who purchase insurance.
-   The recorded positive-class precision is low, so predictions should
    be treated as leads for further review rather than certain outcomes.
-   The model reflects patterns in the supplied training data and may
    not generalize to other customer populations or future periods.
-   Review data quality, fairness, privacy, threshold selection and
    business impact before any real-world deployment.
-   Do not make automated decisions that disadvantage customers solely
    on the basis of this model.

## Future Improvements

-   Validate performance on a separate, representative dataset and use
    cross-validation.
-   Tune XGBoost hyperparameters systematically.
-   Evaluate calibration and business-focused measures such as lift and
    precision at a chosen campaign size.
-   Review feature quality and investigate potential data leakage.
-   Add clearer, business-friendly input labels and validation to the
    Streamlit interface.
-   Track model performance and retrain when customer behaviour changes.
-   Connect predictions to a Power BI dashboard for campaign and model
    monitoring, if required.

## Author

Add your name, institution, course and contact details here before
publishing or submitting the project.
