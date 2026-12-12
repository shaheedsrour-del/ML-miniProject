"# Customer Churn Prediction Mini Project

This Jupyter notebook explores the Telco Customer Churn dataset and trains several machine-learning classifiers to predict whether a customer will leave the service.

## Project Overview

The notebook covers:

- Loading and inspecting customer data
- Exploratory data analysis (EDA)
- Target and feature distribution analysis
- Missing-value and duplicate-row checks
- Skewness and outlier analysis
- Splitting data into training and test sets
- Encoding categorical features
- Scaling numerical features with `RobustScaler`
- Training and evaluating multiple classification models
- Hyperparameter tuning for logistic regression
- Saving the best tuned logistic regression model

## Models Used

- Logistic Regression
- Support Vector Machine (RBF kernel)
- K-Nearest Neighbors
- Decision Tree
- Random Forest
- AdaBoost
- XGBoost
- Logistic Regression with `GridSearchCV`

The tuned logistic regression model is saved as `best_logistic_regression_model.pkl`.

## Dataset

The notebook reads the **Telco Customer Churn** dataset from:

```text
D:\AI\DataSets\Telco-Customer-Churn.csv
```

This is a Windows-specific absolute path. If you use another machine or location, update the `read_csv` path in the notebook.

The target column is `Churn`, which contains `Yes` or `No`. The customer identifier column is removed before model training.

## Project Files

- `miniProject.ipynb` - Data preparation, EDA, model training, evaluation, and tuning
- `best_logistic_regression_model.pkl` - Saved best logistic regression/GridSearch model
- `requirements.txt` - Python dependencies
- `venv/` - Local virtual environment

## Requirements

Main dependencies include:

- Python
- NumPy
- pandas
- Matplotlib
- Seaborn
- scikit-learn
- XGBoost
- joblib

Install the listed dependencies with:

```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

## Running the Notebook

1. Download or place `Telco-Customer-Churn.csv` locally.
2. Update the dataset path in the second notebook cell if needed.
3. Activate the virtual environment.
4. Start Jupyter:

```powershell
jupyter notebook
```

5. Open `miniProject.ipynb` and run all cells from top to bottom.

## Method

The notebook uses an 80/20 train-test split with stratification to preserve the target distribution. Categorical variables are prepared with one-hot encoding, and `tenure`, `MonthlyCharges`, and `TotalCharges` are scaled using robust statistics that reduce the influence of outliers. Missing `TotalCharges` values are converted to numeric and filled using training-set medians."
