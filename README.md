# Task 3 - Linear Regression: House Price Prediction

## Objective
Implement and understand Simple & Multiple Linear Regression using the House Price dataset.

## Tools & Libraries Used
- Python
- Pandas
- NumPy
- Matplotlib
- Scikit-learn

## Dataset
- **Name:** Housing.csv
- **Size:** 545 rows × 13 columns
- **Target Variable:** `price`
- **Features:** area, bedrooms, bathrooms, stories, mainroad, guestroom, basement, hotwaterheating, airconditioning, parking, prefarea, furnishingstatus

## What I Did

### 1. Data Preprocessing
- Loaded the dataset using Pandas
- Converted categorical columns (yes/no) to binary (1/0)
- Converted furnishingstatus to numeric (furnished=2, semi-furnished=1, unfurnished=0)

### 2. Simple Linear Regression
- Used **area** as the only feature to predict **price**
- Results:
  - Coefficient: 425.73
  - R² Score: 0.27
  - MAE: 1,474,748
  - MSE: 3,675,286,604,768

### 3. Multiple Linear Regression
- Used **all features** to predict **price**
- Results:
  - R² Score: 0.65
  - MAE: 979,679
  - MSE: 1,771,751,116,594

## Results & Interpretation

| Model | R² Score | MAE |
|-------|----------|-----|
| Simple Linear Regression | 0.27 | 1,474,748 |
| Multiple Linear Regression | 0.65 | 979,679 |

- Multiple regression performs significantly better than simple regression
- `bathrooms`, `airconditioning`, and `prefarea` have the highest impact on price

## Plots
- `simple_regression.png` - Regression line for Area vs Price
- `multiple_regression.png` - Actual vs Predicted prices

