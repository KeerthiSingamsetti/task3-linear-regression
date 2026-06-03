# Linear Regression - Simple & Multiple
# Task 3 - House Price Prediction

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# ── 1. Load Dataset ──────────────────────────────────────────
df = pd.read_csv("Housing.csv")
print("Dataset Shape:", df.shape)
print(df.head())

# ── 2. Preprocess ────────────────────────────────────────────
# Convert yes/no columns
binary_cols = ['mainroad', 'guestroom', 'basement', 'hotwaterheating',
               'airconditioning', 'prefarea']

for col in binary_cols:
    df[col] = df[col].map({'yes': 1, 'no': 0})

# Convert furnishingstatus separately
df['furnishingstatus'] = df['furnishingstatus'].map({
    'furnished': 2,
    'semi-furnished': 1,
    'unfurnished': 0
})

print("\nAfter Preprocessing:")
print(df.head())
print(df.dtypes)

# ── 3. Simple Linear Regression (area vs price) ───────────────
print("\n--- Simple Linear Regression ---")

X_simple = df[['area']]
y = df['price']

X_train, X_test, y_train, y_test = train_test_split(X_simple, y,
                                    test_size=0.2, random_state=42)

simple_model = LinearRegression()
simple_model.fit(X_train, y_train)
y_pred_simple = simple_model.predict(X_test)

print("Coefficient:", simple_model.coef_)
print("Intercept:", simple_model.intercept_)
print("MAE:", mean_absolute_error(y_test, y_pred_simple))
print("MSE:", mean_squared_error(y_test, y_pred_simple))
print("R² Score:", r2_score(y_test, y_pred_simple))

# Plot Simple Regression
plt.figure(figsize=(8, 5))
plt.scatter(X_test, y_test, color='blue', label='Actual')
plt.plot(X_test, y_pred_simple, color='red', label='Regression Line')
plt.xlabel("Area")
plt.ylabel("Price")
plt.title("Simple Linear Regression - Area vs Price")
plt.legend()
plt.tight_layout()
plt.savefig("simple_regression.png")
plt.show()
print("Simple regression plot saved!")

# ── 4. Multiple Linear Regression ────────────────────────────
print("\n--- Multiple Linear Regression ---")

X_multi = df.drop('price', axis=1)
y = df['price']

X_train_m, X_test_m, y_train_m, y_test_m = train_test_split(X_multi, y,
                                             test_size=0.2, random_state=42)

multi_model = LinearRegression()
multi_model.fit(X_train_m, y_train_m)
y_pred_multi = multi_model.predict(X_test_m)

print("Coefficients:", multi_model.coef_)
print("Intercept:", multi_model.intercept_)
print("MAE:", mean_absolute_error(y_test_m, y_pred_multi))
print("MSE:", mean_squared_error(y_test_m, y_pred_multi))
print("R² Score:", r2_score(y_test_m, y_pred_multi))

# Plot Actual vs Predicted
plt.figure(figsize=(8, 5))
plt.scatter(y_test_m, y_pred_multi, color='green')
plt.plot([y_test_m.min(), y_test_m.max()],
         [y_test_m.min(), y_test_m.max()], 'r--', label='Perfect Fit')
plt.xlabel("Actual Price")
plt.ylabel("Predicted Price")
plt.title("Multiple Linear Regression - Actual vs Predicted")
plt.legend()
plt.tight_layout()
plt.savefig("multiple_regression.png")
plt.show()
print("Multiple regression plot saved!")

# ── 5. Coefficient Interpretation ────────────────────────────
print("\n--- Coefficient Interpretation (Multiple Regression) ---")
coef_df = pd.DataFrame({
    'Feature': X_multi.columns,
    'Coefficient': multi_model.coef_
})
print(coef_df)

# ── 6. Coefficient Bar Chart ────────────────────────────────
plt.figure(figsize=(10, 6))
colors = ['green' if c > 0 else 'red' for c in multi_model.coef_]
plt.barh(X_multi.columns, multi_model.coef_, color=colors)
plt.xlabel("Coefficient Value")
plt.ylabel("Feature")
plt.title("Feature Coefficients - Multiple Linear Regression")
plt.tight_layout()
plt.savefig("coefficient_plot.png")
plt.show()
print("Coefficient bar chart saved!")