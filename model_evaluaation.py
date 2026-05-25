import joblib

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

# Load model
model = joblib.load("student_model.pkl")

# Load test data
X_test = joblib.load("X_test.pkl")

y_test = joblib.load("y_test.pkl")

# Predict
y_pred = model.predict(X_test)

# Metrics
mae = mean_absolute_error(y_test, y_pred)

mse = mean_squared_error(y_test, y_pred)

r2 = r2_score(y_test, y_pred)

print("\nModel Evaluation")
print("------------------------")

print(f"MAE Score : {mae}")

print(f"MSE Score : {mse}")

print(f"R2 Score  : {r2}")