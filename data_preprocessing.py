import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.linear_model import LinearRegression
import joblib

# Load dataset
df = pd.read_csv("Student_Performance.csv")

# Encode categorical column
le = LabelEncoder()

df['Extracurricular Activities'] = le.fit_transform(
    df['Extracurricular Activities']
)

# Features and Target
X = df.drop('Performance Index', axis=1)
y = df['Performance Index']

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

# Train model
model = LinearRegression()

model.fit(X_train, y_train)

# Save model and test data
joblib.dump(model, "student_model.pkl")

joblib.dump(X_test, "X_test.pkl")

joblib.dump(y_test, "y_test.pkl")

print("Model trained successfully!")