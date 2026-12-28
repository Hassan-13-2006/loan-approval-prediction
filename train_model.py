
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline

# Load dataset
df = pd.read_csv("dataset/train_u6lujuX_CVtuZ9i.csv")

# Convert Dependents into numerical values
df["Dependents"] = df["Dependents"].replace("3+", "3")
df["Dependents"] = pd.to_numeric(df["Dependents"])

# Remove unnecessary Loan_ID column
df = df.drop("Loan_ID", axis=1)

# Separate features and target
X = df.drop("Loan_Status", axis=1)
y = df["Loan_Status"].map({"Y": 1, "N": 0})

# Identify numerical and categorical columns
numerical_columns = [
    "ApplicantIncome",
    "CoapplicantIncome",
    "LoanAmount",
    "Loan_Amount_Term",
    "Credit_History"
]

categorical_columns = [
    "Gender",
    "Married",
    "Dependents",
    "Education",
    "Self_Employed",
    "Property_Area"
]
# Numerical preprocessing
from sklearn.preprocessing import StandardScaler

numerical_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler())
])

# Categorical preprocessing
categorical_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(handle_unknown="ignore"))
])

# Combine preprocessing
preprocessor = ColumnTransformer([
    ("numerical", numerical_pipeline, numerical_columns),
    ("categorical", categorical_pipeline, categorical_columns)
])

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# Fit preprocessing only on training data
X_train_processed = preprocessor.fit_transform(X_train)
X_test_processed = preprocessor.transform(X_test)

# Display results
print("ORIGINAL DATASET:", df.shape)
print("TRAINING DATA:", X_train.shape)
print("TESTING DATA:", X_test.shape)

print("\nPROCESSED TRAINING DATA:", X_train_processed.shape)
print("PROCESSED TESTING DATA:", X_test_processed.shape)

print("\nMISSING VALUES AFTER PREPROCESSING:")
print(pd.isna(X_train_processed.toarray() if hasattr(X_train_processed, "toarray") else X_train_processed).sum())

print("\nPREPROCESSING COMPLETED SUCCESSFULLY!")


from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    classification_report
)

# Train Logistic Regression model
model = LogisticRegression(
    max_iter=2000,
    solver="liblinear",
    random_state=42
)

model.fit(X_train_processed, y_train)

# Make predictions
y_pred = model.predict(X_test_processed)

# Evaluate model
accuracy = accuracy_score(y_test, y_pred)

print("\nLOGISTIC REGRESSION RESULTS")
print("---------------------------")

print("Accuracy:", accuracy * 100, "%")

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred))

print("\nClassification Report:")
print(classification_report(y_test, y_pred))


from sklearn.tree import DecisionTreeClassifier

# Train Decision Tree model
dt_model = DecisionTreeClassifier(
    max_depth=5,
    random_state=42
)

dt_model.fit(X_train_processed, y_train)

# Make predictions
dt_pred = dt_model.predict(X_test_processed)

# Evaluate model
dt_accuracy = accuracy_score(y_test, dt_pred)

print("\nDECISION TREE RESULTS")
print("---------------------")

print("Accuracy:", dt_accuracy * 100, "%")

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, dt_pred))

print("\nClassification Report:")
print(classification_report(y_test, dt_pred))


from sklearn.ensemble import RandomForestClassifier

# Train Random Forest model
rf_model = RandomForestClassifier(
    n_estimators=100,
    max_depth=5,
    random_state=42
)

rf_model.fit(X_train_processed, y_train)

# Make predictions
rf_pred = rf_model.predict(X_test_processed)

# Evaluate model
rf_accuracy = accuracy_score(y_test, rf_pred)

print("\nRANDOM FOREST RESULTS")
print("---------------------")

print("Accuracy:", rf_accuracy * 100, "%")

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, rf_pred))

print("\nClassification Report:")
print(classification_report(y_test, rf_pred))


import joblib

# Save the best model
joblib.dump(model, "loan_approval_model.pkl")

# Save the preprocessing pipeline
joblib.dump(preprocessor, "loan_preprocessor.pkl")

print("\nBEST MODEL SAVED SUCCESSFULLY!")
print("Model: Logistic Regression")
