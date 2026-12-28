
import pandas as pd

df = pd.read_csv("dataset/train_u6lujuX_CVtuZ9i.csv")

columns = [
    "Gender",
    "Married",
    "Dependents",
    "Education",
    "Self_Employed",
    "Credit_History",
    "Property_Area",
    "Loan_Status"
]

for column in columns:
    print(f"\n{column} VALUES:")
    print(df[column].value_counts(dropna=False))
