
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Load dataset
df = pd.read_csv("dataset/train_u6lujuX_CVtuZ9i.csv")

# 1. Loan approval distribution
print("LOAN STATUS DISTRIBUTION:")
print(df["Loan_Status"].value_counts())

# 2. Loan approval percentages
print("\nLOAN STATUS PERCENTAGE:")
print(df["Loan_Status"].value_counts(normalize=True) * 100)

# 3. Gender distribution
print("\nGENDER DISTRIBUTION:")
print(df["Gender"].value_counts())

# 4. Education distribution
print("\nEDUCATION DISTRIBUTION:")
print(df["Education"].value_counts())

# 5. Property area distribution
print("\nPROPERTY AREA DISTRIBUTION:")
print(df["Property_Area"].value_counts())

# 6. Duplicate records
print("\nDUPLICATE RECORDS:")
print(df.duplicated().sum())

# 7. Loan status visualization
sns.countplot(data=df, x="Loan_Status")
plt.title("Loan Approval Distribution")
plt.xlabel("Loan Status")
plt.ylabel("Number of Applicants")
plt.show()

# 8. Applicant income distribution
plt.figure(figsize=(8, 5))
sns.histplot(df["ApplicantIncome"], kde=True)
plt.title("Applicant Income Distribution")
plt.xlabel("Applicant Income")
plt.show()
