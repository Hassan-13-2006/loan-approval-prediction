
# 🏦 Loan Approval Prediction System


## 🚀 Live Application

Try the application here:

[**Loan Approval Prediction App**](https://loan-approval-prediction-2jzpxzajxroq6ebw2uvc24.streamlit.app/)

## 📸 Application Screenshots

### Home Page
![Application Home Page](screenshots/home.png)

### Loan Approved
![Loan Approved Result](screenshots/approved.png)

### Loan Rejected
![Loan Rejected Result](screenshots/rejected.png)

## 📌 Project Overview
The Loan Approval Prediction System is a Machine Learning project that predicts whether a loan application is likely to be approved or rejected based on applicant information.

The application uses trained Machine Learning models and a Streamlit interface to provide predictions.

## 🚀 Features
- Predict loan approval status.
- User-friendly Streamlit interface.
- Handles missing values using preprocessing.
- Converts categorical data into numerical format.
- Supports full loan amount input in Indian Rupees.
- Accepts custom loan repayment periods in months.
- Displays loan approval or rejection results.

## 🛠️ Technologies Used
- Python
- Pandas
- NumPy
- Scikit-learn
- Streamlit
- Joblib

## 🤖 Machine Learning Models
- Logistic Regression
- Decision Tree
- Random Forest

## 📂 Project Structure

```text
Loan-Approval-Prediction/
│
├── app.py
├── train_model.py
├── loan_approval_model.pkl
├── loan_preprocessor.pkl
├── requirements.txt
├── README.md
├── .gitignore
│
└── dataset/
    └── train_u6lujuX_CVtuZ9i.csv
```

## ▶️ How to Run the Project

### 1. Clone the repository
```bash
git clone YOUR_GITHUB_REPOSITORY_URL
```

### 2. Install dependencies
```bash
pip install -r requirements.txt
```

### 3. Run the application
```bash
streamlit run app.py
```

## 📊 Prediction Output
The application predicts:
- Loan Approved
- Loan Rejected

## ⚠️ Disclaimer
This project is developed for educational purposes. Predictions are not actual bank loan decisions.

## 👨‍💻 Author
Khan Mohd Hassan Mohd Saeed
