# 🔍 Fraud Detection App

A machine learning web app that predicts whether a credit card transaction is likely to be fraudulent, based on transaction and account behavior features. Built with scikit-learn and deployed with Streamlit.

**Live demo:** _add your Streamlit Cloud link here after deploying_

## What it does

The app takes in transaction details (amount, decline history, foreign/high-risk-country flags, chargeback history) and returns a fraud probability using a trained Random Forest classifier.

## Tech stack

- **Python**
- **scikit-learn** — Random Forest classifier
- **pandas / numpy** — data handling
- **Streamlit** — web app / UI
- **joblib** — model serialization

## Project structure

```
fraud-detection-app/
├── app.py                          # Streamlit app
├── model.pkl                       # trained Random Forest model
├── requirements.txt                # dependencies
├── fraud_model_training_FIXED.ipynb  # training notebook (Colab-ready)
└── README.md
```

## Run locally

```bash
git clone https://github.com/<your-username>/fraud-detection-app.git
cd fraud-detection-app
pip install -r requirements.txt
streamlit run app.py
```

The app opens at `http://localhost:8501`.

## Model

Trained on transaction-level data with features including transaction amount, average amount over recent days, decline count, foreign-transaction and high-risk-country flags, and chargeback history (`fraud_model_training_FIXED.ipynb`). Algorithm: `RandomForestClassifier(n_estimators=300, max_depth=10, class_weight='balanced')`.

**Implementation notes:**
- Categorical yes/no fields are lowercased before mapping, since the source data isn't consistently cased.
- The feature vector passed to the model at inference time is ordered to exactly match the training column order — `predict()` matches by position, not by name, when given a plain list.
- The fraud-class probability is read by looking up `model.classes_.index("fraudulent")` rather than assuming a fixed column index, since scikit-learn orders string class labels alphabetically.

## Author

Built by Aadil as a fraud detection portfolio project.
"# fraud-detection-app-" 
