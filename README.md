cat << 'EOF' > README.md
# Loan Amount Prediction using Advanced ML Models

A machine learning project that predicts loan amounts based on applicant financial and demographic data.

## Tech Stack
- Python 3.13
- Pandas, NumPy, Matplotlib, Seaborn
- Scikit-learn, XGBoost
- Streamlit

## Models Used
- Linear Regression (R²: 0.8257)
- Random Forest (R²: 0.9971)
- XGBoost (R²: 0.9984) ← Best Model
- SVR (R²: 0.1746)

## How to Run
```bash
pip install -r requirements.txt
streamlit run app.py
```

## Project Structure