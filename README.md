# StudyIQ – AI-Powered Student Performance Prediction System

**Author:** Anurag Mishra | **Enrollment No.:** 2401031800137 | **College:** Silver Oak University

StudyIQ is a Machine Learning web application that predicts a student's **examination score** from academic and personal factors such as hours studied, attendance, previous scores, sleep hours and tutoring sessions. It uses a **Random Forest Regressor** (Scikit-learn) and a **Streamlit** interface.

## Features

- **Dashboard** – project introduction, dataset information, model performance metrics (MAE, MSE, RMSE, R²) and charts (score distribution, hours studied vs score, attendance vs score, correlation heatmap, feature importance).
- **Student Performance Prediction** – input form with 19 student features, input validation, predicted exam score, performance interpretation, model information and a disclaimer.
- Model metrics are computed during training and saved to `results/model_metrics.json` (not hardcoded).

## Technologies

Python, Pandas, NumPy, Scikit-learn (Random Forest Regressor), Matplotlib, Seaborn, Streamlit, Joblib.

## Dataset

[Student Performance Factors](https://www.kaggle.com/datasets/lainguyn123/student-performance-factors) by Lai Ng. on Kaggle – 6,607 records, 20 columns, target = `Exam_Score`. License: **CC0: Public Domain**, so it is included in this repository at `dataset/StudentPerformanceFactors.csv`.

## Project Structure

```
StudyIQ/
├── app.py                      # Streamlit application
├── train_model.py              # Data cleaning, training, evaluation, saving
├── requirements.txt
├── dataset/StudentPerformanceFactors.csv
├── models/model.joblib         # Trained model (created by train_model.py)
├── results/model_metrics.json  # Real evaluation results (created by train_model.py)
├── screenshots/                # Screenshots of the running app
├── tools/                      # Helper scripts (screenshots, PDF report)
└── StudyIQ_Project_Report.pdf
```

## Installation

Requires Python 3.11 or newer.

```bash
git clone <your-repository-url>
cd StudyIQ
python -m venv .venv
# Windows:
.venv\Scripts\activate
# macOS / Linux:
source .venv/bin/activate
pip install -r requirements.txt
```

## Model Training

```bash
python train_model.py
```

This cleans the data, fills missing values (median for numeric, most frequent for categorical), one-hot encodes categorical features, splits the data 80:20 (`random_state=42`), trains the Random Forest, prints MAE / MSE / RMSE / R², and saves `models/model.joblib` and `results/model_metrics.json`.

## Running the Application

```bash
streamlit run app.py
```

Open http://localhost:8501 in your browser.

## Disclaimer

Predictions are estimates based on historical data patterns and are not guaranteed examination results.
