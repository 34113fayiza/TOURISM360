# TOURISM360 – Kerala Tourism Intelligence & Predictive Analytics

## Project Overview
TOURISM360 is a data science and machine learning project that analyses tourism patterns across 14 districts of Kerala and predicts estimated tourist arrivals.

The project uses Python, Pandas, NumPy, Matplotlib, Seaborn and Scikit-learn for data analysis, visualization and predictive modelling.

**Note:** The dataset contains simulated educational data. Predictions and findings should not be interpreted as official Kerala tourism statistics.

## Objectives
- Analyse tourism trends across Kerala districts.
- Identify monthly and seasonal tourism patterns.
- Study relationships between tourism, weather and hotel occupancy.
- Perform statistical analysis.
- Develop machine learning models to estimate visitor numbers.
- Build an interactive Streamlit dashboard.

## Technologies Used
- Python
- Pandas and NumPy
- Matplotlib and Seaborn
- SciPy
- Scikit-learn
- Statsmodels
- Streamlit
- Jupyter Notebook

## Machine Learning Models
- Linear Regression
- Decision Tree Regressor
- Random Forest Regressor

Models are compared using:
- Mean Absolute Error (MAE)
- Root Mean Squared Error (RMSE)
- R² Score

## Project Structure
```text
TOURISM360/
│
├── data/
│   ├── raw/
│   └── processed/
│
├── notebooks/
│   ├── 01_data_collection.ipynb
│   ├── 02_data_cleaning.ipynb
│   ├── 03_eda.ipynb
│   ├── 04_statistical_analysis.ipynb
│   ├── 05_feature_engineering.ipynb
│   ├── 06_model_training.ipynb
│   └── 07_model_evaluation.ipynb
│
├── models/
│   └── best_tourism_model.pkl
│
├── reports/
│   └── model_evaluation.csv
│
├── app.py
├── requirements.txt
└── README.md
```

## How to Run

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

## Project Limitations
- The dataset contains simulated values.
- Predictions are educational estimates.
- Model performance does not establish real-world forecasting accuracy.
- Further validation with official tourism data is required.

## Author
Fayiza Faizal