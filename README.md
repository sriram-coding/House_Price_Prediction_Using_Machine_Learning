# 🏠 House Price Prediction — Classic ML

A complete machine learning project for predicting house prices using 9 classic ML algorithms.

---

## 📁 Project Structure
```
house_price_prediction/
├── data/
│   ├── generate_dataset.py   # Script to regenerate the dataset
│   └── house_data.csv        # 1000-row synthetic dataset
├── models/                   # Saved model artifacts (.pkl)
├── plots/                    # Auto-generated visualization PNGs
├── src/
│   ├── eda.py                # Exploratory Data Analysis
│   ├── train.py              # Model training + evaluation
│   └── predict.py            # Load model and predict new samples
├── requirements.txt
└── README.md
```

---

## ⚙️ Setup
```bash
pip install -r requirements.txt
```

---

## 🚀 How to Run

### 1. Exploratory Data Analysis
```bash
cd src
python eda.py
```

### 2. Train & Evaluate All Models
```bash
cd src
python train.py
```

### 3. Predict New House Price
```bash
cd src
python predict.py
```

---

## 📊 Dataset Features

| Feature        | Description                          |
|----------------|--------------------------------------|
| bedrooms       | Number of bedrooms                   |
| bathrooms      | Number of bathrooms                  |
| sqft_living    | Interior living space (sq ft)        |
| sqft_lot       | Lot size (sq ft)                     |
| floors         | Number of floors                     |
| waterfront     | Waterfront property (0/1)            |
| view           | View quality (0–4)                   |
| condition      | Property condition (1–5)             |
| grade          | Build quality grade (4–12)           |
| yr_built       | Year built                           |
| yr_renovated   | Year renovated (0 = never)           |
| zipcode        | ZIP code                             |
| lat / long     | GPS coordinates                      |

### Engineered Features
- `age` = 2023 − yr_built
- `renovated` = 1 if yr_renovated > 0
- `sqft_per_room` = sqft_living / (bedrooms + bathrooms + 1)
- `bath_bed_ratio` = bathrooms / (bedrooms + 1)

---

## 🤖 Models Evaluated

| Model               | Type             |
|---------------------|------------------|
| Linear Regression   | Linear           |
| Ridge               | Regularized Linear |
| Lasso               | Regularized Linear |
| ElasticNet          | Regularized Linear |
| Decision Tree       | Tree-based       |
| Random Forest       | Ensemble         |
| Gradient Boosting   | Ensemble         |
| K-Nearest Neighbors | Instance-based   |
| SVR                 | Kernel-based     |

---

## 📈 Metrics Used
- **MAE** — Mean Absolute Error
- **RMSE** — Root Mean Squared Error
- **R²** — Coefficient of Determination

---

## 📉 Outputs
After running `train.py` you will find:
- `models/best_model.pkl` — Best performing model
- `models/scaler.pkl` — Fitted StandardScaler
- `data/model_results.csv` — Table of all model scores
- `plots/model_comparison.png`
- `plots/actual_vs_predicted.png`
- `plots/feature_importance.png`
- `plots/correlation_heatmap.png`
