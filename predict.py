"""
predict.py — Load saved model and make predictions
Usage: python predict.py
"""
import joblib
import pandas as pd

# Load artifacts
model  = joblib.load('../models/best_model.pkl')
scaler = joblib.load('../models/scaler.pkl')

FEATURES = [
    'bedrooms', 'bathrooms', 'sqft_living', 'sqft_lot',
    'floors', 'waterfront', 'view', 'condition', 'grade',
    'age', 'renovated', 'sqft_per_room', 'bath_bed_ratio',
    'lat', 'long', 'zipcode'
]

def predict_price(bedrooms, bathrooms, sqft_living, sqft_lot,
                  floors, waterfront, view, condition, grade,
                  yr_built, yr_renovated, zipcode, lat, long):
    data = {
        'bedrooms': bedrooms, 'bathrooms': bathrooms,
        'sqft_living': sqft_living, 'sqft_lot': sqft_lot,
        'floors': floors, 'waterfront': waterfront, 'view': view,
        'condition': condition, 'grade': grade,
        'yr_built': yr_built, 'yr_renovated': yr_renovated,
        'zipcode': zipcode, 'lat': lat, 'long': long
    }
    df = pd.DataFrame([data])
    df['age']            = 2023 - df['yr_built']
    df['renovated']      = (df['yr_renovated'] > 0).astype(int)
    df['sqft_per_room']  = df['sqft_living'] / (df['bedrooms'] + df['bathrooms'] + 1)
    df['bath_bed_ratio'] = df['bathrooms'] / (df['bedrooms'] + 1)
    X = scaler.transform(df[FEATURES])
    price = model.predict(X)[0]
    return price

if __name__ == '__main__':
    # Example prediction
    price = predict_price(
        bedrooms=3, bathrooms=2, sqft_living=1800, sqft_lot=5000,
        floors=1, waterfront=0, view=0, condition=3, grade=7,
        yr_built=1995, yr_renovated=0, zipcode=98003,
        lat=47.5, long=-122.2
    )
    print(f"Estimated House Price: ${price:,.0f}")
