import numpy as np
import pandas as pd

np.random.seed(42)
n = 1000

bedrooms = np.random.randint(1, 6, n)
bathrooms = np.random.randint(1, 4, n)
sqft_living = np.random.randint(500, 5000, n)
sqft_lot = np.random.randint(1000, 15000, n)
floors = np.random.choice([1, 1.5, 2, 2.5, 3], n)
waterfront = np.random.choice([0, 1], n, p=[0.9, 0.1])
view = np.random.randint(0, 5, n)
condition = np.random.randint(1, 6, n)
grade = np.random.randint(4, 13, n)
yr_built = np.random.randint(1900, 2023, n)
yr_renovated = np.where(np.random.rand(n) < 0.15, np.random.randint(1980, 2023, n), 0)
zipcode = np.random.choice([98001, 98002, 98003, 98004, 98005, 98006, 98007, 98008], n)
lat = np.random.uniform(47.1, 47.8, n)
long = np.random.uniform(-122.5, -121.3, n)

price = (
    sqft_living * 150
    + bedrooms * 10000
    + bathrooms * 15000
    + floors * 5000
    + waterfront * 200000
    + view * 8000
    + condition * 5000
    + grade * 12000
    + (2023 - yr_built) * (-500)
    + np.where(yr_renovated > 0, 30000, 0)
    + np.random.normal(0, 25000, n)
)
price = np.clip(price, 75000, 2000000).astype(int)

df = pd.DataFrame({
    'id': range(1, n+1),
    'price': price,
    'bedrooms': bedrooms,
    'bathrooms': bathrooms,
    'sqft_living': sqft_living,
    'sqft_lot': sqft_lot,
    'floors': floors,
    'waterfront': waterfront,
    'view': view,
    'condition': condition,
    'grade': grade,
    'yr_built': yr_built,
    'yr_renovated': yr_renovated,
    'zipcode': zipcode,
    'lat': lat,
    'long': long,
})

df.to_csv('house_data.csv', index=False)
print(f"Dataset created with {len(df)} rows.")
print(df.head())
