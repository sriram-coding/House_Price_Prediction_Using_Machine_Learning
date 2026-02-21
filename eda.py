"""
Exploratory Data Analysis — House Price Dataset
"""
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
import os

os.makedirs('../plots', exist_ok=True)

df = pd.read_csv('../data/house_data.csv')

print("="*60)
print("EXPLORATORY DATA ANALYSIS")
print("="*60)
print(f"\nShape: {df.shape}")
print(f"\nMissing Values:\n{df.isnull().sum()}")
print(f"\nData Types:\n{df.dtypes}")
print(f"\nDescriptive Stats:\n{df.describe()}")

# Price Distribution
fig, axes = plt.subplots(1, 2, figsize=(13, 5))
axes[0].hist(df['price'], bins=50, color='steelblue', edgecolor='white')
axes[0].set_title('Price Distribution')
axes[0].set_xlabel('Price ($)')
axes[1].hist(np.log1p(df['price']), bins=50, color='salmon', edgecolor='white')
axes[1].set_title('Log(Price) Distribution')
axes[1].set_xlabel('log(Price)')
plt.tight_layout()
plt.savefig('../plots/price_distribution.png', dpi=120, bbox_inches='tight')
plt.close()

# Price vs Key Features
fig, axes = plt.subplots(2, 3, figsize=(15, 9))
pairs = [('sqft_living','price'), ('grade','price'), ('bedrooms','price'),
         ('bathrooms','price'), ('condition','price'), ('view','price')]
for ax, (x, y) in zip(axes.flat, pairs):
    ax.scatter(df[x], df[y], alpha=0.3, color='steelblue', s=15)
    ax.set_xlabel(x)
    ax.set_ylabel(y)
    ax.set_title(f'{x} vs {y}')
plt.tight_layout()
plt.savefig('../plots/feature_vs_price.png', dpi=120, bbox_inches='tight')
plt.close()

# Boxplots
fig, axes = plt.subplots(1, 2, figsize=(14, 5))
df.boxplot(column='price', by='bedrooms', ax=axes[0])
axes[0].set_title('Price by Bedrooms')
df.boxplot(column='price', by='condition', ax=axes[1])
axes[1].set_title('Price by Condition')
plt.tight_layout()
plt.savefig('../plots/boxplots.png', dpi=120, bbox_inches='tight')
plt.close()

print("\n✅ EDA complete. Plots saved to plots/")
