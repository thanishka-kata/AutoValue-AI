
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

# Project paths
BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "data" / "car_data.csv"
OUTPUT_DIR = BASE_DIR / "outputs"

OUTPUT_DIR.mkdir(exist_ok=True)

sns.set_theme(style="whitegrid")

# 1. Load dataset
df = pd.read_csv(DATA_PATH)

print("=" * 60)
print("AUTOVALUE AI - EXPLORATORY DATA ANALYSIS")
print("=" * 60)

# 2. Dataset overview
print("\nFirst 5 records:")
print(df.head())

print("\nDataset shape:", df.shape)

print("\nDataset information:")
df.info()

# 3. Missing values
print("\nMissing values:")
print(df.isnull().sum())

# 4. Duplicate detection
print("\nDuplicate records:", df.duplicated().sum())

# 5. Data cleaning
df = df.drop_duplicates().copy()
df = df.dropna().copy()

df = df[
    (df["selling_price"] > 0) &
    (df["km_driven"] >= 0) &
    (df["year"] > 1900) &
    (df["year"] <= 2026)
].copy()

print("\nShape after cleaning:", df.shape)

# 6. Feature engineering
df["brand"] = df["name"].str.split().str[0]

# 7. Statistical analysis
print("\nStatistical summary:")
print(df.describe())

print("\nFuel type distribution:")
print(df["fuel"].value_counts())

print("\nTransmission distribution:")
print(df["transmission"].value_counts())

print("\nTop 10 car brands:")
print(df["brand"].value_counts().head(10))

# 8. Selling price distribution
plt.figure(figsize=(10, 6))
sns.histplot(df["selling_price"], bins=40, kde=True)
plt.title("Distribution of Used Car Selling Prices")
plt.xlabel("Selling Price (INR)")
plt.ylabel("Number of Cars")
plt.tight_layout()
plt.savefig(OUTPUT_DIR / "price_distribution.png", dpi=200)
plt.close()

# 9. Fuel type distribution
plt.figure(figsize=(9, 6))
sns.countplot(
    data=df,
    x="fuel",
    order=df["fuel"].value_counts().index
)
plt.title("Distribution of Fuel Types")
plt.xlabel("Fuel Type")
plt.ylabel("Number of Cars")
plt.tight_layout()
plt.savefig(OUTPUT_DIR / "fuel_distribution.png", dpi=200)
plt.close()

# 10. Transmission distribution
plt.figure(figsize=(8, 5))
sns.countplot(data=df, x="transmission")
plt.title("Transmission Type Distribution")
plt.xlabel("Transmission")
plt.ylabel("Number of Cars")
plt.tight_layout()
plt.savefig(OUTPUT_DIR / "transmission_distribution.png", dpi=200)
plt.close()

# 11. Manufacturing year vs selling price
plt.figure(figsize=(10, 6))
sns.scatterplot(
    data=df,
    x="year",
    y="selling_price",
    alpha=0.5
)
plt.title("Manufacturing Year vs Selling Price")
plt.xlabel("Manufacturing Year")
plt.ylabel("Selling Price (INR)")
plt.tight_layout()
plt.savefig(OUTPUT_DIR / "year_vs_price.png", dpi=200)
plt.close()

# 12. Kilometers driven vs selling price
plt.figure(figsize=(10, 6))
sns.scatterplot(
    data=df,
    x="km_driven",
    y="selling_price",
    alpha=0.5
)
plt.title("Kilometers Driven vs Selling Price")
plt.xlabel("Kilometers Driven")
plt.ylabel("Selling Price (INR)")
plt.tight_layout()
plt.savefig(OUTPUT_DIR / "km_vs_price.png", dpi=200)
plt.close()

# 13. Top 10 car brands
plt.figure(figsize=(10, 6))
sns.countplot(
    data=df,
    y="brand",
    order=df["brand"].value_counts().head(10).index
)
plt.title("Top 10 Car Brands in the Dataset")
plt.xlabel("Number of Cars")
plt.ylabel("Car Brand")
plt.tight_layout()
plt.savefig(OUTPUT_DIR / "top_brands.png", dpi=200)
plt.close()

# 14. Correlation heatmap
plt.figure(figsize=(8, 6))

numeric_data = df.select_dtypes(include=np.number)

sns.heatmap(
    numeric_data.corr(),
    annot=True,
    cmap="coolwarm",
    fmt=".2f"
)

plt.title("Correlation Heatmap")
plt.tight_layout()
plt.savefig(OUTPUT_DIR / "correlation_heatmap.png", dpi=200)
plt.close()

# 15. Save cleaned dataset
df.to_csv(BASE_DIR / "data" / "cleaned_car_data.csv", index=False)

print("\n" + "=" * 60)
print("EDA COMPLETED SUCCESSFULLY!")
print("Cleaned dataset saved in data folder.")
print("7 visualizations saved in outputs folder.")
print("=" * 60)
 