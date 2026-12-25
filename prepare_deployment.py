import json
import pandas as pd

from pathlib import Path
from features import engineer_features

BASE_DIR = Path(__file__).resolve().parent

df = pd.read_csv(
    BASE_DIR / "data" / "cleaned_car_data.csv"
)

vehicle_data = engineer_features(df)

vehicle_catalogue = {}

for brand in sorted(vehicle_data["brand"].unique()):
    cars = vehicle_data.loc[
        vehicle_data["brand"] == brand, "name"
    ]

    vehicle_catalogue[brand] = sorted(
        cars.unique().tolist()
    )

metadata = {
    "dataset_records": int(len(df)),
    "min_year": int(df["year"].min()),
    "max_year": int(df["year"].max()),
    "max_km_driven": int(df["km_driven"].max()),

    "fuel_types": sorted(df["fuel"].unique().tolist()),

    "transmission_types": sorted(
        df["transmission"].unique().tolist()
    ),

    "seller_types": sorted(
        df["seller_type"].unique().tolist()
    ),

    "owner_types": sorted(
        df["owner"].unique().tolist()
    ),

    "average_selling_price": float(
        df["selling_price"].mean()
    ),

    "median_selling_price": float(
        df["selling_price"].median()
    ),

    "average_km_driven": float(
        df["km_driven"].mean()
    ),

    "vehicle_catalogue": vehicle_catalogue,

    "dataset_source": {
        "name": "Vehicle dataset",
        "author": "Nehal Birla and collaborators",
        "url": (
            "https://www.kaggle.com/datasets/"
            "nehalbirla/vehicle-dataset-from-cardekho"
        ),
        "database_license": "ODbL v1.0",
        "contents_license": "DbCL v1.0"
    }
}

output_path = (
    BASE_DIR / "models" / "deployment_metadata.json"
)

with open(output_path, "w", encoding="utf-8") as file:
    json.dump(metadata, file, indent=4, ensure_ascii=False)

print("Deployment metadata generated successfully!")
print("Dataset records:", len(df))
print("Total brands:", len(vehicle_catalogue))
print("File saved:", output_path)
print("File size:", output_path.stat().st_size, "bytes")