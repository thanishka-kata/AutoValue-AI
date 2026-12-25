# Dataset-Derived Resources

## Original Source

Vehicle dataset by Nehal Birla and collaborators.

Source:
https://www.kaggle.com/datasets/nehalbirla/vehicle-dataset-from-cardekho

Database License: ODbL v1.0
https://opendatacommons.org/licenses/odbl/1-0/

Contents License: DbCL v1.0
https://opendatacommons.org/licenses/dbcl/1-0/

## Derived Metadata

deployment_metadata.json contains vehicle categories,
model names and aggregate statistics derived from
the cleaned source dataset.

The derived database is made available under ODbL v1.0,
with source contents subject to DbCL v1.0.

## Reproduction

Download CAR DETAILS FROM CAR DEKHO.csv from the
original source and save it as data/car_data.csv.

Run:
1. python eda.py
2. python prepare_deployment.py

## Trained Model

optimized_car_price_model.joblib is a trained
Linear Regression pipeline derived from the
historical vehicle dataset.

Training methodology is provided in
train_optimized.py and features.py.

Predictions are educational estimates and are
not professional vehicle valuations.