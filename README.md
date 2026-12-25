
# 🚘 AutoValue AI

[![Live Demo](https://img.shields.io/badge/Live%20Demo-Streamlit-FF4B4B?logo=streamlit&logoColor=white)](https://autovalue-ai-thanishka.streamlit.app)

Machine learning-powered used car price prediction and vehicle data analytics application built using Python, Scikit-learn and Streamlit.

![Python](https://img.shields.io/badge/Python-3.13-blue)
![Scikit-learn](https://img.shields.io/badge/Scikit--learn-ML-orange)
![Streamlit](https://img.shields.io/badge/Streamlit-Framework-red)
![R2 Score](https://img.shields.io/badge/R²-0.8188-green)
![Status](https://img.shields.io/badge/Status-Prototype-purple)

## 📌 Project Overview

AutoValue AI is an end-to-end machine learning prototype designed to estimate used car selling prices using historical vehicle data.

The application combines exploratory data analysis, feature engineering, regression models, hyperparameter optimization and an interactive Streamlit dashboard.

## ✨ Key Features

- Machine learning-based used car price prediction
- Interactive vehicle valuation interface
- Exploratory data analysis dashboard
- Automated feature engineering
- Multiple regression model comparison
- Hyperparameter optimization using GridSearchCV
- Five-fold cross-validation
- Historical vehicle data visualization
- Model performance evaluation

## 🖥️ Application Preview

![Homepage](screenshots/homepage.jpeg)

## 🛠️ Technologies Used

| Technology | Purpose |
|---|---|
| Python | Core programming |
| Pandas | Data manipulation |
| NumPy | Numerical operations |
| Scikit-learn | Machine learning |
| Matplotlib | Data visualization |
| Seaborn | Statistical visualization |
| Streamlit | Interactive web application |
| Joblib | Model serialization |

## 🏗️ System Architecture

```mermaid
flowchart TD
    A[Historical Vehicle Dataset] --> B[Data Cleaning]
    B --> C[Exploratory Data Analysis]
    B --> D[Feature Engineering]
    D --> E[Train-Test Split]
    E --> F[Preprocessing Pipeline]
    F --> G[Model Training]
    G --> H[Hyperparameter Optimization]
    H --> I[Cross-Validation]
    I --> J[Model Selection and Evaluation]
    J --> K[Model Serialization]
    K --> L[Streamlit Dashboard]
    M[User Vehicle Details] --> L
    L --> N[Estimated Selling Price]
```

## 📊 Dataset Information

| Description | Records |
|---|---:|
| Original dataset | 4,340 |
| Missing values | 0 |
| Duplicate records removed | 763 |
| Cleaned dataset | 3,577 |
| Training records | 2,861 |
| Testing records | 716 |

### Dataset Attributes

- Car name
- Manufacturing year
- Selling price
- Kilometers driven
- Fuel type
- Seller type
- Transmission
- Ownership history

### Dataset Source

- **Dataset:** Vehicle dataset
- **Platform:** Kaggle
- **Published by:** Nehal Birla and collaborators
- **Dataset version:** Version 4
- **Original file:** CAR DETAILS FROM CAR DEKHO.csv
- **Original records:** 4,340
- **Attributes:** 8
- **Database License:** [Open Database License (ODbL) v1.0](https://opendatacommons.org/licenses/odbl/1-0/)
- **Contents License:** [Database Contents License (DbCL) v1.0](https://opendatacommons.org/licenses/dbcl/1-0/)

[Download Original Dataset](https://www.kaggle.com/datasets/nehalbirla/vehicle-dataset-from-cardekho)

The dataset is used for educational and machine
learning purposes.

The original dataset is not redistributed in
this repository.

#### Dataset Preparation

1. Download the dataset from Kaggle.
2. Extract the downloaded ZIP file.
3. Locate CAR DETAILS FROM CAR DEKHO.csv.
4. Rename the file to car_data.csv.
5. Place it inside the data/ directory.

### Dataset-Derived Outputs and Licensing
The dataset license is separate from the licensing
of the project's independently developed source code.
Original dataset:
https://www.kaggle.com/datasets/nehalbirla/vehicle-dataset-from-cardekho

Database license:
https://opendatacommons.org/licenses/odbl/1-0/

Contents license:
https://opendatacommons.org/licenses/dbcl/1-0/

Derivative databases generated from the original
dataset are subject to ODbL v1.0.

The data cleaning, feature engineering and
transformation methods are provided in the following
source files:

- eda.py
- features.py
- train_model.py
- train_optimized.py
- app.py

These methods are available free of charge for
reproducing the dataset transformations locally.

The dataset license is separate from the licensing
of the project's independently developed source code.Select-String -Path eda.py,features.py,train_model.py,train_optimized.py,app.py -Pattern 'read_csv|drop_duplicates|dropna|train_test_split|random_state|to_csv'

## ⚙️ Feature Engineering

The following techniques were implemented to improve model performance:

- Car brand extraction
- Car model family extraction
- Vehicle age calculation
- Average annual kilometer usage
- Rare category grouping
- One-hot encoding
- Numerical feature scaling
- Log transformation of the target variable

Vehicle age is calculated using 2020 as the assumed reference year for the historical dataset.

## 🤖 Machine Learning Algorithms

### Linear Regression

A regression algorithm that estimates selling prices by modeling relationships between vehicle characteristics and the target variable.

### Random Forest Regressor

An ensemble learning algorithm that combines predictions from multiple decision trees.

### Gradient Boosting Regressor

An ensemble learning algorithm that sequentially improves predictions by correcting previous model errors.

## 📈 Baseline Model Performance

| Model | MAE (INR) | RMSE (INR) | R² |
|---|---:|---:|---:|
| Linear Regression | 179,643.03 | 384,722.33 | 0.5405 |
| Random Forest | 156,284.62 | 358,593.43 | 0.6008 |

## 🚀 Model Optimization

The optimized training pipeline incorporates:

- GridSearchCV
- Five-fold cross-validation
- Hyperparameter tuning
- Advanced feature engineering
- Target transformation
- RMSE-based model selection

## 🏆 Optimized Model Performance

> Contains information derived from the
> [Vehicle dataset](https://www.kaggle.com/datasets/nehalbirla/vehicle-dataset-from-cardekho),
> available under the
> [Open Database License (ODbL) v1.0](https://opendatacommons.org/licenses/odbl/1-0/).


| Model | CV RMSE (INR) | Test MAE (INR) | Test RMSE (INR) | Test R² |
|---|---:|---:|---:|---:|
| Linear Regression | 234,975.38 | 97,208.34 | 241,592.98 | 0.8188 |
| Gradient Boosting | 235,046.55 | 112,786.07 | 276,475.91 | 0.7627 |
| Random Forest | 259,316.98 | 120,332.77 | 331,587.43 | 0.6587 |

### Selected Model: Linear Regression

Linear Regression achieved the lowest cross-validation RMSE among the evaluated configurations.

### Performance Improvements

| Metric | Baseline LR | Optimized LR |
|---|---:|---:|
| R² | 0.5405 | 0.8188 |
| MAE | ₹179,643 | ₹97,208 |
| RMSE | ₹384,722 | ₹241,593 |

- R² improvement: 0.2783
- MAE reduction: approximately 45.89%
- RMSE reduction: approximately 37.20%

These results are based on the project's experimental evaluation and have not been independently validated.

An R² score of 0.8188 indicates explained variance on the test dataset, not percentage prediction accuracy.

![Model Performance](screenshots/model_performance.png)

### Model Comparison

![Model Comparison](outputs/optimized_model_comparison.png)

### Actual vs Predicted Prices

![Actual vs Predicted](outputs/optimized_actual_vs_predicted.png)

## 📉 Exploratory Data Analysis

> Contains information derived from the
> [Vehicle dataset](https://www.kaggle.com/datasets/nehalbirla/vehicle-dataset-from-cardekho),
> available under the
> [Open Database License (ODbL) v1.0](https://opendatacommons.org/licenses/odbl/1-0/).

### Data Insights Dashboard

Data source: Vehicle dataset — Nehal Birla et al., Kaggle
Database license: ODbL v1.0

![EDA](screenshots/data_insights/eda.jpeg)


### Selling Price Distribution

![Price Distribution](screenshots/data_insights/price_distribution.jpeg)

### Fuel Type Distribution

![Fuel Distribution](screenshots/data_insights/fuel_type_distribution.jpeg)

### Top Car Brands

![Top Brands](screenshots/data_insights/top_car_brands.jpeg)

### Transmission Distribution

![Transmission](screenshots/data_insights/transmission_distribution.jpeg)

### Manufacturing Year vs Price

![Year vs Price](screenshots/data_insights/year_vs_price.jpeg)

### Correlation Heatmap

![Heatmap](screenshots/data_insights/heatmap.jpeg)

## 🚗 Sample Predictions

> Contains information derived from the
> [Vehicle dataset](https://www.kaggle.com/datasets/nehalbirla/vehicle-dataset-from-cardekho),
> available under the
> [Open Database License (ODbL) v1.0](https://opendatacommons.org/licenses/odbl/1-0/).


### Hyundai i20 Sportz 1.2

| Attribute | Value |
|---|---|
| Manufacturing Year | 2017 |
| Kilometers Driven | 45,000 |
| Transmission | Manual |
| Seller Type | Individual |
| Ownership | First Owner |
| Estimated Price | ₹573,259 |

![Hyundai Prediction](screenshots/predictions/hyundai.jpeg)

### Maruti Swift Dzire VDI

| Attribute | Value |
|---|---|
| Manufacturing Year | 2015 |
| Kilometers Driven | 70,000 |
| Transmission | Manual |
| Seller Type | Individual |
| Ownership | Second Owner |
| Estimated Price | ₹451,007 |

![Maruti Prediction](screenshots/predictions/maruti.jpeg)

These are model-generated estimates, not verified market valuations.

## 📂 Project Structure

```text
AutoValue-AI/
│
├── .streamlit/
│   └── config.toml
├── data/                 # Created locally
├── models/
│   └── model_metadata.json
├── outputs/
│   ├── ATTRIBUTION.md
│   └── Generated analytical outputs
├── screenshots/
│   ├── data_insights/
│   ├── predictions/
│   ├── homepage.jpeg
│   └── model_performance.png
│
├── add_attribution.py
├── app.py
├── eda.py
├── features.py
├── train_model.py
├── train_optimized.py
├── requirements.txt
├── .gitignore
└── README.md
```
## 💻 Installation and Execution

### 1. Clone the repository

```bash
git clone https://github.com/thanishka-kata/AutoValue-AI.git
cd AutoValue-AI
```

### 2. Create a virtual environment

```bash
python -m venv .venv
```

### 3. Install dependencies

**Windows:**

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

**Linux or macOS:**

```bash
.venv/bin/python -m pip install -r requirements.txt
```

### 4. Prepare the dataset

Obtain the original dataset and place it at:

```text
data/car_data.csv
```

Create the `data`, `models` and `outputs`
directories if they do not exist.

### 5. Run the machine learning pipeline

**Windows:**

```powershell
.\.venv\Scripts\python.exe eda.py
.\.venv\Scripts\python.exe train_model.py
.\.venv\Scripts\python.exe train_optimized.py
```

**Linux or macOS:**

```bash
.venv/bin/python eda.py
.venv/bin/python train_model.py
.venv/bin/python train_optimized.py
```

### 6. Launch the application

**Windows:**

```powershell
.\.venv\Scripts\python.exe -m streamlit run app.py
```

**Linux or macOS:**

```bash
.venv/bin/python -m streamlit run app.py
```

Open the application in your browser:

http://localhost:8501

> Dataset and trained model files are excluded
> from version control. They must be obtained
> or generated locally before running the
> application.

## ⚠️ Limitations

- Historical data may not reflect current market prices.
- Vehicle age uses 2020 as an assumed reference year.
- Car model family extraction is heuristic.
- Vehicle condition and accident history are unavailable.
- Rare vehicle categories may produce unreliable estimates.
- Model evaluation is exploratory and not independently validated.
- Predictions are not professional vehicle valuations.

## 🔮 Future Enhancements

- Integration with current vehicle market data
- Additional vehicle condition features
- Explainable AI using SHAP
- Prediction uncertainty estimation
- REST API integration using FastAPI
- Cloud deployment
- Expanded dataset coverage

## 🎓 Skills Demonstrated

- Machine Learning
- Regression Analysis
- Exploratory Data Analysis
- Data Preprocessing
- Feature Engineering
- Hyperparameter Optimization
- Cross-Validation
- Model Evaluation
- Python Application Development
- Interactive Dashboard Development

## 👩‍💻 Developer

**Kata Thanishka**

B.Tech Computer Science and Engineering  
Artificial Intelligence and Machine Learning

GitHub: [thanishka-kata](https://github.com/thanishka-kata)

---

AutoValue AI | Machine Learning | Data Science | Vehicle Analytics
