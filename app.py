
import streamlit as st
import pandas as pd
import joblib
import json

from pathlib import Path
from features import engineer_features

# --------------------------------------------------
# Page configuration
# --------------------------------------------------

st.set_page_config(
    page_title="AutoValue AI",
    page_icon="🚘",
    layout="wide"
)

# --------------------------------------------------
# Project paths
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent

MODEL_DIR = BASE_DIR / "models"
OUTPUT_DIR = BASE_DIR / "outputs"

# --------------------------------------------------
# Load resources
# --------------------------------------------------

@st.cache_resource
def load_model():
    return joblib.load(
        MODEL_DIR / "optimized_car_price_model.joblib"
    )


@st.cache_data
def load_deployment_metadata():
    with open(MODEL_DIR / "deployment_metadata.json", encoding="utf-8") as file:
        return json.load(file)


@st.cache_data
def load_metadata():
    with open(
        MODEL_DIR / "model_metadata.json",
        encoding="utf-8"
    ) as file:
        return json.load(file)


try:
    model = load_model()
    deployment = load_deployment_metadata()
    metadata = load_metadata()

except Exception as error:
    st.error(f"Unable to load project files: {error}")
    st.info(
        "Required model and deployment metadata files are missing or incompatible. "
        "See the project README for setup instructions."
    )
    st.stop()

metrics = metadata["metrics"]

# --------------------------------------------------
# Custom styling
# --------------------------------------------------

st.markdown("""
<style>

.block-container {
    padding-top: 2rem;
    padding-bottom: 2rem;
}

[data-testid="stMetric"] {
    background-color: rgba(128, 128, 128, 0.08);
    border: 1px solid rgba(128, 128, 128, 0.2);
    padding: 18px;
    border-radius: 12px;
}

.stButton > button {
    width: 100%;
    border-radius: 10px;
    font-weight: 600;
}

.prediction-box {
    background: rgba(34, 197, 94, 0.08);
    border: 1px solid #22c55e;
    border-radius: 15px;
    padding: 25px;
    text-align: center;
    margin-top: 20px;
}

.prediction-price {
    font-size: 42px;
    font-weight: bold;
    color: #22c55e;
}

</style>
""", unsafe_allow_html=True)

# --------------------------------------------------
# Sidebar
# --------------------------------------------------

with st.sidebar:

    st.title("🚘 AutoValue AI")

    st.caption(
        "Machine Learning Powered Vehicle Valuation"
    )

    st.divider()

    st.subheader("Project Overview")

    st.write(
        "Predict used car selling prices using "
        "machine learning and historical vehicle data."
    )

    st.divider()

    st.subheader("Selected Model")

    st.success(metadata["model_name"])

    st.metric(
        "Test R² Score",
        f'{metrics["R2"]:.4f}'
    )

    st.divider()

    st.subheader("Technologies")

    st.markdown("""
    - Python
    - Pandas
    - NumPy
    - Scikit-learn
    - Matplotlib
    - Seaborn
    - Streamlit
    """)

    st.divider()

    st.caption("Developed by Kata Thanishka")

# --------------------------------------------------
# Main heading
# --------------------------------------------------

st.title("🚘 AutoValue AI")

st.caption(
    "Intelligent used car price prediction, "
    "data analytics and machine learning evaluation"
)

st.divider()

# --------------------------------------------------
# Overview metrics
# --------------------------------------------------

col1, col2, col3, col4 = st.columns(4)

col1.metric(
    "Dataset Records",
    f"{deployment['dataset_records']:,}"
)

col2.metric(
    "Test R² Score",
    f'{metrics["R2"]:.4f}'
)

col3.metric(
    "Models Compared",
    "3"
)

col4.metric(
    "Mean Absolute Error",
    f'₹{metrics["MAE"]:,.0f}'
)

st.divider()

# --------------------------------------------------
# Navigation tabs
# --------------------------------------------------

tab1, tab2, tab3, tab4 = st.tabs([
    "🚗 Price Prediction",
    "📊 Data Insights",
    "📈 Model Performance",
    "ℹ️ About Project"
])

# --------------------------------------------------
# TAB 1 - Price Prediction
# --------------------------------------------------

with tab1:

    st.header("Estimate Your Car's Selling Price")

    st.write(
        "Enter the vehicle details to generate "
        "a model-based price estimate."
    )

    vehicle_catalogue = deployment["vehicle_catalogue"]

    left, right = st.columns(2)

    with left:

        brand = st.selectbox(
            "Car Brand",
            sorted(
                vehicle_catalogue.keys()
            )
        )

        available_cars = vehicle_catalogue[brand]

        car_name = st.selectbox(
            "Car Model",
            sorted(available_cars)
        )

        year = st.number_input(
            "Manufacturing Year",
            min_value=int(deployment["min_year"]),
            max_value=int(deployment["max_year"]),
            value=2015,
            step=1
        )

        km_driven = st.number_input(
            "Kilometers Driven",
            min_value=1,
            max_value=int(deployment["max_km_driven"]),
            value=50000,
            step=1000
        )

    with right:

        fuel = st.selectbox(
            "Fuel Type",
            sorted(deployment["fuel_types"])
        )

        transmission = st.selectbox(
            "Transmission",
            sorted(deployment["transmission_types"])
        )

        seller_type = st.selectbox(
            "Seller Type",
            sorted(deployment["seller_types"])
        )

        owner = st.selectbox(
            "Ownership",
            sorted(deployment["owner_types"])
        )

    st.divider()

    if st.button(
        "🚀 Predict Car Price",
        type="primary"
    ):

        try:

            input_data = pd.DataFrame([{
                "name": car_name,
                "year": year,
                "km_driven": km_driven,
                "fuel": fuel,
                "seller_type": seller_type,
                "transmission": transmission,
                "owner": owner
            }])

            input_data = engineer_features(
                input_data
            )

            selected_features = metadata["features"]

            prediction = model.predict(
                input_data[selected_features]
            )[0]

            if prediction <= 0 or not (
                float("-inf") < prediction < float("inf")
            ):
                st.warning(
                    "The model produced an invalid estimate."
                )

            else:

                st.markdown(
                    f"""
                    <div class="prediction-box">
                        <h3>Estimated Selling Price</h3>
                        <div class="prediction-price">
                            ₹{prediction:,.0f}
                        </div>
                        <p>
                            Historical-data model estimate
                        </p>
                    </div>
                    """,
                    unsafe_allow_html=True
                )

                st.success(
                    "Prediction generated successfully!"
                )

                st.subheader("Vehicle Summary")

                st.dataframe(
                    pd.DataFrame({
                        "Feature": [
                            "Car Model",
                            "Manufacturing Year",
                            "Kilometers Driven",
                            "Fuel Type",
                            "Transmission",
                            "Seller Type",
                            "Ownership"
                        ],
                        "Value": [
                            car_name,
                            str(year),
                            f"{km_driven:,}",
                            fuel,
                            transmission,
                            seller_type,
                            owner
                        ]
                    }),
                    hide_index=True,
                    width="stretch"
                )

        except Exception as error:
            st.error(
                f"Prediction failed: {error}"
            )

    st.info(
        "This prototype uses historical vehicle data "
        "with manufacturing years up to 2020. "
        "Predictions are not verified current market valuations."
    )

# --------------------------------------------------
# TAB 2 - Data Insights
# --------------------------------------------------

with tab2:

    st.header("Exploratory Data Analysis")

    st.write(
        "Explore the distribution and relationships "
        "within the cleaned vehicle dataset."
    )

    c1, c2, c3 = st.columns(3)

    c1.metric(
        "Average Selling Price",
        f'₹{deployment["average_selling_price"]:,.0f}'
    )

    c2.metric(
        "Median Selling Price",
        f'₹{deployment["median_selling_price"]:,.0f}'
    )

    c3.metric(
        "Average Distance Driven",
        f'{deployment["average_km_driven"]:,.0f} km'
    )

    st.divider()

    charts = [
        ("Price Distribution",
         "price_distribution.png"),

        ("Fuel Type Distribution",
         "fuel_distribution.png"),

        ("Transmission Distribution",
         "transmission_distribution.png"),

        ("Top Car Brands",
         "top_brands.png"),

        ("Manufacturing Year vs Price",
         "year_vs_price.png"),

        ("Kilometers Driven vs Price",
         "km_vs_price.png"),

        ("Correlation Heatmap",
         "correlation_heatmap.png")
    ]

    for i in range(0, len(charts), 2):

        columns = st.columns(2)

        for column, chart in zip(
            columns, charts[i:i+2]
        ):

            title, filename = chart

            with column:

                st.subheader(title)

                image_path = OUTPUT_DIR / filename

                if image_path.exists():
                    st.image(
                        str(image_path),
                        width="stretch"
                    )

    st.divider()

    with st.expander("Dataset Source and Attribution"):
        st.write("Vehicle dataset by Nehal Birla and collaborators, sourced from Kaggle.")
        st.markdown("[Original dataset](https://www.kaggle.com/datasets/nehalbirla/vehicle-dataset-from-cardekho)")
        st.markdown("Database: [ODbL v1.0](https://opendatacommons.org/licenses/odbl/1-0/). Contents: [DbCL v1.0](https://opendatacommons.org/licenses/dbcl/1-0/).")
        st.write("This demo uses derived statistics and a vehicle catalogue. See the repository README for cleaning and reproduction instructions.")

# --------------------------------------------------
# TAB 3 - Model Performance
# --------------------------------------------------

with tab3:

    st.header("Machine Learning Evaluation")

    st.success(
        f'Selected Model: {metadata["model_name"]}'
    )

    m1, m2, m3, m4 = st.columns(4)

    m1.metric(
        "R² Score",
        f'{metrics["R2"]:.4f}'
    )

    m2.metric(
        "MAE",
        f'₹{metrics["MAE"]:,.0f}'
    )

    m3.metric(
        "RMSE",
        f'₹{metrics["RMSE"]:,.0f}'
    )

    m4.metric(
        "CV RMSE",
        f'₹{metrics["CV_RMSE"]:,.0f}'
    )

    st.divider()

    st.subheader("Optimized Model Comparison")

    comparison_path = (
        OUTPUT_DIR /
        "optimized_model_comparison.csv"
    )

    if comparison_path.exists():

        comparison = pd.read_csv(
            comparison_path
        )

        st.dataframe(
            comparison.style.format({
                "CV_RMSE": "{:,.2f}",
                "MAE": "{:,.2f}",
                "MSE": "{:,.2f}",
                "RMSE": "{:,.2f}",
                "R2": "{:.4f}"
            }),
            width="stretch",
            hide_index=True
        )

        st.subheader("R² Score Comparison")

        st.bar_chart(
            comparison.set_index("Model")["R2"]
        )

    st.divider()

    c1, c2 = st.columns(2)

    with c1:

        st.subheader("Actual vs Predicted Prices")

        st.image(
            str(
                OUTPUT_DIR /
                "optimized_actual_vs_predicted.png"
            ),
            width="stretch"
        )

    with c2:

        st.subheader("RMSE Comparison")

        st.image(
            str(
                OUTPUT_DIR /
                "optimized_model_comparison.png"
            ),
            width="stretch"
        )

    st.divider()

    st.subheader("Baseline Feature Importance")

    st.caption(
        "Feature importance from the initial Random "
        "Forest model, not the selected Linear "
        "Regression model."
    )

    st.image(
        str(
            OUTPUT_DIR /
            "feature_importance.png"
        ),
        width="stretch"
    )

    st.warning(
        "R² measures explained variation, not prediction "
        "accuracy. The evaluation is exploratory because "
        "the earlier test split was reused during development."
    )

# --------------------------------------------------
# TAB 4 - About Project
# --------------------------------------------------

with tab4:

    st.header("About AutoValue AI")

    st.write(
        "AutoValue AI is an end-to-end machine learning "
        "prototype for estimating used car selling prices "
        "using historical vehicle characteristics."
    )

    st.subheader("Project Workflow")

    st.code("""
Dataset Collection
        |
Data Cleaning
        |
Exploratory Data Analysis
        |
Feature Engineering
        |
Data Preprocessing
        |
Model Training
        |
Hyperparameter Tuning
        |
Cross-Validation
        |
Model Evaluation
        |
Streamlit Application
    """, language="text")

    st.subheader("Machine Learning Algorithms")

    st.markdown("""
    - Linear Regression
    - Random Forest Regressor
    - Gradient Boosting Regressor
    """)

    st.subheader("Feature Engineering")

    st.markdown("""
    - Car brand extraction
    - Car model family extraction
    - Vehicle age calculation
    - Average annual kilometer usage
    - Rare category grouping
    - One-hot encoding
    - Numerical feature scaling
    - Log transformation of selling prices
    """)

    st.subheader("Model Optimization")

    st.markdown("""
    - GridSearchCV
    - Five-fold cross-validation
    - Hyperparameter tuning
    - RMSE-based model selection
    - MAE, MSE, RMSE and R² evaluation
    """)

    st.subheader("Dataset Information")

    st.write("Original records: 4,340")
    st.write("Duplicate records removed: 763")
    st.write(f"Cleaned records: {deployment['dataset_records']:,}")

    st.write(
        f'Training records: '
        f'{metadata["training_records"]:,}'
    )

    st.write(
        f'Testing records: '
        f'{metadata["testing_records"]:,}'
    )

    st.subheader("Limitations")

    st.markdown("""
    - Historical dataset may not reflect current prices.
    - Vehicle age uses 2020 as an assumed reference year.
    - Car model family extraction is heuristic.
    - Vehicle condition and accident history are unavailable.
    - Rare vehicle categories may have unreliable estimates.
    - Evaluation is exploratory, not independently validated.
    - Predictions should not be treated as professional valuations.
    """)

    st.subheader("Developer")

    st.write("Kata Thanishka")

    st.write(
        "B.Tech Computer Science and Engineering "
        "(Artificial Intelligence and Machine Learning)"
    )

    st.markdown(
        "[GitHub Profile]"
        "(https://github.com/thanishka-kata)"
    )

# --------------------------------------------------
# Footer
# --------------------------------------------------

st.divider()

st.caption(
    "AutoValue AI | Machine Learning & Data Analytics "
    "| Developed by Kata Thanishka"
)
