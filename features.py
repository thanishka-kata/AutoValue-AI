
import pandas as pd

REFERENCE_YEAR = 2020


def extract_model(name):

    words = str(name).strip().split()

    if len(words) < 2:
        return "Unknown"

    brand = words[0]

    # Handle multi-word manufacturer names
    if name.startswith("Land Rover"):
        brand = "Land Rover"
        words = ["Land Rover"] + words[2:]

    model = words[1]

    # Handle common multi-word model families
    multi_word_models = [
        "Swift Dzire",
        "Wagon R",
        "Alto 800",
        "Alto K10",
        "Grand i10",
        "Elite i20",
        "New Safari",
        "Range Rover"
    ]

    remaining_name = " ".join(words[1:])

    for family in multi_word_models:
        if remaining_name.startswith(family):
            model = family
            break

    return f"{brand} {model}"


def engineer_features(df):

    df = df.copy()

    df["brand"] = df["name"].str.split().str[0]

    df.loc[
        df["name"].str.startswith("Land Rover"),
        "brand"
    ] = "Land Rover"

    df["car_model"] = df["name"].apply(extract_model)

    df["car_age"] = (
        REFERENCE_YEAR - df["year"]
    ).clip(lower=0)

    df["annual_km"] = (
        df["km_driven"] /
        df["car_age"].clip(lower=1)
    )

    return df
