import numpy as np
import pandas as pd

NUMBER = r"(\d+(?:\.\d+)?)"
RAW_COLUMNS = [
    "name", "year", "km_driven", "fuel", "seller_type", "transmission",
    "owner", "mileage", "engine", "max_power", "torque", "seats",
]


def parse_cars(frame):
    frame = frame.copy()
    for column in ["mileage", "engine", "max_power"]:
        frame[column] = frame[column].astype("string").str.extract(NUMBER, expand=False).astype(float)
    torque = frame["torque"].astype("string").str.lower().str.replace(",", "", regex=False)
    numbers = torque.str.findall(NUMBER)
    frame["max_torque_rpm"] = numbers.map(
        lambda values: max(map(float, values[1:])) if isinstance(values, list) and len(values) > 1 else np.nan
    )
    frame["torque"] = torque.str.extract(NUMBER, expand=False).astype(float)
    frame.loc[torque.str.contains(r"kg\s*[-.]?\s*m|kgf", na=False), "torque"] *= 9.80665
    return frame


def model_features(frame, engineered=False):
    x = parse_cars(frame[RAW_COLUMNS])
    name = x["name"].astype("string").str.lower().str.split()
    x["name"] = name.str[0].astype(object)
    x["seats"] = x["seats"].astype("string").astype(object).replace({pd.NA: np.nan})
    if engineered:
        x["model_name"] = name.str[:2].str.join(" ").astype(object)
        x["year_squared"] = (x["year"] - 2010) ** 2
        x["log_km"] = np.log1p(x["km_driven"].clip(lower=0))
        x["power_per_litre"] = x["max_power"] / (x["engine"].where(x["engine"] > 0) / 1000)
        x["older_owner"] = x["owner"].isin(["Third Owner", "Fourth & Above Owner"]).astype(int)
        x["power_squared"] = x["max_power"] ** 2
    return x.replace({pd.NA: np.nan})
