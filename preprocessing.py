import pandas as pd


def preprocess(raw, feature_columns):
    """Turn raw policy rows into the columns the model was trained on."""
    data = raw.drop(columns=["policy_id", "is_claim"], errors="ignore").copy()
    data["max_torque"] = data["max_torque"].str.extract(r"([\d.]+)")[0].astype(float)
    data["max_power"] = data["max_power"].str.extract(r"([\d.]+)")[0].astype(float)
    data = data.replace({"Yes": 1, "No": 0})
    data = pd.get_dummies(data, dtype=int)
    return data.reindex(columns=feature_columns, fill_value=0)
