import joblib
import pandas as pd
import streamlit as st

from preprocessing import preprocess

st.set_page_config(page_title="Car Insurance Claim Prediction", layout="wide")

INPUT_COLS = ["policy_tenure", "age_of_car", "age_of_policyholder",
              "area_cluster", "model"]
LIKELY = "Likely to claim"
POSSIBLE = "Possible claim"
UNLIKELY = "Unlikely to claim"


@st.cache_resource
def load_assets():
    """Load the trained model and lookup tables once."""
    model = joblib.load("models/xgb_model.joblib")
    columns = joblib.load("models/feature_columns.joblib")
    specs = joblib.load("models/car_specs.joblib")
    info = joblib.load("models/appinfo.joblib")
    return model, columns, specs, info


model, feature_columns, car_specs, info = load_assets()


def claim_band(score):
    """Convert a claim score into a claim prediction band."""
    if score >= 0.60:
        return LIKELY
    if score >= 0.50:
        return POSSIBLE
    return UNLIKELY


def short_problems(short):
    """Return a list of problems with a short-format input table."""
    problems = []
    if short[INPUT_COLS].isnull().any().any():
        problems.append("Some cells are empty. Fill every cell in each row.")
    bad_models = set(short["model"].dropna()) - set(car_specs.index)
    if bad_models:
        problems.append(f"Unknown car model(s): {sorted(bad_models)}")
    bad_areas = set(short["area_cluster"].dropna()) - set(info["area_density"])
    if bad_areas:
        problems.append(f"Unknown area cluster(s): {sorted(bad_areas)}")
    return problems


def add_car_specs(short):
    """Add population density and car specs to a short-format table."""
    full = short[INPUT_COLS].reset_index(drop=True).copy()
    full["population_density"] = full["area_cluster"].map(info["area_density"])
    specs = car_specs.loc[full["model"]].reset_index(drop=True)
    return pd.concat([full, specs], axis=1)


def score_rows(full):
    """Score full-format rows and add claim score and prediction columns."""
    features = preprocess(full, feature_columns)
    scores = model.predict_proba(features)[:, 1]
    out = full.copy()
    out["claim_score"] = scores.round(3)
    out["claim_prediction"] = [claim_band(s) for s in scores]
    return out


def show_results(out, download_name):
    """Show the summary, the results table and a download button."""
    st.subheader("Summary")
    counts = out["claim_prediction"].value_counts().reindex(
        [LIKELY, POSSIBLE, UNLIKELY], fill_value=0)
    c1, c2, c3 = st.columns(3)
    c1.metric(LIKELY, int(counts[LIKELY]))
    c2.metric(POSSIBLE, int(counts[POSSIBLE]))
    c3.metric(UNLIKELY, int(counts[UNLIKELY]))

    st.subheader("Results")
    show_cols = [c for c in ["policy_id"] + INPUT_COLS if c in out.columns]
    st.dataframe(out[show_cols + ["claim_score", "claim_prediction"]],
                 use_container_width=True)
    st.download_button("Download full results (CSV)",
                       out.to_csv(index=False), download_name, "text/csv")
    st.caption("The score ranks claim likelihood, it is not a probability. "
               "The overall claim rate in the data is about 6.4%.")


st.title("Car Insurance Claim Predictor")
tab_table, tab_upload = st.tabs(["Fill a table", "Upload a file"])

# ---------- Tab 1: fill a table ----------
with tab_table:
    st.write("Fill in the table. Use the + at the bottom to add more rows. "
             "Car specifications are filled in automatically from the car model.")
    first_area = sorted(info["area_density"])[0]
    start = pd.DataFrame({
        "policy_tenure": [0.5, 0.5, 0.5],
        "age_of_car": [0.1, 0.1, 0.1],
        "age_of_policyholder": [0.45, 0.45, 0.45],
        "area_cluster": [first_area] * 3,
        "model": [info["models"][0]] * 3,
    })
    t_lo, t_hi = info["ranges"]["policy_tenure"]
    c_lo, c_hi = info["ranges"]["age_of_car"]
    h_lo, h_hi = info["ranges"]["age_of_policyholder"]
    edited = st.data_editor(
        start,
        num_rows="dynamic",
        use_container_width=True,
        column_config={
            "policy_tenure": st.column_config.NumberColumn(
                "Policy tenure (normalized)", min_value=t_lo, max_value=t_hi),
            "age_of_car": st.column_config.NumberColumn(
                "Age of car (normalized)", min_value=c_lo, max_value=c_hi),
            "age_of_policyholder": st.column_config.NumberColumn(
                "Age of policyholder (normalized)", min_value=h_lo, max_value=h_hi),
            "area_cluster": st.column_config.SelectboxColumn(
                "Area cluster", options=sorted(info["area_density"]), required=True),
            "model": st.column_config.SelectboxColumn(
                "Car model", options=info["models"], required=True),
        },
    )
    if st.button("Predict claim", key="predict_table"):
        problems = short_problems(edited)
        if edited.empty:
            st.error("The table is empty. Add at least one row.")
        elif problems:
            for p in problems:
                st.error(p)
        else:
            show_results(score_rows(add_car_specs(edited)), "table_results.csv")

# ---------- Tab 2: upload a file ----------
with tab_upload:
    st.write("Upload a CSV with either the 5 short columns "
             f"({', '.join(INPUT_COLS)}) or all the original columns of train.csv.")
    file = st.file_uploader("Choose a CSV file", type="csv")
    if file is not None:
        data = pd.read_csv(file)
        st.write(f"Uploaded {len(data)} rows and {data.shape[1]} columns.")
        required = info["required_columns"]
        if all(c in data.columns for c in required):
            full = data.copy()
        elif all(c in data.columns for c in INPUT_COLS):
            problems = short_problems(data)
            if problems:
                for p in problems:
                    st.error(p)
                st.stop()
            full = add_car_specs(data)
        else:
            missing = [c for c in INPUT_COLS if c not in data.columns]
            st.error("This file does not match the expected format. "
                     f"Missing columns: {missing}")
            st.stop()
        show_results(score_rows(full), "upload_results.csv")
