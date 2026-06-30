"""
Conditional forward projection: IF a housing downturn similar in shape to the
2008 crash were to begin today, how might California counties be impacted
over the following four years, based on each county's current (2023) data?

This is NOT a forecast that a crash will happen. It applies the year-over-year
models trained in 01_train_models.py (each model predicts "N years after a
downturn begins" using that year's feature set) to present-day California
county data, chaining each year's predicted impact into the next year's input
features the same way the historical 2008-2011 data does.

Best-performing model per year (selected by accuracy in the original analysis):
    Year 1 (→2024): SVM
    Year 2 (→2025): SVM
    Year 3 (→2026): Logistic Regression
    Year 4 (→2027): SVM

Note on a data engineering wrinkle: when chaining each year's predicted label
into the next year's input features, the new (2023) data sometimes lacks a
category that appeared in the historical training data once one-hot encoded
(e.g. no county predicted "Medium" impact in a given year, so that indicator
column doesn't exist for the new data). This is handled by reindexing each
year's encoded features to match the columns the model was trained on, filling
any missing category indicator with 0. The original coursework version handled
this with a few manually patched cell values instead; the reindexing approach
here is more robust and reproducible.

Run from the project root: python src/03_predict_future.py
(Models are re-fit from data/Analysis_Data.csv at runtime since they are not
currently persisted to disk — see README for a note on adding joblib
persistence as a future improvement.)
"""

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.preprocessing import StandardScaler
from imblearn.over_sampling import SMOTE

HISTORICAL_DATA_PATH = "data/Analysis_Data.csv"
NEW_DATA_PATH = "data/New_Data.csv"
RANDOM_STATE = 42


def fit_year_model(data, year_col, feature_end_idx, encode_cols, model_class, **model_kwargs):
    """Re-fit a single model (the one selected as best-performing for that year)
    on the full historical training pipeline, returning the fitted model plus
    the scaler/encoding info needed to transform new data consistently."""
    y = data[year_col]
    X_raw = data.iloc[:, :feature_end_idx]

    if encode_cols:
        X_encoded = pd.get_dummies(X_raw, columns=encode_cols, drop_first=True)
    else:
        X_encoded = X_raw

    numerical_cols = X_encoded.select_dtypes(include=["int64", "float64"]).columns
    scaler = StandardScaler()
    X_scaled = X_encoded.copy()
    X_scaled[numerical_cols] = scaler.fit_transform(X_encoded[numerical_cols])

    X_train, X_test, y_train, y_test = train_test_split(
        X_scaled, y, test_size=0.2, random_state=RANDOM_STATE
    )
    smote = SMOTE(random_state=RANDOM_STATE, k_neighbors=2)
    X_train_resampled, y_train_resampled = smote.fit_resample(X_train, y_train)

    model = model_class(**model_kwargs)
    model.fit(X_train_resampled, y_train_resampled)
    return model


def main():
    data = pd.read_csv(HISTORICAL_DATA_PATH)
    new_data = pd.read_csv(NEW_DATA_PATH)

    # Re-fit the best model for each year on the historical 2008-2011 data
    svm_year1 = fit_year_model(data, "Year_1_Impact", 9, None,
                                SVC, kernel="linear", random_state=RANDOM_STATE)
    svm_year2 = fit_year_model(data, "Year_2_Impact", 10, ["Year_1_Impact"],
                                SVC, kernel="linear", random_state=RANDOM_STATE)
    logreg_year3 = fit_year_model(data, "Year_3_Impact", 11, ["Year_1_Impact", "Year_2_Impact"],
                                   LogisticRegression, max_iter=1000, random_state=RANDOM_STATE)
    svm_year4 = fit_year_model(data, "Year_4_Impact", 12,
                                ["Year_1_Impact", "Year_2_Impact", "Year_3_Impact"],
                                SVC, kernel="linear", random_state=RANDOM_STATE)

    # --- Year 1 (2024) prediction ---
    data_features_new = new_data.iloc[:, 1:]
    scaler = StandardScaler()
    data_features_scaled_2023 = pd.DataFrame(
        scaler.fit_transform(data_features_new),
        columns=data_features_new.columns,
        index=data_features_new.index,
    )
    svm_predictions_24 = svm_year1.predict(data_features_scaled_2023)

    new_data_2024 = new_data.copy()
    new_data_2024["Year_1_Impact"] = svm_predictions_24[:len(new_data_2024)]

    # --- Year 2 (2025) prediction ---
    data_features_2024 = new_data_2024.iloc[:, 1:11]
    data_features_2024_encoded = pd.get_dummies(
        data_features_2024, columns=["Year_1_Impact"], drop_first=True
    )
    # New data may not contain every Year_1_Impact category seen during training
    # (e.g. no county predicted "Medium" in 2024), which leaves a one-hot column
    # missing. Reindex to the columns the model was trained on, filling any
    # missing category indicator with 0.
    data_features_2024_encoded = data_features_2024_encoded.reindex(
        columns=svm_year2.feature_names_in_, fill_value=0
    )
    svm_predictions_25 = svm_year2.predict(data_features_2024_encoded)

    new_data_2025 = new_data_2024.copy()
    new_data_2025["Year_2_Impact"] = svm_predictions_25[:len(new_data_2025)]

    # --- Year 3 (2026) prediction ---
    data_features_2025 = new_data_2025.iloc[:, 1:12]
    data_features_2025_encoded = pd.get_dummies(
        data_features_2025, columns=["Year_1_Impact", "Year_2_Impact"], drop_first=True
    )
    data_features_2025_encoded = data_features_2025_encoded.reindex(
        columns=logreg_year3.feature_names_in_, fill_value=0
    )
    logreg_predictions_26 = logreg_year3.predict(data_features_2025_encoded)

    new_data_2026 = new_data_2025.copy()
    new_data_2026["Year_3_Impact"] = logreg_predictions_26[:len(new_data_2026)]

    # --- Year 4 (2027) prediction ---
    data_features_2026 = new_data_2026.iloc[:, 1:13]
    data_features_2026_encoded = pd.get_dummies(
        data_features_2026, columns=["Year_1_Impact", "Year_2_Impact", "Year_3_Impact"],
        drop_first=True
    )
    numerical_cols = [c for c in data_features_2026_encoded.columns
                       if data_features_2026_encoded[c].dtype in ("int64", "float64")]
    scaler = StandardScaler()
    data_features_scaled_2026 = data_features_2026_encoded.copy()
    data_features_scaled_2026[numerical_cols] = scaler.fit_transform(
        data_features_2026_encoded[numerical_cols]
    )
    data_features_scaled_2026 = data_features_scaled_2026.reindex(
        columns=svm_year4.feature_names_in_, fill_value=0
    )
    svm_predictions_27 = svm_year4.predict(data_features_scaled_2026)

    # --- Assemble results ---
    results = pd.DataFrame({
        "County": new_data["County"],
        "Predicted_Impact_2024": svm_predictions_24,
        "Predicted_Impact_2025": svm_predictions_25,
        "Predicted_Impact_2026": logreg_predictions_26,
        "Predicted_Impact_2027": svm_predictions_27,
    })

    print(results.to_string(index=False))
    results.to_csv("data/predicted_impact_2024_2027.csv", index=False)
    print("\nSaved predictions to data/predicted_impact_2024_2027.csv")
    print("See 04_plot_california_map.py to render these as a county choropleth.")


if __name__ == "__main__":
    main()
