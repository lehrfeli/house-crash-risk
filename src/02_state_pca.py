"""
Exploratory PCA: reduce each feature (combined with one-hot encoded state)
down to two components, to visualize whether counties cluster by state for
a given metric (violent crime rate, rent/income ratio, unemployment, and
mortgage/rent ratio difference).

This is purely exploratory — it does not feed into the predictive models in
01_train_models.py — but it's useful for sanity-checking whether state-level
patterns exist in the data before treating each county as independent.

Run from the project root: python src/02_state_pca.py
"""

import os
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA

DATA_PATH = "data/Analysis_Data_State.csv"
FIGURES_DIR = "figures"

FEATURES_TO_PLOT = {
    "Violent_Crimes_Percent": "Violent Crimes Percent",
    "2007_Rent/Income_Ratio": "2007 Rent to Income Ratio",
    "2007_Unemployment_Rate": "2007 Unemployment Rate",
    "Mortgage_Rent_Ratio_Diff": "Mortgage/Rent Ratio",
}


def plot_pca_for_feature(data_state, feature_col, title_suffix, filename):
    subset = data_state[["State", feature_col]]

    preprocessor = ColumnTransformer(transformers=[
        ("num", StandardScaler(), [feature_col]),
        ("cat", OneHotEncoder(sparse_output=False), ["State"]),
    ])
    processed = preprocessor.fit_transform(subset)

    pca = PCA(n_components=2)
    components = pca.fit_transform(processed)

    pca_df = pd.DataFrame(data=components, columns=["PC_1", "PC_2"])
    pca_df["State"] = subset["State"].values

    plt.figure(figsize=(10, 8))
    for state in pca_df["State"].unique():
        group = pca_df[pca_df["State"] == state]
        plt.scatter(group["PC_1"], group["PC_2"], label=state)

    plt.title(f"PCA of States Based on {title_suffix}")
    plt.xlabel("PC_1")
    plt.ylabel("PC_2")
    plt.legend(bbox_to_anchor=(1.05, 1), loc="upper left")
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(f"{FIGURES_DIR}/{filename}", dpi=150)
    plt.close()


def main():
    os.makedirs(FIGURES_DIR, exist_ok=True)
    data_state = pd.read_csv(DATA_PATH)

    for feature_col, title_suffix in FEATURES_TO_PLOT.items():
        filename = f"pca_{feature_col.lower().replace('/', '_').replace(' ', '_')}.png"
        plot_pca_for_feature(data_state, feature_col, title_suffix, filename)
        print(f"Saved {filename}")

    print(f"\nAll PCA plots saved to {FIGURES_DIR}/")


if __name__ == "__main__":
    main()
