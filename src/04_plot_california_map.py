"""
Render the conditional 2024-2027 impact predictions as California county
choropleth maps, one per year.

County boundaries are pulled from the US Census Bureau's public TIGER/Line
shapefiles at runtime rather than bundled in this repo, since shapefiles are
large and the source is freely available. Requires internet access to
www2.census.gov on first run; geopandas will cache the download locally.

Run from the project root: python src/04_plot_california_map.py
(Requires data/predicted_impact_2024_2027.csv, produced by 03_predict_future.py)
"""

import os
import zipfile
import urllib.request

import pandas as pd
import geopandas as gpd
import matplotlib.pyplot as plt

PREDICTIONS_PATH = "data/predicted_impact_2024_2027.csv"
FIGURES_DIR = "figures"
SHAPEFILE_DIR = "data/tiger_counties"
SHAPEFILE_URL = "https://www2.census.gov/geo/tiger/TIGER2022/COUNTY/tl_2022_us_county.zip"

COLOR_MAP = {
    "Low": "lightblue",
    "Medium": "yellow",
    "Large": "red",
    "Positive": "green",
    "No Data": "gray",
}

YEAR_COLUMNS = {
    2024: "Predicted_Impact_2024",
    2025: "Predicted_Impact_2025",
    2026: "Predicted_Impact_2026",
    2027: "Predicted_Impact_2027",
}


def download_county_shapefile():
    os.makedirs(SHAPEFILE_DIR, exist_ok=True)
    zip_path = os.path.join(SHAPEFILE_DIR, "tl_2022_us_county.zip")
    if not os.path.exists(zip_path):
        print("Downloading US county boundaries from Census TIGER/Line...")
        urllib.request.urlretrieve(SHAPEFILE_URL, zip_path)
        with zipfile.ZipFile(zip_path, "r") as z:
            z.extractall(SHAPEFILE_DIR)
    shp_files = [f for f in os.listdir(SHAPEFILE_DIR) if f.endswith(".shp")]
    return os.path.join(SHAPEFILE_DIR, shp_files[0])


def plot_year(california_gdf, predictions, year, impact_col):
    merged = california_gdf.merge(
        predictions[["County", impact_col]], left_on="NAME", right_on="County", how="left"
    )
    merged[impact_col] = merged[impact_col].fillna("No Data")

    fig, ax = plt.subplots(1, 1, figsize=(12, 12))
    merged.plot(ax=ax, color=merged[impact_col].map(COLOR_MAP), edgecolor="black")

    merged["centroid"] = merged.geometry.centroid
    for _, row in merged.iterrows():
        if row[impact_col] != "No Data":
            ax.annotate(text=row["NAME"], xy=(row.centroid.x, row.centroid.y),
                        horizontalalignment="center", fontsize=7, color="black")

    ax.set_title(f"California Counties — Predicted Impact, {year}\n"
                 f"(Conditional projection: {year - 2023} year(s) after a hypothetical downturn)")
    ax.axis("equal")
    ax.axis("off")
    plt.tight_layout()
    plt.savefig(f"{FIGURES_DIR}/california_impact_{year}.png", dpi=150)
    plt.close()
    print(f"Saved figures/california_impact_{year}.png")


def main():
    os.makedirs(FIGURES_DIR, exist_ok=True)

    predictions = pd.read_csv(PREDICTIONS_PATH)

    shp_path = download_county_shapefile()
    counties_gdf = gpd.read_file(shp_path)
    california_gdf = counties_gdf[counties_gdf["STATEFP"] == "06"].copy()

    for year, col in YEAR_COLUMNS.items():
        plot_year(california_gdf, predictions, year, col)

    print(f"\nAll maps saved to {FIGURES_DIR}/")


if __name__ == "__main__":
    main()
