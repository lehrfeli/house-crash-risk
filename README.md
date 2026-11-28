# Conditional Housing Market Downturn Risk by County

A county-level classification model that asks a conditional question: **if a housing downturn similar in shape to the 2008 crash were to begin today, which California counties would likely be hit hardest, and how quickly might they recover?**

This is not a forecast that a crash is coming. It's a methodology demonstration: I built a custom dataset from public sources, engineered features by hand, and trained classifiers on how the 2008 crash actually played out county-by-county across nine western states — then applied that pattern to present-day California data to see what a similar downturn might look like if it happened.

## Why this exists

There's no shortage of speculation about whether high home prices since 2020 represent another bubble. Most of that speculation is qualitative. I wanted to see whether county-level economic and crime data from before a downturn could predict the *severity* of that downturn's impact on home prices, and whether that relationship — learned from the 2008 crash — still says anything useful about today's market.

## Data

No pre-cleaned dataset existed for this, so most of the project time went into building one. Data was collected for ~100 counties across California, Arizona, Nevada, Utah, Colorado, New Mexico, Oregon, Washington, and Wyoming:

- **Census Bureau API** — median home price (2007-2011), median income, median rent, and median mortgage payment per county
- **State public safety / crime bureaus** — violent crime, burglary, and motor vehicle theft counts, pulled separately from nine different state sources since no single national source had county-level detail for 2007

Raw collected data and source references are in `data/Data_Sheet.xlsx`.

### Engineered features

Raw values don't mean much in isolation — a $400K median home price means something different in a high-income county than a low-income one. All features were converted to relative measures:

| Feature | Definition |
|---|---|
| Violent Crimes / Burglary / Motor Vehicle Theft Proportion | County's share of statewide total for that crime type |
| Percent Above/Below State Home Price Median | `(county median − state median) / state median` |
| Percent Above/Below State Income Median | `(county median − state median) / state median` |
| Rent/Income Ratio | Share of income spent on rent |
| Mortgage/Income Ratio | Share of income spent on a mortgage |
| Mortgage vs Rent Ratio Difference | Whether mortgage burden exceeds rent burden |

**Target variable**: each county's home price change from 2007 to a given year, bucketed into `Positive` (price increased), `Low` (decline ≤ 17%), `Medium` (17–34% decline), or `Large` (>34% decline).

## Methodology

Three classifiers — Logistic Regression, Random Forest, and Linear SVM — were trained separately for each of the four years following the 2008 crash (impact as of 2008, 2009, 2010, 2011). The real estate market didn't bottom out everywhere until 2010–2011, so modeling each year separately captures the lag effect rather than assuming the crash hit all at once.

Each year's model also uses prior years' *actual* impact labels as additional input features — the year 4 model knows what happened in years 1, 2, and 3. This is meant to mimic how someone tracking an unfolding downturn in real time would have more information each year, not just the original pre-crash snapshot.

With ~100 counties and several correlated features (violent crime and motor vehicle theft turned out to be highly correlated, for instance), overfitting was a real risk. **SMOTE** was applied to the training data to address class imbalance — some impact categories had very few examples — and this measurably improved performance:

| Model | Accuracy Before SMOTE | Accuracy After SMOTE |
|---|---|---|
| Logistic Regression | 0.80 | 0.85 |
| Random Forest | 0.75 | 0.80 |
| SVM | 0.85 | 0.85 |

## Results

| Year (post-crash) | Logistic Regression | Random Forest | SVM |
|---|---|---|---|
| 1 (2008) | 0.85 | 0.80 | 0.85 |
| 2 (2009) | 0.70 | 0.55 | 0.80 |
| 3 (2010) | 0.85 | 0.85 | 0.80 |
| 4 (2011) | 0.85 | 0.85 | **0.90** |

SVM was the strongest performer in most years, which lines up with the small sample size — SVM tends to generalize well with limited data, while Random Forest's accuracy noticeably dipped in year 2, likely overfitting to noise given the small training set.

![Correlation matrix of features](figures/correlation_heatmap.png)

Feature importance differed meaningfully across models — Random Forest weighted Mortgage/Income Ratio and Unemployment Rate most heavily, while Logistic Regression and SVM weighted Violent Crime Percent and the home price premium more heavily. This isn't a contradiction so much as a reminder that "importance" means something different depending on how each model draws its decision boundary.

![Feature importance — Random Forest, year 1](figures/feature_importance_rf_year1.png)

State-level PCA was used to check whether counties clustered meaningfully by state on key metrics. California stood out as distinct from neighboring states on several dimensions (notably violent crime rate and mortgage/rent ratio), while Arizona, Nevada, New Mexico, and Utah showed more overlap with each other.

## Conditional projection: California, 2024–2027

Using each year's best-performing model and 2023 California county data, the chain of models was applied forward to ask: if a downturn shaped like 2008 started now, what would the next four years look like, county by county?

The best model for each step (selected by accuracy on the historical data):

| Projected Year | Model Used |
|---|---|
| 2024 (Year 1) | SVM |
| 2025 (Year 2) | SVM |
| 2026 (Year 3) | Logistic Regression |
| 2027 (Year 4) | SVM |

Run `src/03_predict_future.py` to reproduce the predictions, then `src/04_plot_california_map.py` to render them as county maps (downloads US Census county boundaries at runtime).

![Predicted impact, 2024](figures/california_impact_2024.png)
![Predicted impact, 2025](figures/california_impact_2025.png)
![Predicted impact, 2026](figures/california_impact_2026.png)
![Predicted impact, 2027](figures/california_impact_2027.png)

Some patterns from this projection (`data/predicted_impact_2024_2027.csv`): no county recovers within the four years. The classes measure cumulative price change since the downturn begins, and every county either holds its class or slips further. The coast is hit hardest: Los Angeles, Orange, San Diego, the Bay Area counties, Monterey, Santa Cruz and Ventura move from low to medium declines, and San Luis Obispo, Santa Barbara, Sonoma and Mendocino reach large declines by year 4. Inland counties such as Riverside, San Bernardino, Sacramento and Stanislaus see prices rise in year 1 and only low declines after. That is the reverse of 2008, when the Inland Empire was among the hardest-hit regions, and likely reflects what the model keys on: today's home-price premium and cost burden, which are now highest on the coast. A few jumps, such as Shasta going from low to large in the final year, are worth treating skeptically given how few training examples informed those predictions and how errors compound along the chain.

## Limitations and what I'd do differently

This was built under real time constraints, and the honest limitations matter more than pretending the results are airtight:

- **Sample size.** ~100 counties across 9 states is small for a 4-class classification problem. Several reported accuracies (especially Random Forest in year 2, at 0.55) reflect that thin data, not a robust signal.
- **Crime data quality.** Pulled from nine separate state sources with no consistent format, which made this the most time-consuming and error-prone part of the project.
- **County-level granularity may be too coarse.** A county like Los Angeles contains hugely varied neighborhoods; zip-code-level data would likely be more predictive but was outside this project's time budget.
- **The 2023→2024-2027 projection chains predictions forward**, meaning year 3 and 4 projections depend on the accuracy of year 1 and 2 projections. Errors compound. This is flagged in the code and should be read as a rough directional signal, not a confident forecast.
- **Geographic boundaries shift over time** (the 2024-2027 map script pulls current county boundaries from the Census Bureau, which is correct practice, but worth noting since the historical data is anchored to 2007-2011 boundaries).

Given more time, next steps would be: predicting the actual percentage price change as a continuous variable instead of bucketing into four classes, going to zip-code-level granularity, and adding more recent recessions (not just 2008) as additional training examples so the model isn't generalizing from a single historical event.

## Repo structure

```
data/
  Analysis_Data.csv          historical county features + 2008-2011 impact labels
  Analysis_Data_State.csv    same data with State column, used for PCA
  Data_Sheet.xlsx            raw collected data, calculations, and source references
  New_Data.csv               2023 California county data used for the forward projection
src/
  01_train_models.py         trains/evaluates models for years 1-4, saves feature importance + correlation plots
  02_state_pca.py            state-level PCA exploratory plots
  03_predict_future.py       conditional 2024-2027 projection on California data
  04_plot_california_map.py  renders projections as county choropleth maps
figures/                     saved plots (generated by the scripts above)
requirements.txt
```

## Running it

```bash
pip install -r requirements.txt
python src/01_train_models.py
python src/02_state_pca.py
python src/03_predict_future.py
python src/04_plot_california_map.py
```

## Sources

County-level crime data was collected from each state's public safety department (Arizona DPS, Nevada DPS, Utah BCI, Colorado Bureau of Investigation, New Mexico DPS) and the FBI's Crime in the United States 2007 report. Housing and demographic data came from the US Census Bureau (American Community Survey, QuickFacts, and Population Estimates Program). Full citations are listed in `data/Data_Sheet.xlsx` under the References tab.

---

*Originally built as a final project for Computational Data Analysis (Georgia Tech, ISYE 6740). Reorganized from a single notebook into modular scripts for clarity.*
