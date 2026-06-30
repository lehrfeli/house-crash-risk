"""
Train and evaluate classification models predicting county-level housing market
impact for each of the four years following the 2008 housing crash.

For each year (2008-2011), three models are trained: Logistic Regression,
Random Forest, and Linear SVM. Each year's model also uses the *actual* impact
labels from prior years as additional input features, so the year 4 model has
access to years 1-3 actuals, etc. This mirrors how a real downturn unfolds with
a lag effect rather than treating each year as an independent prediction.

SMOTE is applied to the training set only, to address class imbalance in the
impact labels (Large / Medium / Low / Positive).

Run from the project root: python src/01_train_models.py
"""

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.inspection import permutation_importance
from imblearn.over_sampling import SMOTE

DATA_PATH = "data/Analysis_Data.csv"
FIGURES_DIR = "figures"
RANDOM_STATE = 42


def train_year(data, year_col, feature_end_idx, encode_cols, label):
    """Train Logistic Regression, Random Forest, and SVM for a single year's
    impact label, using the most recent feature columns plus any prior years'
    actual impact labels as features."""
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

    models = {
        "Logistic Regression": LogisticRegression(max_iter=1000, random_state=RANDOM_STATE),
        "Random Forest": RandomForestClassifier(random_state=RANDOM_STATE),
        "SVM": SVC(kernel="linear", random_state=RANDOM_STATE),
    }

    fitted = {}
    print(f"\n{'=' * 60}\n{label}\n{'=' * 60}")
    for name, model in models.items():
        model.fit(X_train_resampled, y_train_resampled)
        y_pred = model.predict(X_test)
        acc = accuracy_score(y_test, y_pred)
        print(f"\n{name} — Accuracy: {acc:.2f}")
        print(classification_report(y_test, y_pred))
        print("Confusion matrix:")
        print(confusion_matrix(y_test, y_pred))
        fitted[name] = model

    return fitted, X_train, X_test, y_test, X_scaled.columns


def plot_correlation_heatmap(data, feature_cols):
    corr_matrix = data[feature_cols].corr()
    plt.figure(figsize=(12, 8))
    sns.heatmap(corr_matrix, annot=True, cmap="coolwarm", linewidths=0.5)
    plt.title("Correlation Matrix of Features")
    plt.tight_layout()
    plt.savefig(f"{FIGURES_DIR}/correlation_heatmap.png", dpi=150)
    plt.close()


def plot_feature_importance(model, feature_names, title, filename):
    if hasattr(model, "coef_"):
        importances = model.coef_[0]
    else:
        importances = model.feature_importances_

    df = pd.DataFrame({"Feature": feature_names, "Importance": importances})
    df = df.sort_values(by="Importance", ascending=False)

    plt.figure(figsize=(12, 8))
    sns.barplot(x="Importance", y="Feature", data=df)
    plt.title(title)
    plt.tight_layout()
    plt.savefig(f"{FIGURES_DIR}/{filename}", dpi=150)
    plt.close()


def main():
    import os
    os.makedirs(FIGURES_DIR, exist_ok=True)

    data = pd.read_csv(DATA_PATH)

    # Year 1 (2008): base features only, 9 columns
    base_features = data.columns[:9].tolist()
    plot_correlation_heatmap(data, base_features)

    models_08, X_train_08, X_test_08, y_test_08, cols_08 = train_year(
        data, "Year_1_Impact", feature_end_idx=9, encode_cols=None,
        label="Year 1 Post-Crash (2008)"
    )
    plot_feature_importance(models_08["Logistic Regression"], base_features,
                             "Feature Importances — Logistic Regression (Year 1)",
                             "feature_importance_logreg_year1.png")
    plot_feature_importance(models_08["SVM"], base_features,
                             "Feature Importances — Linear SVM (Year 1)",
                             "feature_importance_svm_year1.png")
    plot_feature_importance(models_08["Random Forest"], base_features,
                             "Feature Importances — Random Forest (Year 1)",
                             "feature_importance_rf_year1.png")

    perm = permutation_importance(models_08["Random Forest"], X_test_08, y_test_08,
                                   n_repeats=10, random_state=RANDOM_STATE)
    perm_df = pd.DataFrame({"Feature": base_features,
                             "Importance": perm.importances_mean}).sort_values("Importance", ascending=False)
    print("\nPermutation importance (Random Forest, Year 1):")
    print(perm_df)

    # Year 2 (2009): adds Year_1_Impact as a feature
    models_09, *_ = train_year(
        data, "Year_2_Impact", feature_end_idx=10, encode_cols=["Year_1_Impact"],
        label="Year 2 Post-Crash (2009)"
    )

    # Year 3 (2010): adds Year_1 and Year_2 impacts as features
    models_10, *_ = train_year(
        data, "Year_3_Impact", feature_end_idx=11, encode_cols=["Year_1_Impact", "Year_2_Impact"],
        label="Year 3 Post-Crash (2010)"
    )

    # Year 4 (2011): adds Year_1, Year_2, Year_3 impacts as features
    models_11, *_ = train_year(
        data, "Year_4_Impact", feature_end_idx=12,
        encode_cols=["Year_1_Impact", "Year_2_Impact", "Year_3_Impact"],
        label="Year 4 Post-Crash (2011)"
    )

    print(f"\nFigures saved to {FIGURES_DIR}/")
    print("Models trained for years 1-4. See 02_state_pca.py for state-level "
          "PCA clustering and 03_predict_future.py for the conditional 2024-2027 projection.")


if __name__ == "__main__":
    main()
