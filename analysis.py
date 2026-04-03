import numpy as np
import pandas as pd

from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    auc,
    confusion_matrix,
    f1_score,
    recall_score,
    roc_curve,
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler, StandardScaler
from sklearn.ensemble import RandomForestClassifier


PRES_PATH_DEFAULT = "pres_2024_results.csv"
STATECAP_PATH_DEFAULT = "statecap.csv"

# Q1: election forecasting variables (exact names from the assignment notebook)
PRES_XVARS = [
    "medianincome",
    "hsgradpct",
    "collegegradpct",
    "internetaccesspct",
    "nonwhitepopulationpct",
    "dem_vote_share_2020",
]


def load_pres_data(csv_path: str) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series]:
    """
    Returns:
      - df: original dataframe with derived columns (gop_vote_share, trumpwon)
      - X: feature matrix (PRES_XVARS)
      - y: binary outcome (trumpwon)
    """
    df = pd.read_csv(csv_path)

    # Q1.1 notebook logic: log-transform medianincome
    df["medianincome"] = np.log(df["medianincome"])

    # Q1.1: compute Republican vote share and binary outcome
    df["gop_vote_share"] = df["votes_rep"] / df["votes_total"]
    df["trumpwon"] = (df["gop_vote_share"] > 0.5).astype(int)

    X = df[PRES_XVARS].copy()
    y = df["trumpwon"].copy()
    return df, X, y


def split_pres_data(
    X: pd.DataFrame,
    y: pd.Series,
    test_size: float = 0.15,
    random_state: int = 2025,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    return train_test_split(
        X,
        y,
        test_size=test_size,
        random_state=random_state,
    )


def train_logistic_regression(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    C: float = 1.0,
    max_iter: int = 1000,
    random_state: int | None = None,
) -> LogisticRegression:
    # Note: solver='lbfgs' is used in the notebook.
    # random_state is unused for lbfgs, but kept for API symmetry.
    _ = random_state
    model = LogisticRegression(solver="lbfgs", max_iter=max_iter, C=C)
    model.fit(X_train, y_train)
    return model


def train_random_forest(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    n_estimators: int = 200,
    max_depth: int | None = None,
    min_samples_split: int = 2,
    random_state: int = 2025,
) -> RandomForestClassifier:
    # Notebook used an unpruned default RF (max_depth=None) with random_state=2025.
    model = RandomForestClassifier(
        n_estimators=n_estimators,
        max_depth=max_depth,
        min_samples_split=min_samples_split,
        random_state=random_state,
        n_jobs=-1,
    )
    model.fit(X_train, y_train)
    return model


def _specificity_from_confusion_matrix(cm: np.ndarray) -> float:
    tn, fp, fn, tp = cm.ravel()
    denom = tn + fp
    return float(tn / denom) if denom != 0 else float("nan")


def compute_metrics(y_true: pd.Series, y_pred: np.ndarray) -> dict[str, float]:
    cm = confusion_matrix(y_true, y_pred)
    tn, fp, fn, tp = cm.ravel()
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "sensitivity_recall": float(recall_score(y_true, y_pred)),  # TP rate
        "specificity": float(_specificity_from_confusion_matrix(cm)),
        "f1": float(f1_score(y_true, y_pred)),
        "tn": float(tn),
        "fp": float(fp),
        "fn": float(fn),
        "tp": float(tp),
    }


def predict_with_threshold(model, X: pd.DataFrame, threshold: float) -> tuple[np.ndarray, np.ndarray]:
    """
    Returns:
      - y_prob_positive
      - y_pred (0/1) based on threshold
    """
    if hasattr(model, "predict_proba"):
        y_prob_positive = model.predict_proba(X)[:, 1]
    else:
        # Fallback: use decision function if present
        y_prob_positive = model.decision_function(X)
        y_prob_positive = (y_prob_positive - y_prob_positive.min()) / (y_prob_positive.max() - y_prob_positive.min() + 1e-12)
    y_pred = (y_prob_positive >= threshold).astype(int)
    return y_prob_positive, y_pred


def permutation_importance_df(
    model,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    feature_names: list[str],
    n_repeats: int = 10,
    random_state: int = 2025,
) -> pd.DataFrame:
    res = permutation_importance(
        model,
        X_test,
        y_test,
        n_repeats=n_repeats,
        random_state=random_state,
        n_jobs=-1,
    )
    df_imp = pd.DataFrame(
        {
            "Feature": feature_names,
            "Importance_Mean": res.importances_mean,
            "Importance_Std": res.importances_std,
        }
    ).sort_values(by="Importance_Mean", ascending=False)
    return df_imp


def roc_curve_data(model, X: pd.DataFrame, y: pd.Series) -> tuple[np.ndarray, np.ndarray, float]:
    if not hasattr(model, "predict_proba"):
        raise ValueError("Model must support predict_proba for ROC AUC.")
    y_prob_positive = model.predict_proba(X)[:, 1]
    fpr, tpr, _ = roc_curve(y, y_prob_positive)
    roc_auc = auc(fpr, tpr)
    return fpr, tpr, roc_auc


# Q2: state capacity PCA + KMeans
STATECAP_VARS = [
    "gdp_per_capita",
    "infant_mortality",
    "life_expectancy",
    "militaryexpenditures_pctgdp",
    "land",
    "population",
    "military_personnel",
    "badneighborhood",
    "rivalries",
    "cinc",
    "IGO_count",
]

STATECAP_IDENTIFIERS = ["country", "iso3c"]


def load_statecap_data(csv_path: str) -> pd.DataFrame:
    """
    Matches the cleaning logic from the assignment notebook:
      - Keep only identifiers + relevant vars
      - Drop unidentifiable rows where country is missing
      - Drop duplicate country entries (keep first)
      - Median impute missing values per relevant column
    """
    df = pd.read_csv(csv_path, na_values=["NA", "N/A", "na", "n/a"])

    df_clean = df[STATECAP_IDENTIFIERS + STATECAP_VARS].copy()
    df_clean = df_clean.dropna(subset=["country"])

    # Drop duplicates by country (keep first to avoid centroid skewing)
    df_clean = df_clean.drop_duplicates(subset=["country"], keep="first")

    # Median imputation for each relevant variable
    for col in STATECAP_VARS:
        df_clean[col] = pd.to_numeric(df_clean[col], errors="coerce")
        median_val = float(df_clean[col].median())
        df_clean[col] = df_clean[col].fillna(median_val)

    # Ensure country is string (for plotting)
    df_clean["country"] = df_clean["country"].astype(str)
    return df_clean


def _drop_constant_columns(X: pd.DataFrame) -> list[str]:
    stds = X.std(axis=0, ddof=0)
    return [c for c in X.columns if float(stds[c]) != 0.0 and not np.isnan(stds[c])]


def fit_pca(df_clean: pd.DataFrame, vars_list: list[str], random_state: int = 2025, n_components: int | None = None):
    X = df_clean.set_index("country")[vars_list].copy()
    used_vars = _drop_constant_columns(X)
    X = X[used_vars]

    scaler = StandardScaler()
    X_scaled_array = scaler.fit_transform(X)
    X_scaled = pd.DataFrame(X_scaled_array, index=X.index, columns=X.columns)

    pca = PCA(random_state=random_state, n_components=n_components)
    pca.fit(X_scaled)
    pc_scores = pca.transform(X_scaled)
    return pca, scaler, X_scaled, pd.DataFrame(pc_scores, index=X_scaled.index, columns=[f"PC{i+1}" for i in range(pc_scores.shape[1])]), used_vars


def fragile_index_from_pca(pc_scores: pd.DataFrame, pca: PCA) -> pd.DataFrame:
    # Notebook: weighted_scores = dot(pc_scores, explained_variance_ratios)
    evr = pca.explained_variance_ratio_
    weighted_scores = np.dot(pc_scores.values, evr)
    inverted_scores = -1.0 * weighted_scores

    scaler_minmax = MinMaxScaler(feature_range=(0, 100))
    fragile_index_scaled = scaler_minmax.fit_transform(inverted_scores.reshape(-1, 1))

    df_fragile = pd.DataFrame(
        {
            "country": pc_scores.index,
            "raw_weighted_score": weighted_scores,
            "fragile_index_0_100": fragile_index_scaled.flatten(),
        }
    ).sort_values(by="fragile_index_0_100", ascending=False).reset_index(drop=True)
    return df_fragile


def fit_kmeans(df_clean: pd.DataFrame, vars_list: list[str], k: int = 5, random_state: int = 2025, n_init: int = 10):
    X = df_clean.set_index("country")[vars_list].copy()
    used_vars = _drop_constant_columns(X)
    X = X[used_vars]

    scaler = StandardScaler()
    X_scaled_array = scaler.fit_transform(X)
    X_scaled = pd.DataFrame(X_scaled_array, index=X.index, columns=X.columns)

    kmeans = KMeans(n_clusters=k, random_state=random_state, n_init=n_init)
    cluster_labels = kmeans.fit_predict(X_scaled)

    df_cluster = df_clean[["country"]].copy()
    df_cluster["Cluster"] = cluster_labels
    return df_cluster, kmeans, X_scaled, used_vars


def cluster_means(df_clean: pd.DataFrame, cluster_df: pd.DataFrame, vars_for_means: list[str]) -> pd.DataFrame:
    df_merged = cluster_df.merge(df_clean, on="country", how="left")
    return df_merged.groupby("Cluster")[vars_for_means].mean().reset_index()


K5_CLUSTER_LABELS = {
    0: "Fragile / Weak States (Developing/Low Income)",
    1: "Highly Developed / Wealthy Stable States",
    2: "Global Superpowers / Demographic Giants",
    3: "Middle-Income / Emerging Markets",
    4: "Extreme Outlier / Active Major Conflict State",
}

K5_CLUSTER_COLORS = {
    0: "#d62728",  # red
    1: "#2ca02c",  # green
    2: "#1f77b4",  # blue
    3: "#ff7f0e",  # orange
    4: "#9467bd",  # purple
}


def apply_cluster_labels(cluster_df: pd.DataFrame, k: int, use_preset_labels: bool = True) -> pd.DataFrame:
    df = cluster_df.copy()
    if k == 5 and use_preset_labels:
        df["cluster_label"] = df["Cluster"].map(K5_CLUSTER_LABELS)
    else:
        df["cluster_label"] = df["Cluster"].apply(lambda x: f"Cluster {int(x)}")
    return df

