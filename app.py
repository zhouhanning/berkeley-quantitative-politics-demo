import streamlit as st
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

from analysis import (
    PRES_PATH_DEFAULT,
    STATECAP_PATH_DEFAULT,
    PRES_XVARS,
    load_pres_data,
    split_pres_data,
    train_logistic_regression,
    train_random_forest,
    compute_metrics,
    predict_with_threshold,
    permutation_importance_df,
    roc_curve_data,
    load_statecap_data,
    fit_pca,
    fragile_index_from_pca,
    fit_kmeans,
    apply_cluster_labels,
    cluster_means,
    STATECAP_VARS,
    K5_CLUSTER_COLORS,
)


st.set_page_config(page_title="Quantitative Politics Interactive Demo", layout="wide")


@st.cache_data
def load_pres_cached(csv_path: str):
    return load_pres_data(csv_path)


@st.cache_data
def load_statecap_cached(csv_path: str):
    return load_statecap_data(csv_path)


def make_confusion_matrix_fig(y_true: pd.Series, y_pred: np.ndarray, title: str):
    cm = (pd.crosstab(pd.Series(y_true, name="Actual"), pd.Series(y_pred, name="Predicted"))).reindex(
        index=[0, 1], columns=[0, 1], fill_value=0
    )
    fig = px.imshow(
        cm,
        text_auto=True,
        aspect="auto",
        color_continuous_scale="Blues",
        labels=dict(x="Predicted", y="Actual"),
    )
    fig.update_layout(title=title, margin=dict(l=10, r=10, t=40, b=10))
    return fig


def make_roc_fig(model, X: pd.DataFrame, y: pd.Series, title: str):
    fpr, tpr, roc_auc = roc_curve_data(model, X, y)
    fig = px.line(
        x=fpr,
        y=tpr,
        labels={"x": "False Positive Rate", "y": "True Positive Rate"},
        title=f"{title} (AUC={roc_auc:.3f})",
    )
    fig.add_shape(
        type="line",
        x0=0,
        y0=0,
        x1=1,
        y1=1,
        line=dict(color="gray", dash="dash"),
    )
    fig.update_layout(margin=dict(l=10, r=10, t=40, b=10))
    return fig


def choropleth_by_cluster(df_cluster_labeled: pd.DataFrame, k: int, title: str):
    """
    Plotly choropleth with one trace per cluster label (legend-friendly).
    """
    df = df_cluster_labeled.copy()
    clusters = sorted(df["Cluster"].unique().tolist())

    fig = go.Figure()
    for c in clusters:
        sub = df[df["Cluster"] == c]
        if sub.empty:
            continue
        cluster_label = str(sub["cluster_label"].iloc[0])

        color = K5_CLUSTER_COLORS.get(int(c), None)
        if color is None:
            # fallback palette
            palette = px.colors.qualitative.Plotly
            color = palette[int(c) % len(palette)]

        fig.add_trace(
            go.Choropleth(
                locations=sub["country"],
                locationmode="country names",
                z=np.ones(len(sub)),
                colorscale=[[0, color], [1, color]],
                showscale=False,
                showlegend=True,
                name=cluster_label,
                hovertemplate=f"cluster_label={cluster_label}<br>country=%{{location}}<extra></extra>",
            )
        )

    fig.update_layout(
        title=title,
        geo=dict(
            projection_type="natural earth",
            showframe=False,
            showcoastlines=False,
            showland=True,
            landcolor="rgba(240,240,240,0.8)",
        ),
        legend_title_text="Cluster",
        margin=dict(l=10, r=10, t=50, b=10),
        height=560,
    )
    return fig


tab1, tab2 = st.tabs(["Election Forecasting (Q1)", "State Capacity (Q2)"])


with tab1:
    st.header("Election Forecasting (Q1)")
    st.write(
        "This demo reproduces the core workflow from your `PS1.ipynb`: build a binary label (`trumpwon`) and fit "
        "two classifiers (Logistic Regression and Random Forest). Use the threshold slider to see how trade-offs "
        "between sensitivity and specificity change."
    )

    test_size = st.slider("Test size", min_value=0.05, max_value=0.3, value=0.15, step=0.01)
    random_state = st.number_input("Random seed", value=2025, step=1)

    model_choice = st.radio(
        "Model",
        options=["Logistic Regression", "Random Forest", "Compare both"],
        index=0,
        horizontal=True,
    )

    threshold = st.slider("Decision threshold", min_value=0.05, max_value=0.95, value=0.5, step=0.01)

    compute_importance = st.checkbox("Compute permutation importance (can take a bit)", value=False)
    n_repeats = st.slider("Permutation importance repeats", min_value=3, max_value=30, value=10, step=1)

    # Logistic hyperparams
    st.subheader("Logistic Regression settings")
    logit_C = st.slider("Regularization strength (C)", min_value=0.01, max_value=10.0, value=1.0, step=0.01, format="%.2f")

    # RF hyperparams
    st.subheader("Random Forest settings")
    rf_n_estimators = st.slider("Number of trees (n_estimators)", min_value=50, max_value=600, value=200, step=10)
    rf_max_depth = st.selectbox("Max depth (pruning)", options=["None", 3, 5, 7, 9, 12], index=0)
    rf_min_samples_split = st.slider("Min samples split", min_value=2, max_value=20, value=2, step=1)
    if rf_max_depth == "None":
        rf_max_depth_val = None
    else:
        rf_max_depth_val = int(rf_max_depth)

    df_pres, X, y = load_pres_cached(PRES_PATH_DEFAULT)
    X_train, X_test, y_train, y_test = split_pres_data(X, y, test_size=test_size, random_state=int(random_state))

    # Train + evaluate
    with st.spinner("Training and evaluating..."):
        models = {}
        if model_choice in ["Logistic Regression", "Compare both"]:
            log_model = train_logistic_regression(X_train, y_train, C=float(logit_C), max_iter=1000, random_state=None)
            models["Logistic Regression"] = log_model
        if model_choice in ["Random Forest", "Compare both"]:
            rf_model = train_random_forest(
                X_train,
                y_train,
                n_estimators=int(rf_n_estimators),
                max_depth=rf_max_depth_val,
                min_samples_split=int(rf_min_samples_split),
                random_state=int(random_state),
            )
            models["Random Forest"] = rf_model

        results_rows = []
        figs = []
        importance_figs = []

        for name, model in models.items():
            _, y_pred_test = predict_with_threshold(model, X_test, threshold=float(threshold))
            metrics_test = compute_metrics(y_test, y_pred_test)

            _, y_pred_train = predict_with_threshold(model, X_train, threshold=float(threshold))
            metrics_train = compute_metrics(y_train, y_pred_train)

            results_rows.append(
                {
                    "Model": name,
                    "Training Accuracy": metrics_train["accuracy"],
                    "Testing Accuracy": metrics_test["accuracy"],
                    "Testing Sensitivity (Recall)": metrics_test["sensitivity_recall"],
                    "Testing Specificity": metrics_test["specificity"],
                    "Testing F1": metrics_test["f1"],
                }
            )

            # Confusion matrix + ROC
            figs.append(make_confusion_matrix_fig(y_test, y_pred_test, title=f"{name} - Confusion Matrix (Test)"))
            if name == "Logistic Regression":
                importance_color_title = "Logistic Regression"
            else:
                importance_color_title = name
            try:
                figs.append(make_roc_fig(model, X_test, y_test, title=f"{name} - ROC curve"))
            except Exception:
                pass

            # Permutation importance
            if compute_importance:
                df_imp = permutation_importance_df(
                    model,
                    X_test,
                    y_test,
                    feature_names=PRES_XVARS,
                    n_repeats=int(n_repeats),
                    random_state=int(random_state),
                )
                results_imp = df_imp.head(10)
                imp_fig = px.bar(
                    results_imp.iloc[::-1],
                    x="Importance_Mean",
                    y="Feature",
                    orientation="h",
                    error_x="Importance_Std",
                    title=f"{name} - Permutation Importance (Top 10)",
                )
                imp_fig.update_layout(margin=dict(l=10, r=10, t=40, b=10))
                importance_figs.append(imp_fig)

    st.subheader("Performance summary (Test set)")
    st.dataframe(pd.DataFrame(results_rows))

    st.subheader("Visual diagnostics")
    for f in figs:
        st.plotly_chart(f, use_container_width=True)

    if compute_importance and importance_figs:
        st.subheader("Permutation importance")
        for f in importance_figs:
            st.plotly_chart(f, use_container_width=True)


with tab2:
    st.header("State Capacity (Q2)")
    st.write(
        "This demo reproduces your PCA-based fragile-state index and your K-means clustering workflow using `statecap.csv`. "
        "Use PCA controls to change the index, and use K-means controls to re-cluster countries and update the world map."
    )

    # Data load
    df_statecap = load_statecap_cached(STATECAP_PATH_DEFAULT)

    st.subheader("PCA settings (Fragile index)")
    selected_vars = st.multiselect(
        "PCA feature variables",
        options=STATECAP_VARS,
        default=STATECAP_VARS,
    )

    if len(selected_vars) < 2:
        st.warning("Please select at least 2 variables for PCA/K-means.")
        st.stop()

    use_all_components = st.checkbox("Use all PCA components (match notebook)", value=True)
    max_components = max(2, len(selected_vars))
    if use_all_components:
        n_components = None
        comp_label = f"All components (up to {max_components})"
    else:
        n_components = st.slider("Number of PCA components", min_value=2, max_value=max_components, value=min(4, max_components))
        comp_label = f"n_components = {n_components}"

    st.caption(f"PCA components: {comp_label}")
    pca_random_state = st.number_input("PCA random seed", value=2025, step=1)

    # KMeans settings
    st.subheader("K-means settings (World clusters)")
    k = st.slider("Number of clusters (k)", min_value=2, max_value=8, value=5, step=1)
    kmeans_random_state = st.number_input("K-means random seed", value=2025, step=1)
    n_init = st.slider("n_init", min_value=1, max_value=30, value=10, step=1)

    # PCA and KMeans computation
    with st.spinner("Computing PCA, fragile index, and K-means clusters..."):
        pca, scaler, X_scaled, pc_scores, used_vars_pca = fit_pca(
            df_statecap,
            selected_vars,
            random_state=int(pca_random_state),
            n_components=n_components,
        )

        df_fragile = fragile_index_from_pca(pc_scores, pca)

        cluster_df, kmeans, _, used_vars_kmeans = fit_kmeans(
            df_statecap,
            selected_vars,
            k=int(k),
            random_state=int(kmeans_random_state),
            n_init=int(n_init),
        )

        use_preset = (
            int(k) == 5
            and set(selected_vars) == set(STATECAP_VARS)
            and set(used_vars_kmeans) == set(STATECAP_VARS)
        )
        cluster_df_labeled = apply_cluster_labels(cluster_df, k=int(k), use_preset_labels=use_preset)
        cluster_df_labeled = cluster_df_labeled.merge(df_statecap[["country"] + selected_vars].drop_duplicates("country"), on="country", how="left")

    st.subheader("Fragile state index (0–100)")
    top_n = st.slider("Show top/bottom N states", min_value=5, max_value=30, value=10, step=5)
    colA, colB = st.columns(2)
    with colA:
        st.write("Top (most fragile)")
        st.dataframe(df_fragile.head(top_n)[["country", "fragile_index_0_100"]])
    with colB:
        st.write("Bottom (least fragile)")
        st.dataframe(df_fragile.tail(top_n)[["country", "fragile_index_0_100"]])

    st.subheader("World clusters (K-means choropleth)")
    st.plotly_chart(
        choropleth_by_cluster(cluster_df_labeled, k=int(k), title="Cluster labels across the world"),
        use_container_width=True,
    )

    # Cluster means table
    st.subheader("Cluster profiles (means)")
    key_means_vars = st.multiselect(
        "Variables to average by cluster",
        options=["gdp_per_capita", "infant_mortality", "life_expectancy", "militaryexpenditures_pctgdp", "population", "cinc", "IGO_count"],
        default=["gdp_per_capita", "infant_mortality", "life_expectancy", "militaryexpenditures_pctgdp", "population", "cinc"],
    )
    if key_means_vars:
        df_means = cluster_means(df_statecap, cluster_df, vars_for_means=key_means_vars)
        st.dataframe(df_means)

    # Cluster explorer
    st.subheader("Interactive country explorer")
    cluster_options = sorted(cluster_df_labeled["Cluster"].unique().tolist())
    chosen_cluster = st.selectbox("Pick a cluster", options=cluster_options, index=0)
    countries_in_cluster = cluster_df_labeled[cluster_df_labeled["Cluster"] == chosen_cluster][["country", "cluster_label"]].sort_values("country")
    st.dataframe(countries_in_cluster.head(60), use_container_width=True)

    # PC scatter colored by cluster or fragile index
    st.subheader("PCA scatter (PC1 vs PC2)")
    color_by = st.radio("Color by", options=["Cluster label", "Fragile index (continuous)"], horizontal=True, index=0)
    df_pc = pc_scores.copy()
    df_pc = df_pc.reset_index().rename(columns={"index": "country"})
    df_plot = df_pc.merge(cluster_df_labeled[["country", "cluster_label", "Cluster"]], on="country", how="left")
    df_plot = df_plot.merge(df_fragile[["country", "fragile_index_0_100"]], on="country", how="left")

    if color_by.startswith("Cluster"):
        fig = px.scatter(
            df_plot,
            x="PC1",
            y="PC2",
            color="cluster_label",
            hover_data=["country", "fragile_index_0_100"],
            title="PC1 vs PC2 (colored by K-means cluster label)",
        )
    else:
        fig = px.scatter(
            df_plot,
            x="PC1",
            y="PC2",
            color="fragile_index_0_100",
            hover_data=["country", "cluster_label"],
            title="PC1 vs PC2 (colored by fragile index)",
            color_continuous_scale="RdYlBu_r",
        )
    st.plotly_chart(fig, use_container_width=True)

    # Optional: compare two clusters
    st.subheader("Cluster comparison sample")
    if int(k) >= 2:
        c1 = st.selectbox("Cluster A", options=cluster_options, index=0)
        c2 = st.selectbox("Cluster B", options=cluster_options, index=len(cluster_options) - 1)
        sample_n = st.slider("Sample size per cluster", min_value=1, max_value=10, value=3, step=1)
        seed_sample = st.number_input("Sampling seed", value=2025, step=1)

        rng = np.random.default_rng(int(seed_sample))
        a_countries = cluster_df_labeled[cluster_df_labeled["Cluster"] == c1]["country"].tolist()
        b_countries = cluster_df_labeled[cluster_df_labeled["Cluster"] == c2]["country"].tolist()

        # Deterministic sampling
        a_sample = sorted(rng.choice(a_countries, size=min(sample_n, len(a_countries)), replace=False)) if a_countries else []
        b_sample = sorted(rng.choice(b_countries, size=min(sample_n, len(b_countries)), replace=False)) if b_countries else []

        col1, col2 = st.columns(2)
        with col1:
            st.write("Cluster A sample")
            st.write(cluster_df_labeled[cluster_df_labeled["Cluster"] == c1]["cluster_label"].iloc[0] if len(a_countries) else "")
            st.dataframe(pd.DataFrame({"country": a_sample}))
        with col2:
            st.write("Cluster B sample")
            st.write(cluster_df_labeled[cluster_df_labeled["Cluster"] == c2]["cluster_label"].iloc[0] if len(b_countries) else "")
            st.dataframe(pd.DataFrame({"country": b_sample}))

