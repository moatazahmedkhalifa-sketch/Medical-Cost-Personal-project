"""
Medical Cost Prediction — Streamlit application
Run from the project root:
    streamlit run main.py
"""

from pathlib import Path
import sys

import numpy as np
import pandas as pd
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go

# set_page_config MUST be the first Streamlit command
st.set_page_config(
    page_title="Medical Cost Prediction",
    page_icon="🩺",
    layout="wide",
    initial_sidebar_state="expanded",
)

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.preprocessing import clean_dataset, make_train_test_split, dataset_fingerprint
from src.evaluate import train_and_evaluate_models, MODEL_NAMES
from src.predict import MODEL_PATH, load_model, load_metadata, save_model, predict_charges
from src.ui import (register_plotly_theme, inject_css, hero, feature_card, result_card,
                    MODEL_COLORS, SMOKER_COLORS)

register_plotly_theme()
inject_css()

DATA_PATH = ROOT / "data" / "insurance.csv"
SMOKER_MAP = SMOKER_COLORS


# ----------------------------------------------------------------- data / model
def read_dataset(uploaded_file):
    """Always re-read the data (no cache) so edits to the CSV show up immediately."""
    if uploaded_file is not None:
        frame = pd.read_csv(uploaded_file)
        source = uploaded_file.name
    elif DATA_PATH.exists():
        frame = pd.read_csv(DATA_PATH)
        source = str(DATA_PATH.relative_to(ROOT))
    else:
        return None, None
    return clean_dataset(frame), source


@st.cache_resource(show_spinner=False)
def _load_model_cached(path_str: str, mtime_ns: int):
    # mtime_ns is part of the cache key: replacing the .pkl invalidates the cache.
    return load_model(path_str)


def get_saved_model():
    if not MODEL_PATH.exists():
        return None, None
    try:
        return _load_model_cached(str(MODEL_PATH), MODEL_PATH.stat().st_mtime_ns), None
    except Exception as exc:
        return None, str(exc)


def reset_stale_state(fingerprint):
    if st.session_state.get("data_fingerprint") != fingerprint:
        for key in ("model_results", "trained_models", "best_model_name", "test_data"):
            st.session_state.pop(key, None)
        st.session_state["data_fingerprint"] = fingerprint


def money(value):
    return f"${value:,.0f}"


def get_importance(pipeline):
    """Feature importance (trees) or |coefficient| share (linear), in %."""
    names = [n.split("__", 1)[-1].replace("_", " ").title()
             for n in pipeline.named_steps["preprocessor"].get_feature_names_out()]
    est = pipeline.named_steps["model"]
    if hasattr(est, "feature_importances_"):
        vals = np.asarray(est.feature_importances_, dtype=float)
    elif hasattr(est, "coef_"):
        vals = np.abs(np.ravel(est.coef_))
    else:
        return None
    series = pd.Series(vals, index=names)
    return (series / series.sum() * 100).sort_values()


# ------------------------------------------------------------------------- EDA
def show_eda(df, source):
    hero("Explore your insurance dataset",
         f"Source: {source} · exact duplicate rows removed, matching the EDA workflow.",
         badge="📊 EDA")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Records", f"{len(df):,}")
    c2.metric("Features", df.shape[1] - 1)
    c3.metric("Missing cells", f"{int(df.isna().sum().sum()):,}")
    c4.metric("Median charges", money(df["charges"].median()))

    tab_dist, tab_rel, tab_bmi, tab_corr, tab_raw = st.tabs(
        ["📈 Distribution", "🔗 Relationships", "⚖️ BMI analysis", "🧮 Correlation", "🗂️ Data"])

    with tab_dist:
        l, r = st.columns(2)
        with l:
            fig = px.histogram(df, x="charges", color="smoker", nbins=40, barmode="overlay",
                               opacity=.75, marginal="box", color_discrete_map=SMOKER_MAP,
                               title="Distribution of charges by smoker")
            st.plotly_chart(fig, use_container_width=True)
        with r:
            fig = px.violin(df, x="smoker", y="charges", color="smoker", box=True, points="outliers",
                            color_discrete_map=SMOKER_MAP, title="Charges by smoking status")
            fig.update_layout(showlegend=False)
            st.plotly_chart(fig, use_container_width=True)
        l, r = st.columns(2)
        with l:
            fig = px.box(df, x="region", y="charges", color="region", title="Charges by region")
            fig.update_layout(showlegend=False)
            st.plotly_chart(fig, use_container_width=True)
        with r:
            fig = px.box(df, x="children", y="charges", color="smoker",
                         color_discrete_map=SMOKER_MAP, title="Charges by number of children")
            st.plotly_chart(fig, use_container_width=True)

    with tab_rel:
        feature = st.radio("Feature", ["age", "bmi"], horizontal=True)
        fig = px.scatter(df, x=feature, y="charges", color="smoker", opacity=.7,
                         color_discrete_map=SMOKER_MAP, trendline="ols",
                         hover_data=["sex", "region", "children"],
                         title=f"Charges vs {feature.upper() if feature == 'bmi' else feature.title()}")
        fig.update_traces(marker=dict(size=7))
        st.plotly_chart(fig, use_container_width=True)

    with tab_bmi:
        tmp = df.copy()
        tmp["BMI category"] = pd.cut(tmp["bmi"], [0, 18.5, 25, 30, 100],
                                     labels=["Underweight", "Normal", "Overweight", "Obese"])
        grp = (tmp.groupby(["BMI category", "smoker"], observed=True)["charges"]
               .median().reset_index())
        fig = px.bar(grp, x="BMI category", y="charges", color="smoker", barmode="group",
                     color_discrete_map=SMOKER_MAP, text_auto=",.0f",
                     title="Median charges by BMI category and smoking")
        st.plotly_chart(fig, use_container_width=True)
        counts = tmp["BMI category"].value_counts().reset_index()
        counts.columns = ["BMI category", "Count"]
        st.plotly_chart(px.pie(counts, names="BMI category", values="Count", hole=.55,
                               title="Share of records by BMI category"), use_container_width=True)

    with tab_corr:
        corr = df.select_dtypes(include=np.number).corr(method="spearman")
        fig = px.imshow(corr, text_auto=".2f", color_continuous_scale="RdBu_r", zmin=-1, zmax=1,
                        title="Spearman correlation — numerical variables", aspect="auto")
        st.plotly_chart(fig, use_container_width=True)
        category = st.selectbox("Charges summary by", ["smoker", "sex", "region"])
        summary = df.groupby(category)["charges"].agg(
            Count="count", Mean="mean", Median="median", Std="std"
        ).sort_values("Median", ascending=False)
        st.dataframe(summary.style.format({"Mean": "{:,.2f}", "Median": "{:,.2f}", "Std": "{:,.2f}"}),
                     use_container_width=True)

    with tab_raw:
        st.dataframe(df.describe(include="all").T, use_container_width=True)
        st.dataframe(df.head(100), use_container_width=True, hide_index=True)


# -------------------------------------------------------------------- training
def train_models(df, cv_folds):
    X_train, X_test, y_train, y_test = make_train_test_split(df)
    results, fitted, _ = train_and_evaluate_models(
        X_train, X_test, y_train, y_test, cv=cv_folds, n_jobs=-1)
    best_name = results.iloc[0]["Model"]
    save_model(fitted[best_name], best_name, results, dataset_fingerprint(df))
    _load_model_cached.clear()
    return results, fitted, best_name, (X_test, y_test)


def show_results(results):
    best = results.iloc[0]
    a, b, c, d = st.columns(4)
    a.metric("🏆 Best model", best["Model"])
    b.metric("CV RMSE", money(best["CV RMSE Mean"]))
    c.metric("Test RMSE", money(best["RMSE"]))
    d.metric("Test R²", f"{best['Test R2']:.3f}")

    st.subheader("Model leaderboard")
    st.dataframe(
        results, use_container_width=True, hide_index=True,
        column_config={
            "Model": st.column_config.TextColumn("Model", width="medium"),
            "Train R2": st.column_config.ProgressColumn("Train R²", min_value=0, max_value=1, format="%.3f"),
            "Test R2": st.column_config.ProgressColumn("Test R²", min_value=0, max_value=1, format="%.3f"),
            "CV RMSE Mean": st.column_config.NumberColumn("CV RMSE", format="$%.0f"),
            "CV RMSE Std": st.column_config.NumberColumn("CV Std", format="%.0f"),
            "RMSE": st.column_config.NumberColumn("Test RMSE", format="$%.0f"),
            "MAE": st.column_config.NumberColumn("MAE", format="$%.0f"),
            "MSE": None,
            "R2 Gap": st.column_config.NumberColumn("R² Gap", format="%.3f"),
        })

    l, r = st.columns(2)
    with l:
        fig = px.bar(results.sort_values("CV RMSE Mean"), x="Model", y="CV RMSE Mean",
                     error_y="CV RMSE Std", color="Model", color_discrete_map=MODEL_COLORS,
                     text_auto="$,.0f", title="Cross-validated RMSE (lower is better)")
        fig.update_layout(showlegend=False)
        st.plotly_chart(fig, use_container_width=True)
    with r:
        melt = results.melt(id_vars="Model", value_vars=["Train R2", "Test R2"],
                            var_name="Split", value_name="R²")
        fig = px.bar(melt, x="Model", y="R²", color="Split", barmode="group", text_auto=".3f",
                     color_discrete_sequence=["#60A5FA", "#F59E0B"],
                     title="Train vs Test R² (overfitting check)")
        fig.update_yaxes(range=[0, 1.05])
        st.plotly_chart(fig, use_container_width=True)


def show_diagnostics(results):
    st.subheader("Model diagnostics")
    selected = st.selectbox("Inspect model", results["Model"].tolist(), index=0)
    model = st.session_state["trained_models"][selected]
    X_test, y_test = st.session_state["test_data"]
    y_pred = model.predict(X_test)
    residuals = y_test.to_numpy() - y_pred
    color = MODEL_COLORS.get(selected, "#2DD4BF")

    l, r = st.columns(2)
    with l:
        fig = px.scatter(x=y_test, y=y_pred, opacity=.7,
                         labels={"x": "Actual charges", "y": "Predicted charges"},
                         title=f"{selected}: actual vs predicted")
        fig.update_traces(marker=dict(color=color, size=8, line=dict(width=.5, color="white")))
        lo, hi = float(min(y_test.min(), y_pred.min())), float(max(y_test.max(), y_pred.max()))
        fig.add_shape(type="line", x0=lo, y0=lo, x1=hi, y1=hi, line=dict(dash="dash", color="#F43F5E"))
        st.plotly_chart(fig, use_container_width=True)
    with r:
        fig = px.scatter(x=y_pred, y=residuals, opacity=.7,
                         labels={"x": "Predicted charges", "y": "Residual (actual − predicted)"},
                         title=f"{selected}: residuals")
        fig.update_traces(marker=dict(color=color, size=8, line=dict(width=.5, color="white")))
        fig.add_hline(y=0, line_dash="dash", line_color="#F43F5E")
        st.plotly_chart(fig, use_container_width=True)

    l, r = st.columns(2)
    with l:
        fig = px.histogram(x=residuals, nbins=35, labels={"x": "Residual"},
                           title="Residual distribution", color_discrete_sequence=[color])
        fig.add_vline(x=0, line_dash="dash", line_color="#F43F5E")
        st.plotly_chart(fig, use_container_width=True)
    with r:
        imp = get_importance(model)
        if imp is not None:
            fig = px.bar(imp, orientation="h", labels={"value": "Importance (%)", "index": ""},
                         title="Feature importance", color_discrete_sequence=[color])
            fig.update_layout(showlegend=False)
            st.plotly_chart(fig, use_container_width=True)


# ------------------------------------------------------------------ prediction
def gauge(value, df):
    median, q90, top = df["charges"].median(), df["charges"].quantile(.9), max(df["charges"].max(), value * 1.1)
    fig = go.Figure(go.Indicator(
        mode="gauge+number+delta", value=value,
        number={"prefix": "$", "valueformat": ",.0f"},
        delta={"reference": median, "valueformat": ",.0f", "prefix": "$"},
        title={"text": "vs dataset median"},
        gauge={"axis": {"range": [0, top]}, "bar": {"color": "#2DD4BF"}, "bgcolor": "rgba(0,0,0,0)",
               "steps": [{"range": [0, median], "color": "rgba(45,212,191,.12)"},
                         {"range": [median, q90], "color": "rgba(245,158,11,.14)"},
                         {"range": [q90, top], "color": "rgba(244,63,94,.18)"}],
               "threshold": {"line": {"color": "#F59E0B", "width": 4}, "value": median}}))
    fig.update_layout(height=330, margin=dict(t=60, b=10))
    return fig


def show_prediction(df, model, meta, fingerprint):
    hero("Estimate medical insurance charges",
         "Enter the six model features. The saved pipeline handles imputation, encoding and scaling.",
         badge="🔮 Predict")
    if meta and meta.get("dataset_fingerprint") != fingerprint:
        st.warning("This model was trained on a different dataset than the one currently loaded. Consider retraining.")

    left, right = st.columns(2)
    with left:
        age = st.slider("Age", 18, 100, 35)
        bmi = st.number_input("BMI", 10.0, 80.0, 27.5, 0.1)
        children = st.number_input("Number of children", 0, 10, 1, 1)
    with right:
        sex = st.selectbox("Sex", ["female", "male"])
        smoker = st.selectbox("Smoker", ["no", "yes"])
        region = st.selectbox("Region", ["southwest", "southeast", "northwest", "northeast"])

    if not st.button("Predict insurance charges", type="primary", use_container_width=True):
        return

    record = {"age": age, "sex": sex, "bmi": bmi, "children": children, "smoker": smoker, "region": region}
    try:
        estimate = float(predict_charges(record, model=model)[0])
        other = {**record, "smoker": "yes" if smoker == "no" else "no"}
        pair = predict_charges(pd.DataFrame([{**record, "smoker": "no"}, {**record, "smoker": "yes"}]), model=model)
        ages = list(range(18, 65))
        curve = predict_charges(pd.DataFrame([{**record, "age": a} for a in ages]), model=model)
    except Exception as exc:
        st.exception(exc)
        return

    c1, c2 = st.columns([1, 1.2])
    with c1:
        result_card(money(estimate), f"Estimated charges · {meta['model_name'] if meta else 'model'}")
        st.caption("A model estimate based on training-data patterns, not a guaranteed insurance quote.")
    with c2:
        st.plotly_chart(gauge(estimate, df), use_container_width=True)

    l, r = st.columns(2)
    with l:
        cmp_df = pd.DataFrame({"Smoker": ["no", "yes"], "Estimate": pair})
        fig = px.bar(cmp_df, x="Smoker", y="Estimate", color="Smoker", text_auto="$,.0f",
                     color_discrete_map=SMOKER_MAP, title="Same person: effect of smoking")
        fig.update_layout(showlegend=False)
        st.plotly_chart(fig, use_container_width=True)
    with r:
        fig = px.line(x=ages, y=curve, labels={"x": "Age", "y": "Estimated charges"},
                      title="Estimated charges across ages (other inputs fixed)")
        fig.update_traces(line=dict(color="#2DD4BF", width=3))
        fig.add_trace(go.Scatter(x=[age], y=[estimate], mode="markers", name="You",
                                 marker=dict(size=14, color="#F59E0B", line=dict(width=2, color="white"))))
        fig.update_layout(showlegend=False)
        st.plotly_chart(fig, use_container_width=True)


# ------------------------------------------------------------------------ main
def main():
    st.sidebar.title("🩺 Medical Cost AI")
    st.sidebar.caption("Insurance charges prediction")
    page = st.sidebar.radio("Navigate", ["Project Overview", "Explore Data (EDA)",
                                         "Train & Compare Models", "Predict Charges"])
    st.sidebar.divider()
    uploaded = st.sidebar.file_uploader("Upload insurance.csv", type=["csv"])
    st.sidebar.caption("Expected columns: age, sex, bmi, children, smoker, region, charges")

    if st.sidebar.button("🔄 Reload data & model", use_container_width=True):
        st.cache_data.clear()
        st.cache_resource.clear()
        st.session_state.clear()
        st.rerun()

    try:
        df, source = read_dataset(uploaded)
    except Exception as exc:
        st.error(f"Could not load the dataset: {exc}")
        st.stop()

    if df is None:
        st.warning("Dataset not found. Upload insurance.csv in the sidebar or place it at data/insurance.csv.")
        st.code("Medical Cost Personal project/\n├── main.py\n├── data/\n│   └── insurance.csv\n└── src/")
        st.stop()

    fingerprint = dataset_fingerprint(df)
    reset_stale_state(fingerprint)
    meta = load_metadata()
    saved_model, model_error = get_saved_model()
    if saved_model is not None and meta:
        st.sidebar.success(f"Model: {meta['model_name']}")
        st.sidebar.caption(f"Saved: {meta['saved_at']}")

    if page == "Project Overview":
        hero("Medical Cost Prediction",
             "Understand the data, compare regression models, and estimate individual insurance charges.",
             badge="🩺 Machine Learning Project", level=1)
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Dataset rows", f"{len(df):,}")
        c2.metric("Median charges", money(df["charges"].median()))
        c3.metric("Mean charges", money(df["charges"].mean()))
        c4.metric("Smokers", f"{(df['smoker'] == 'yes').mean():.0%}")

        st.subheader("Project workflow")
        cols = st.columns(5)
        steps = [
            ("📊", "EDA", "Distributions, duplicates, groups and correlations."),
            ("🧹", "Preprocessing", "80/20 split · median + scaling · most-frequent + one-hot."),
            ("🤖", "Modeling", ", ".join(MODEL_NAMES)),
            ("📏", "Evaluation", "CV RMSE, MAE, RMSE, R², train/test gap, residuals."),
            ("🔮", "Prediction", "One saved pipeline: same preprocessing as training."),
        ]
        for col, (icon, title, text) in zip(cols, steps):
            col.markdown(feature_card(icon, title, text), unsafe_allow_html=True)
        st.info("The app provides estimates for educational use, not medical, insurance, or financial advice.")

    elif page == "Explore Data (EDA)":
        show_eda(df, source)

    elif page == "Train & Compare Models":
        hero("Model development & evaluation",
             "All models share the same preprocessing. Cross-validation runs on training data only.",
             badge="🤖 Modeling")
        cv_folds = st.select_slider("Cross-validation folds", options=[3, 4, 5, 6, 7, 8, 10], value=5)
        st.caption("Held-out test split: 20%, random_state=42 — same as the notebooks.")

        if st.button("🚀 Train and compare all models", type="primary", use_container_width=True):
            with st.spinner("Training models and running cross-validation..."):
                try:
                    results, fitted, best_name, test_data = train_models(df, cv_folds)
                    st.session_state.update(model_results=results, trained_models=fitted,
                                            best_model_name=best_name, test_data=test_data)
                    st.success(f"Training complete. Best by CV RMSE: {best_name} · saved to "
                               f"{MODEL_PATH.relative_to(ROOT)}")
                except Exception as exc:
                    st.exception(exc)

        results = st.session_state.get("model_results")
        if results is None and meta and meta.get("dataset_fingerprint") == fingerprint:
            results = pd.DataFrame(meta["results"])
            st.caption(f"Showing results saved at {meta['saved_at']}. Train again to refresh them.")
        elif results is None and meta:
            st.warning("The saved model was trained on a different dataset. Please train again.")
        if model_error:
            st.warning(f"Saved model problem: {model_error}")

        if results is not None:
            show_results(results)
            if "trained_models" in st.session_state:
                show_diagnostics(results)
            else:
                st.info("Train again in this session to see diagnostic plots.")

    elif page == "Predict Charges":
        if model_error:
            st.error(f"Could not load the saved model: {model_error}")
        if saved_model is None:
            hero("Estimate medical insurance charges", "No trained model yet.", badge="🔮 Predict")
            st.warning("Go to Train & Compare Models and train the models first.")
        else:
            show_prediction(df, saved_model, meta, fingerprint)


if __name__ == "__main__":
    main()