"""UI helpers: global CSS, Plotly theme, hero banner and small HTML components."""
import plotly.graph_objects as go
import plotly.io as pio
import streamlit as st

PALETTE = ["#2DD4BF", "#60A5FA", "#F59E0B", "#F472B6", "#A78BFA", "#34D399"]
MODEL_COLORS = {
    "Linear Regression": "#60A5FA",
    "Decision Tree": "#F59E0B",
    "Random Forest": "#34D399",
    "XGBoost": "#F472B6",
    "LightGBM": "#A78BFA",
}
SMOKER_COLORS = {"yes": "#F43F5E", "no": "#2DD4BF"}


def register_plotly_theme():
    """Apply one consistent look to EVERY Plotly chart in the app."""
    grid = "rgba(148,163,184,.15)"
    pio.templates["medical"] = go.layout.Template(layout=dict(
        font=dict(family="Inter, Segoe UI, sans-serif", color="#E5E7EB", size=13),
        colorway=PALETTE,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        title=dict(font=dict(size=18), x=0.01),
        margin=dict(l=20, r=20, t=60, b=20),
        xaxis=dict(gridcolor=grid, zeroline=False, linecolor=grid),
        yaxis=dict(gridcolor=grid, zeroline=False, linecolor=grid),
        legend=dict(bgcolor="rgba(0,0,0,0)", orientation="h", y=-0.2),
        hoverlabel=dict(bgcolor="#111B2E", font_size=13),
    ))
    pio.templates.default = "plotly_dark+medical"


def inject_css():
    st.markdown("""
<style>
.block-container {padding-top: 1.5rem; padding-bottom: 3rem; max-width: 1250px;}
#MainMenu, footer {visibility: hidden;}

/* Hero banner */
.hero {
    padding: 1.8rem 2rem; border-radius: 20px; margin-bottom: 1.4rem;
    background: linear-gradient(120deg, rgba(45,212,191,.22), rgba(96,165,250,.14) 55%, rgba(167,139,250,.14));
    border: 1px solid rgba(148,163,184,.18);
    box-shadow: 0 10px 40px rgba(0,0,0,.25);
}
.hero h1, .hero h2 {margin: 0 0 .35rem 0; font-weight: 800; letter-spacing: -.5px;}
.hero p, .hero .muted {margin: 0; color: #9CA3AF; font-size: 1rem;}
.badge {display:inline-block; padding: 3px 12px; border-radius: 999px; font-size: .78rem;
        background: rgba(45,212,191,.15); color: #2DD4BF; margin-bottom: .6rem; font-weight: 600;}

/* Metric cards */
[data-testid="stMetric"] {
    background: linear-gradient(145deg, rgba(30,41,59,.85), rgba(15,23,42,.85));
    border: 1px solid rgba(148,163,184,.16); border-radius: 16px; padding: 16px 18px;
    transition: transform .2s ease, border-color .2s ease;
}
[data-testid="stMetric"]:hover {transform: translateY(-3px); border-color: #2DD4BF;}
[data-testid="stMetricValue"] {font-weight: 800;}

/* Feature cards */
.card {
    padding: 1.1rem 1.2rem; border-radius: 16px; height: 100%;
    background: rgba(30,41,59,.55); border: 1px solid rgba(148,163,184,.14);
    transition: transform .2s ease, border-color .2s ease;
}
.card:hover {transform: translateY(-4px); border-color: #60A5FA;}
.card .icon {font-size: 1.6rem;}
.card h4 {margin: .3rem 0 .25rem 0;}
.card p {margin: 0; color: #9CA3AF; font-size: .9rem;}

/* Prediction result */
.result {
    text-align: center; padding: 1.4rem; border-radius: 18px;
    background: linear-gradient(135deg, rgba(45,212,191,.2), rgba(96,165,250,.12));
    border: 1px solid rgba(45,212,191,.4);
}
.result .value {font-size: 2.6rem; font-weight: 800; color: #2DD4BF;}
.result .label {color: #9CA3AF; font-size: .9rem;}

/* Tabs, buttons, sidebar */
.stTabs [data-baseweb="tab-list"] {gap: 6px;}
.stTabs [data-baseweb="tab"] {border-radius: 10px 10px 0 0; padding: 8px 18px;}
.stButton > button[kind="primary"] {
    background: linear-gradient(90deg, #2DD4BF, #60A5FA); color: #06121f;
    font-weight: 700; border: 0; border-radius: 12px; padding: .6rem 1rem;
}
.stButton > button[kind="primary"]:hover {filter: brightness(1.1); transform: translateY(-1px);}
[data-testid="stSidebar"] {border-right: 1px solid rgba(148,163,184,.15);}
h2, h3 {letter-spacing: -.3px;}
</style>
""", unsafe_allow_html=True)


def hero(title, subtitle, badge=None, level=2):
    badge_html = f'<div class="badge">{badge}</div>' if badge else ""
    st.markdown(f'<div class="hero">{badge_html}<h{level}>{title}</h{level}>'
                f'<p>{subtitle}</p></div>', unsafe_allow_html=True)


def feature_card(icon, title, text):
    return (f'<div class="card"><div class="icon">{icon}</div>'
            f'<h4>{title}</h4><p>{text}</p></div>')


def result_card(value, label):
    st.markdown(f'<div class="result"><div class="label">{label}</div>'
                f'<div class="value">{value}</div></div>', unsafe_allow_html=True)