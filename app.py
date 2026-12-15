"""Flood risk predictor - Streamlit app.
Run:  streamlit run app.py
Needs flood_model.joblib (created by the notebook) in the same folder.
Optional: results_summary.csv (created by the notebook) for the comparison tab.
"""
import os

import joblib
import numpy as np
import pandas as pd
import streamlit as st

# Force the light theme this layout is designed for (otherwise a dark browser/system makes labels invisible).
# Streamlit reads .streamlit/config.toml at startup, so after the first run restart the app once.
from pathlib import Path

_THEME = """# flood-app-theme v2
[theme]
base = "light"
primaryColor = "#FF5C7A"
backgroundColor = "#F3F9FF"
secondaryBackgroundColor = "#FFFFFF"
textColor = "#1F2A44"
font = "sans serif"
baseFontSize = 17

[browser]
gatherUsageStats = false
"""
try:
    _cfg = Path(".streamlit") / "config.toml"
    if not _cfg.exists() or "flood-app-theme v2" not in _cfg.read_text():
        _cfg.parent.mkdir(exist_ok=True)
        _cfg.write_text(_THEME)
except OSError:
    pass

st.set_page_config(page_title="Flood Risk Predictor", page_icon="🌊", layout="wide", initial_sidebar_state="expanded")

# Risk levels: (lower bound of probability, label, colour emoji)
# NOTE: these cut-offs are a design choice, not a scientific fact. Justify them in the report.
LEVELS = [
    (0.70, "Very High", "😱"),
    (0.50, "High", "😟"),
    (0.30, "Moderate", "🙂"),
    (0.00, "Low", "😄"),
]
LEVEL_COLOR = {"Very High": "#FF4D6D", "High": "#FF8A3D", "Moderate": "#FFC21A", "Low": "#22C39A"}

# Factor groups for the sliders (any factor not listed lands in "Other factors")
GROUPS = [
    ("Climate and water", ["MonsoonIntensity", "ClimateChange", "CoastalVulnerability", "Landslides", "Watersheds"]),
    ("Rivers and infrastructure", ["RiverManagement", "DamsQuality", "DrainageSystems",
                                   "DeterioratingInfrastructure", "TopographyDrainage", "Siltation"]),
    ("Land use and people", ["Deforestation", "Urbanization", "AgriculturalPractices",
                             "Encroachments", "WetlandLoss", "PopulationScore"]),
    ("Governance", ["IneffectiveDisasterPreparedness", "InadequatePlanning", "PoliticalFactors"]),
]


def risk_level(p: float):
    for lo, name, icon in LEVELS:
        if p >= lo:
            return name, icon
    return LEVELS[-1][1], LEVELS[-1][2]


@st.cache_resource
def load_bundle():
    return joblib.load("flood_model.joblib")


try:
    B = load_bundle()
except FileNotFoundError:
    st.error("flood_model.joblib not found. Run the notebook first to train and save the model.")
    st.stop()

FEATURES = B["features"]
fmin, fmax, fmean = B["feat_min"], B["feat_max"], B["feat_mean"]


def preprocess(values: np.ndarray) -> np.ndarray:
    """Same preprocessing as the notebook: clip (IQR bounds) -> standardize."""
    x = np.clip(values, B["clip_low"], B["clip_high"])
    return B["scaler"].transform(pd.DataFrame(x, columns=FEATURES))


def predict(values: np.ndarray) -> np.ndarray:
    return B["model"].predict_proba(preprocess(values))[:, 1]


def linear_coefs(model):
    """Return the coefficient vector if the model (or its base estimator) is linear, else None."""
    for m in (model, getattr(model, "estimator_", None), getattr(model, "base_estimator_", None)):
        if m is not None and hasattr(m, "coef_"):
            return np.ravel(m.coef_)
    return None


def pretty(name: str) -> str:
    out = ""
    for i, ch in enumerate(name):
        out += (" " + ch) if (ch.isupper() and i > 0 and not name[i - 1].isupper()) else ch
    return out


# ---------------------------------------------------------------- look and feel
GROUP_STYLE = [("🌧️", "#3FA2FF"), ("🏗️", "#22C39A"), ("🌳", "#FFB020"), ("🏛️", "#9B6BFF")]
st.markdown(
    """
<style>
@import url('https://fonts.googleapis.com/css2?family=Fredoka:wght@500;600;700&family=Nunito:wght@500;600;700;800&display=swap');
html, body, .stApp { font-family: 'Nunito', 'Trebuchet MS', system-ui, sans-serif; }
[data-testid="stIconMaterial"], [class*="material-symbols"], [class*="material-icons"] {
    font-family: 'Material Symbols Rounded', 'Material Icons' !important; }
h1, h2, h3, .hero-title, .grp-title, .gauge-value, .side-title { font-family: 'Fredoka', 'Nunito', sans-serif; }
[data-testid="stToolbar"], [data-testid="stDecoration"], footer, #MainMenu, .stDeployButton { display: none !important; }
.stApp { background: linear-gradient(180deg, #E8F4FF 0%, #FFF8EC 100%); }
.block-container { padding-top: 3.4rem; max-width: 1240px; }

/* bigger readable text everywhere */
.stMarkdown p, .stMarkdown li { font-size: 1.12rem; }
[data-testid="stWidgetLabel"] p { font-size: 1.08rem !important; font-weight: 800 !important; color: #1F2A44; }
[data-testid="stSliderThumbValue"], [data-testid="stThumbValue"] { font-size: 1.1rem !important; font-weight: 800 !important; }
[data-testid="stCaptionContainer"] p { font-size: 0.98rem !important; }
h2 { font-size: 2rem !important; }

/* hero */
.stMarkdown .hero p.hero-title { font-size: 3.2rem; font-weight: 700; margin: 0; line-height: 1.1; color: #1F2A44; }
.hero-title .gt { background: linear-gradient(90deg, #FF5C7A, #FFB020 45%, #3FA2FF); -webkit-background-clip: text; background-clip: text; color: transparent; }
.stMarkdown .hero p.hero-sub { font-size: 1.28rem; color: #3D4B6B; margin: 0.4rem 0 0.6rem 0; max-width: 760px; }

/* tabs as pills */
.stTabs [data-baseweb="tab-list"] { gap: 0.6rem; border-bottom: none; }
.stTabs [data-baseweb="tab"] { font-size: 1.12rem; font-weight: 800; background: #FFFFFF; border-radius: 999px;
    padding: 0.5rem 1.3rem; border: 2px solid #D8E6F5; height: auto; }
.stTabs [role="tab"], .stTabs [role="tab"] p, .stTabs [role="tab"] div { font-size: 1.15rem !important; font-weight: 800 !important; }
.stTabs [role="tab"] { background: #FFFFFF; border-radius: 999px; border: 2px solid #D8E6F5; padding: 0.45rem 1.3rem; height: auto; }
.stTabs [role="tab"][aria-selected="true"] { background: #FF5C7A; border-color: #FF5C7A; }
.stTabs [aria-selected="true"] p { color: #FFFFFF !important; }
.stTabs [data-baseweb="tab-highlight"], .stTabs [data-baseweb="tab-border"] { display: none; }

/* preset buttons */
.stButton > button p { font-size: 1.12rem !important; font-weight: 800 !important; white-space: nowrap; }
.stButton > button { border-radius: 999px; font-weight: 800; font-size: 1.08rem; padding: 0.55rem 1rem; border-width: 2px; }
.st-key-p_low button { background: #D5F6EC; border-color: #22C39A; color: #0B6B54; }
.st-key-p_avg button { background: #DDEEFF; border-color: #3FA2FF; color: #1A5C9E; }
.st-key-p_high button { background: #FFE0E6; border-color: #FF4D6D; color: #A3203C; }
.st-key-p_rand button { background: #EBDDFF; border-color: #9B6BFF; color: #5A2FB0; }

/* factor group cards */
[class*="st-key-grp_"] { background: #FFFFFF; border-radius: 22px; padding: 1rem 1.3rem 0.5rem 1.3rem; margin-bottom: 1.1rem;
    box-shadow: 0 6px 18px rgba(31,42,68,0.08); border-top: 9px solid #3FA2FF; }
.st-key-grp_1 { border-top-color: #22C39A !important; } .st-key-grp_2 { border-top-color: #FFB020 !important; }
.st-key-grp_3 { border-top-color: #9B6BFF !important; }
.stMarkdown p.grp-title { font-size: 1.45rem; font-weight: 600; color: #1F2A44; margin: 0 0 0.4rem 0; }

/* result card */
.st-key-gauge { position: sticky; top: 1.2rem; }
div[data-testid="stColumn"]:has(.st-key-gauge) { align-self: stretch; }
.gauge-card { background: #FFFFFF; border-radius: 28px; padding: 1.2rem 1.4rem 1.1rem 1.4rem; color: #1F2A44; border: 4px solid var(--lc); box-shadow: 0 10px 28px rgba(31,42,68,0.14); }
.stMarkdown .gauge-card p.gauge-label { font-size: 1.1rem; color: #5A6788; margin: 0; font-weight: 700; }
.stMarkdown .gauge-card p.gauge-value { font-size: 4.4rem; font-weight: 700; line-height: 1.05; margin: 0.1rem 0 0.5rem 0; color: var(--lc); }
.pill { display: inline-block; color: #fff; font-weight: 800; padding: 0.4rem 1.1rem; border-radius: 999px; font-size: 1.2rem; }
.stMarkdown .gauge-card p.gauge-note { font-size: 1.02rem; color: #5A6788; margin: 0.7rem 0 0 0; }

/* sidebar */
[data-testid="stSidebar"] { background: linear-gradient(180deg, #FFFFFF, #EAF3FF); border-right: none; }
.stMarkdown p.side-title { font-size: 1.4rem; font-weight: 700; color: #1F2A44; margin: 0 0 0.5rem 0; }
.model-chip { background: #FFE9A8; color: #6B4A00; font-weight: 800; border-radius: 14px; padding: 0.5rem 0.8rem; font-size: 0.95rem; margin-bottom: 0.6rem; word-break: break-all; }
.side-row { display: flex; justify-content: space-between; align-items: center; padding: 0.4rem 0; border-bottom: 1px dashed #C9DAEE; font-size: 1.05rem; }
.side-row span:first-child { color: #5A6788; } .side-row span:last-child { font-weight: 800; color: #1F2A44; }
.legend-dot { display: inline-block; width: 0.95rem; height: 0.95rem; border-radius: 50%; margin-right: 0.55rem; }
</style>
""",
    unsafe_allow_html=True,
)


def gauge_svg(p: float, color: str) -> str:
    """River staff gauge: a vertical ruler whose 'water' rises with the flood probability."""
    top, bottom = 16.0, 344.0
    h = bottom - top

    def y(t):
        return bottom - h * t

    parts = [f'<svg viewBox="0 0 250 360" width="100%" style="max-width:290px;display:block;margin:0.4rem auto 0 auto" role="img" '
             f'aria-label="Flood probability gauge at {p:.0%}">']
    parts.append(f'<rect x="70" y="{top}" width="46" height="{h}" rx="12" fill="#F1F7FF" stroke="#1F2A44" stroke-width="2.5"/>')
    wy = y(min(max(p, 0.0), 1.0))
    parts.append(f'<clipPath id="cp"><rect x="70" y="{top}" width="46" height="{h}" rx="12"/></clipPath>')
    parts.append(f'<rect x="70" y="{wy:.1f}" width="46" height="{bottom - wy + 2:.1f}" fill="{color}" clip-path="url(#cp)"/>')
    for k in range(11):
        t = k / 10
        long = k % 5 == 0
        parts.append(f'<line x1="{56 if long else 62}" y1="{y(t):.1f}" x2="70" y2="{y(t):.1f}" stroke="#1F2A44" stroke-width="2"/>')
        if k % 2 == 0:
            parts.append(f'<text x="52" y="{y(t) + 5:.1f}" font-size="14" font-weight="700" text-anchor="end" fill="#5A6788">{int(t * 100)}%</text>')
    edges = [(0.0, 0.30, "Low"), (0.30, 0.50, "Moderate"), (0.50, 0.70, "High"), (0.70, 1.0, "Very High")]
    for lo, hi, name in edges:
        parts.append(f'<rect x="124" y="{y(hi):.1f}" width="12" height="{y(lo) - y(hi):.1f}" rx="3" fill="{LEVEL_COLOR[name]}"/>')
        parts.append(f'<text x="144" y="{(y(lo) + y(hi)) / 2 + 5:.1f}" font-size="14.5" font-weight="700" fill="#1F2A44">{name}</text>')
    parts.append(f'<polygon points="140,{wy - 8:.1f} 140,{wy + 8:.1f} 124,{wy:.1f}" fill="#1F2A44"/>')
    parts.append(f'<line x1="70" y1="{wy:.1f}" x2="124" y2="{wy:.1f}" stroke="#1F2A44" stroke-width="2.5"/>')
    parts.append("</svg>")
    return "".join(parts)


HERO_WAVE = (
    '<svg viewBox="0 0 360 16" width="360" height="16" aria-hidden="true"><defs><linearGradient id="wg" x1="0" x2="1">'
    '<stop offset="0" stop-color="#FF5C7A"/><stop offset="0.5" stop-color="#FFB020"/><stop offset="1" stop-color="#3FA2FF"/></linearGradient></defs>'
    '<path d="M0 8 Q 10 0 20 8 T 40 8 T 60 8 T 80 8 T 100 8 T 120 8 T 140 8 T 160 8 T 180 8 T 200 8 T 220 8 T 240 8 T 260 8 T 280 8 T 300 8 T 320 8 T 340 8 T 360 8" '
    'fill="none" stroke="url(#wg)" stroke-width="4" stroke-linecap="round"/></svg>'
)
st.markdown(
    '<div class="hero"><p class="hero-title"><span class="gt">Flood Risk Predictor</span> 🌊</p>'
    '<p class="hero-sub">Tell us how an area looks, and the gauge shows its flood risk right away. '
    'Then see which factors make it better or worse.</p>' + HERO_WAVE + "</div>",
    unsafe_allow_html=True,
)

# ---------------------------------------------------------------- sidebar: model card
with st.sidebar:
    m = B["metrics"]
    st.markdown('<p class="side-title">🤖 About the model</p>', unsafe_allow_html=True)
    st.markdown(
        f'<div class="model-chip">{B["model_name"]}</div>'
        f'<div class="side-row"><span>Family</span><span>{B["family"]}</span></div>'
        f'<div class="side-row"><span>Labels used</span><span>{B["label_fraction"]:.0%}</span></div>'
        f'<div class="side-row"><span>Accuracy</span><span>{m["accuracy"]:.1%}</span></div>'
        f'<div class="side-row"><span>F1 score</span><span>{m["f1"]:.3f}</span></div>'
        f'<div class="side-row"><span>AUC</span><span>{m["auc"]:.3f}</span></div>',
        unsafe_allow_html=True,
    )
    st.markdown('<p class="side-title" style="margin-top:1.5rem">🚦 Risk levels</p>', unsafe_allow_html=True)
    bounds = {"Low": f"below {LEVELS[2][0]:.0%}", "Moderate": f"{LEVELS[2][0]:.0%} to {LEVELS[1][0]:.0%}",
              "High": f"{LEVELS[1][0]:.0%} to {LEVELS[0][0]:.0%}", "Very High": f"{LEVELS[0][0]:.0%} and above"}
    st.markdown(
        "".join(
            f'<div class="side-row"><span><span class="legend-dot" style="background:{LEVEL_COLOR[n]}"></span>{n}</span>'
            f"<span>{bounds[n]}</span></div>"
            for _, n, _ in reversed(LEVELS)
        ),
        unsafe_allow_html=True,
    )
    st.caption("The model itself decides flood / no flood at 50%. The four levels are just a friendly reading aid.")

tab1, tab2, tab3 = st.tabs(["🏠 Single area", "📄 Batch (CSV)", "🧪 Semi-supervised methods"])

# ---------------------------------------------------------------- single prediction
for i, f in enumerate(FEATURES):
    st.session_state.setdefault(f, int(min(max(round(fmean[i]), fmin[i]), fmax[i])))


def set_preset(kind: str):
    rng = np.random.default_rng()
    for i, f in enumerate(FEATURES):
        lo, hi, mu = int(fmin[i]), int(fmax[i]), float(fmean[i])
        if kind == "low":
            v = round(mu - 2.5)
        elif kind == "high":
            v = round(mu + 2.5)
        elif kind == "random":
            v = int(rng.integers(lo, hi + 1))
        else:
            v = round(mu)
        st.session_state[f] = int(min(max(v, lo), hi))


with tab1:
    pc = st.columns([1.1, 1.15, 1.35, 1.15, 1.3])
    pc[0].button("🌤️ Calm", key="p_low", on_click=set_preset, args=("low",), use_container_width=True)
    pc[1].button("⛅ Average", key="p_avg", on_click=set_preset, args=("avg",), use_container_width=True)
    pc[2].button("⛈️ Stressed", key="p_high", on_click=set_preset, args=("high",), use_container_width=True)
    pc[3].button("🎲 Random", key="p_rand", on_click=set_preset, args=("random",), use_container_width=True)

    left, right = st.columns([3, 2], gap="large")

    with left:
        listed = {f for _, fs in GROUPS for f in fs}
        groups = [(t, [f for f in fs if f in FEATURES]) for t, fs in GROUPS]
        other = [f for f in FEATURES if f not in listed]
        if other:
            groups.append(("Other factors", other))
        for gi, (title, feats) in enumerate(groups):
            if not feats:
                continue
            emoji = GROUP_STYLE[gi][0] if gi < len(GROUP_STYLE) else "📌"
            with st.container(key=f"grp_{gi}"):
                st.markdown(f'<p class="grp-title">{emoji} {title}</p>', unsafe_allow_html=True)
                cols = st.columns(2)
                for j, f in enumerate(feats):
                    i = FEATURES.index(f)
                    with cols[j % 2]:
                        st.slider(pretty(f), int(fmin[i]), int(fmax[i]), key=f)

    vals = [st.session_state[f] for f in FEATURES]
    x_raw = np.array([vals], dtype=float)
    p = float(predict(x_raw)[0])
    name, icon = risk_level(p)
    color = LEVEL_COLOR[name]
    verdict = "🌊 Flood (class 1)" if p >= 0.5 else "☀️ No flood (class 0)"

    with right:
        with st.container(key="gauge"):
            st.markdown(
                f'<div class="gauge-card" style="--lc:{color}">'
                '<p class="gauge-label">Flood probability</p>'
                f'<p class="gauge-value">{p:.1%}</p>'
                f'<span class="pill" style="background:{color}">{icon} {name} risk</span>'
                f'{gauge_svg(p, color)}'
                f'<p class="gauge-note">Model decision at 50%: <b>{verdict}</b></p>'
                "</div>",
                unsafe_allow_html=True,
            )

    # ---- explanation of the prediction
    st.subheader("🔍 Why this risk?")
    coefs = linear_coefs(B["model"])
    if coefs is None:
        st.info("Factor-level explanation is available only for linear models (e.g. Logistic Regression).")
    else:
        z = preprocess(x_raw)[0]
        contrib = coefs * z
        ex = (pd.DataFrame({"Factor": [pretty(f) for f in FEATURES], "Contribution": contrib})
              .sort_values("Contribution", ascending=False))
        up = ex[ex["Contribution"] > 0].head(5)
        down = ex[ex["Contribution"] < 0].sort_values("Contribution").head(3)

        a, b = st.columns(2)
        with a:
            st.markdown("**🔺 Factors pushing the risk up**")
            if up.empty:
                st.write("None: every factor is at or below the average area.")
            else:
                st.bar_chart(up.set_index("Factor")["Contribution"], horizontal=True, color="#FF4D6D")
        with b:
            st.markdown("**🔻 Factors pulling the risk down**")
            if down.empty:
                st.write("None: every factor is at or above the average area.")
            else:
                st.bar_chart(down.set_index("Factor")["Contribution"], horizontal=True, color="#22C39A")
        st.caption(
            "Contribution = model coefficient × standardized factor value: how much each factor moves "
            "the log-odds of flooding compared with an average area. It describes the model, not a proven cause."
        )

# ---------------------------------------------------------------- batch prediction
with tab2:
    st.write(f"Upload a CSV with these {len(FEATURES)} columns (extra columns are ignored):")
    st.code(", ".join(FEATURES), language=None)
    up_file = st.file_uploader("CSV file", type="csv")
    if up_file is not None:
        d = pd.read_csv(up_file)
        missing = [c for c in FEATURES if c not in d.columns]
        if missing:
            st.error(f"Missing columns: {missing}")
        else:
            d["flood_probability"] = predict(d[FEATURES].values.astype(float))
            d["prediction"] = np.where(d["flood_probability"] >= 0.5, "Flood", "No flood")
            d["risk_level"] = d["flood_probability"].apply(lambda p: risk_level(p)[0])
            st.dataframe(d, use_container_width=True)
            st.bar_chart(d["risk_level"].value_counts().reindex([l[1] for l in reversed(LEVELS)]).fillna(0))
            st.download_button("Download results", d.to_csv(index=False).encode(), "predictions.csv", "text/csv")

# ---------------------------------------------------------------- supervised vs semi-supervised
with tab3:
    st.subheader("Which method uses the unlabeled data best?")
    if not os.path.exists("results_summary.csv"):
        st.info("results_summary.csv not found. Run the notebook (section 8) to create it.")
    else:
        S = pd.read_csv("results_summary.csv")
        S["label %"] = (S["frac"] * 100).round().astype(int)

        # best configuration of each family = highest mean F1 over all label fractions
        best = (S.groupby(["family", "model"])["f1_mean"].mean().reset_index()
                .sort_values("f1_mean", ascending=False).groupby("family").head(1))
        st.markdown("**Best configuration of each family** (mean F1 over all label fractions)")
        st.dataframe(best.rename(columns={"f1_mean": "mean F1"}).round(4), hide_index=True)

        curve = pd.DataFrame({
            f"{fam}: {mdl}": S[S["model"] == mdl].set_index("label %")["f1_mean"]
            for fam, mdl in best[["family", "model"]].values
        }).sort_index()
        st.markdown("**F1 on the test set vs. % of labeled training data**")
        st.line_chart(curve)

        if "Supervised" not in S["family"].values:
            # semi-supervised-only study: compare the methods with each other
            fam = S.groupby(["family", "label %"])["f1_mean"].max().unstack(0)
            st.markdown("**Best F1 of each method at every label fraction**")
            st.dataframe(fam.round(4))
            leader = fam.idxmax(axis=1)
            if leader.nunique() == 1:
                st.success(f"{leader.iloc[0]} gives the best F1 at every label fraction "
                           f"({fam.max(axis=1).iloc[0]:.3f} at {fam.index[0]}% labels, {fam.max(axis=1).iloc[-1]:.3f} at {fam.index[-1]}%).")
            else:
                st.info("The best method changes with the share of labels; see the table above.")
        else:
            sup = S[S["family"] == "Supervised"].groupby("label %")["f1_mean"].max()
            semi = S[S["family"] != "Supervised"].groupby("label %")["f1_mean"].max()
            gain = pd.DataFrame({"Best supervised F1": sup, "Best semi-supervised F1": semi})
            gain["Gain (semi - sup)"] = gain["Best semi-supervised F1"] - gain["Best supervised F1"]
            st.markdown("**Gain of the best semi-supervised method over the best supervised one**")
            st.dataframe(gain.round(4))
            wins = int((gain["Gain (semi - sup)"] > 0).sum())
            if wins == 0:
                st.info("The semi-supervised methods did **not** beat the best supervised model at any label fraction.")
            elif gain["Gain (semi - sup)"].max() < 0.01:
                st.info(f"Semi-supervised learning scored slightly higher at {wins} of {len(gain)} fractions, but the largest gain "
                        f"is only {gain['Gain (semi - sup)'].max():+.4f} F1, so in practice both perform the same here.")
            else:
                st.success(f"Semi-supervised learning beat the best supervised model at {wins} of {len(gain)} label fractions "
                           f"(largest gain: {gain['Gain (semi - sup)'].max():+.4f} F1).")

        with st.expander("All models × label fraction (F1, mean over random label masks)"):
            st.dataframe(S.pivot(index=["family", "model"], columns="label %", values="f1_mean").round(4))
