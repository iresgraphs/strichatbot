# app.py
import os
import re
import html
import logging

import certifi
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import altair as alt

import streamlit as st
from openai import OpenAI

from src.multi_agent import MultiDBAgent
from src.qualitative_agent import QualitativeAgent
from src.data_loader import load_data
from src.config import (
    NEW_DATA_PATH,
    REFORMS_DATA_PATH,
    OECD_AVERAGE,
    SAMPLE_AVERAGE,
    SECTOR_CODES,
    SECTOR_DESCRIPTIONS,
    STRI_DEFINITION,
    REGIONAL_AVERAGES,
)

# Path to the wide-format qualitative measures DB (one row per measure, with
# Answer_in_YYYY / STRI_in_YYYY columns). Add `QUAL_DATA_PATH = "..."` to config.py
# to enable measure-level recent changes; until then the pane falls back to reforms.csv.
try:
    from src.config import QUAL_DATA_PATH
except Exception:  # noqa
    QUAL_DATA_PATH = None

# Path to the short screen-recording shown (on click) in the Ask ASTRID tab.
# Set HOWTO_VIDEO_PATH in config.py to override; otherwise this local default is used.
try:
    from src.config import HOWTO_VIDEO_PATH
except Exception:  # noqa
    HOWTO_VIDEO_PATH = "astrid.mp4"

# ---------------------------------------------------------------------------
# Setup
# ---------------------------------------------------------------------------
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("astrid")

os.environ["SSL_CERT_FILE"] = certifi.where()
os.environ["REQUESTS_CA_BUNDLE"] = certifi.where()

st.set_page_config(page_title="ASTRID · STRI Analytics", page_icon="🛰️", layout="wide")

# User inputs for authentication 
authenticator = st.text_input("Enter the authentication password", type="password") 
# Set your desired password here 
AUTH_PASSWORD = st.secrets["password"] 
if authenticator != AUTH_PASSWORD: 
    st.warning("Please enter the correct password to access the app.") 
    st.stop()

# OECD-inspired palette: deep teal -> cyan -> light green
TEAL = "#0896B8"
CYAN = "#0AB8DF"
GREEN = "#5BC5A7"
INK = "#143642"
QUAL_MODEL = "gpt-4.1-mini"

api_key = st.secrets["openai_api_key"]
# Make the bare OpenAI() clients used inside the agents pick up the key.
os.environ["OPENAI_API_KEY"] = api_key

# Sector helpers (SECTOR_DESCRIPTIONS keys are mixed-case, so match on upper)
SECTOR_NAMES = sorted({v.title() for v in SECTOR_CODES.values()})
NAME_TO_CODE = {v.title(): k for k, v in SECTOR_CODES.items()}
DESC_BY_UPPER = {k.upper(): v for k, v in SECTOR_DESCRIPTIONS.items()}


# ---------------------------------------------------------------------------
# Styling
# ---------------------------------------------------------------------------
def inject_css():
    st.markdown(
        """
        <!-- Made with ♥ by Jasmin -->
        <style>
        @import url('https://fonts.googleapis.com/css2?family=Sora:wght@400;600;700&family=Inter:wght@400;500;600&display=swap');

        :root{ --teal:#0896B8; --cyan:#0AB8DF; --green:#5BC5A7; --ink:#143642;}
        .stApp{
            background:
                radial-gradient(1200px 500px at 12% -8%, #E5F7F4 0%, rgba(229,247,244,0) 55%),
                radial-gradient(1000px 450px at 110% 0%, #E2F6FC 0%, rgba(226,246,252,0) 50%),
                #FBFEFE;
        }
        h1,h2,h3,h4{ font-family:'Sora',sans-serif !important; color:var(--ink); letter-spacing:-.01em;}
        p,span,div,label,li{ font-family:'Inter',sans-serif;}

        .hero{
            border-radius:22px; padding:34px 38px; margin:4px 0 22px;
            background:linear-gradient(120deg,#0896B8 0%,#0AB8DF 52%,#5BC5A7 100%);
            color:#fff; position:relative; overflow:hidden;
            box-shadow:0 18px 40px -22px rgba(8,150,184,.65);
        }
        .hero h1{ color:#fff !important; font-size:2.4rem; margin:0 0 6px;}
        .hero p{ color:#EAFBFF; font-size:1.02rem; max-width:640px; margin:0; line-height:1.5;}
        .hero .badge{ display:inline-block; font-size:.72rem; font-weight:600; letter-spacing:.14em;
            text-transform:uppercase; background:rgba(255,255,255,.18); padding:5px 12px;
            border-radius:999px; margin-bottom:14px;}
        .hero .glow{ position:absolute; right:-60px; top:-60px; width:260px; height:260px;
            border-radius:50%; background:radial-gradient(circle, rgba(255,255,255,.30), rgba(255,255,255,0) 70%);}

        .grid{ display:grid; gap:14px;}
        .cap-grid{ grid-template-columns:repeat(3,1fr);}
        .stat-grid{ grid-template-columns:repeat(4,1fr);}
        .card{ background:#fff; border:1px solid #E4F1F1; border-radius:16px; padding:18px;
            box-shadow:0 10px 26px -22px rgba(20,54,66,.45);}
        .card .ic{ font-size:1.35rem;}
        .card h4{ margin:.45rem 0 .25rem; font-size:1.02rem;}
        .card p{ margin:0; color:#52646B; font-size:.86rem; line-height:1.45;}

        .stat .k{ font-family:'Sora'; font-size:1.9rem; font-weight:700; color:var(--teal); line-height:1;}
        .stat .l{ font-size:.78rem; color:#5C6E74; margin-top:6px; text-transform:uppercase; letter-spacing:.08em;}

        .hl{ border-radius:16px; padding:18px 20px; color:#fff;}
        .hl.low{ background:linear-gradient(120deg,#37b58f,#5BC5A7);}
        .hl.high{ background:linear-gradient(120deg,#0896B8,#0AB8DF);}
        .hl .lab{ font-size:.74rem; letter-spacing:.1em; text-transform:uppercase; opacity:.9;}
        .hl .cou{ font-family:'Sora'; font-size:2rem; font-weight:700; margin:2px 0;}
        .hl .sc{ font-size:.9rem; opacity:.95;}

        .pill{ display:inline-block; background:#EAF8F6; color:#0e7a72; border:1px solid #cfeee7;
            border-radius:999px; padding:4px 11px; font-size:.78rem; margin:3px 5px 3px 0;}
        .reform-card{ background:#fff; border:1px solid #E4F1F1; border-left:4px solid var(--cyan);
            border-radius:12px; padding:12px 14px; margin-bottom:10px;}
        .mover{ display:flex; justify-content:space-between; padding:7px 0; border-bottom:1px solid #eef4f5;}

        .stButton>button{ border-radius:12px; border:1px solid #BFE7E3; background:#fff; color:#0c6f80;
            font-weight:500; font-size:.86rem; padding:.5rem .8rem; transition:all .15s ease; box-shadow:none;}
        .stButton>button:hover{ border-color:var(--teal); color:#075b6b; background:#F0FBFA; transform:translateY(-1px);}
        button[kind="primary"], button[data-testid="baseButton-primary"]{
            background:linear-gradient(120deg,#0896B8,#0AB8DF) !important; color:#fff !important;
            border:none !important; font-weight:600 !important;}

        .stTabs [data-baseweb="tab-list"]{ gap:8px;}
        .stTabs [data-baseweb="tab"]{ border-radius:10px 10px 0 0; padding:8px 18px; font-weight:600; color:#5C6E74;}
        .stTabs [aria-selected="true"]{ color:var(--teal); background:#EAF8F8;}
        [data-testid="stChatMessage"]{ background:#fff; border:1px solid #E6F2F2; border-radius:16px;}
        .sec-label{ font-size:.78rem; font-weight:600; letter-spacing:.12em; text-transform:uppercase;
            color:var(--teal); margin:18px 0 8px;}
        .stTextArea textarea{ border-radius:14px; border:1px solid #CDE9E7;}
        </style>
        """,
        unsafe_allow_html=True,
    )


# ---------------------------------------------------------------------------
# Data loading + derived stats
# ---------------------------------------------------------------------------
@st.cache_data(show_spinner="Loading STRI data…")
def cached_load_all(path_quant, path_reforms, sample_quant, sample_reforms):
    df_quant = load_data(path_quant, sample_quant / 100)
    df_reforms = load_data(path_reforms, sample_reforms / 100)
    return df_quant, df_reforms


def load_qualitative(path):
    """Load the wide-format measures DB RAW (no column dropping, unlike load_data)."""
    ext = os.path.splitext(path)[1].lower()
    if ext == ".csv":
        return pd.read_csv(path, low_memory=False)
    if ext in (".xls", ".xlsx"):
        return pd.read_excel(path)
    if ext == ".dta":
        return pd.read_stata(path)
    raise ValueError(f"Unsupported qualitative DB format: {ext}")


@st.cache_data(show_spinner="Loading qualitative measures DB…")
def cached_load_qual(path):
    """Load the full wide-format measures DB for the chat agent (no sampling)."""
    if not path:
        return None
    return load_qualitative(path)


@st.cache_data(show_spinner=False)
def compute_overview(df):
    """Headline stats + overall-score ranking for the latest year."""
    d = df.copy()
    d.columns = [str(c).lower() for c in d.columns]
    out = {"ok": False}
    try:
        d["score"] = pd.to_numeric(d["score"], errors="coerce")
        d["year"] = pd.to_numeric(d["year"], errors="coerce")
        d["sector"] = d["sector"].astype(str)
        d["policy_area"] = d["policy_area"].astype(str)
        years = sorted(int(y) for y in d["year"].dropna().unique())
        latest = years[-1]

        overall = d[(d["sector"] == "ALLSEC") & (d["policy_area"] == "STRI") & (d["year"] == latest)]
        if overall.empty:
            overall = d[(d["sector"] == "ALLSEC") & (d["year"] == latest)]
        rank = (
            overall.dropna(subset=["score"])
            .groupby("country", as_index=False)["score"].mean()
            .sort_values("score").reset_index(drop=True)
        )
        out.update(
            ok=not rank.empty,
            n_countries=int(d["country"].nunique()),
            n_sectors=int(d.loc[d["sector"] != "ALLSEC", "sector"].nunique()),
            year_min=years[0], year_max=latest, ranking=rank,
            least=(rank.iloc[0]["country"], float(rank.iloc[0]["score"])),
            most=(rank.iloc[-1]["country"], float(rank.iloc[-1]["score"])),
        )
    except Exception as e:  # noqa
        logger.warning("Overview computation failed: %s", e)
    return out


@st.cache_data(show_spinner=False)
def compute_movers(df):
    """Year-on-year change in overall score: who liberalised, who tightened."""
    d = df.copy()
    d.columns = [str(c).lower() for c in d.columns]
    try:
        d["score"] = pd.to_numeric(d["score"], errors="coerce")
        d["year"] = pd.to_numeric(d["year"], errors="coerce")
        base = d[(d["sector"] == "ALLSEC") & (d["policy_area"] == "STRI")]
        if base.empty:
            base = d[d["sector"] == "ALLSEC"]
        base = base.dropna(subset=["score", "year"])
        years = sorted(base["year"].unique())
        if len(years) < 2:
            return pd.DataFrame(), None, None
        latest, prev = int(years[-1]), int(years[-2])
        a = base[base["year"] == latest].groupby("country")["score"].mean()
        b = base[base["year"] == prev].groupby("country")["score"].mean()
        m = pd.DataFrame({"latest": a, "prev": b}).dropna()
        m["delta"] = m["latest"] - m["prev"]
        return m.reset_index(), latest, prev
    except Exception as e:  # noqa
        logger.warning("Movers computation failed: %s", e)
        return pd.DataFrame(), None, None


@st.cache_data(show_spinner=False)
def prep_reforms(dfr):
    """Standardise the narrative reforms frame (fallback source for the changes pane)."""
    d = dfr.copy()
    d.columns = [str(c).lower() for c in d.columns]
    skip = {"country", "sector", "year"}
    text_col, best = None, -1
    for c in d.columns:
        if c in skip:
            continue
        avg = d[c].astype(str).str.len().mean()
        if pd.notna(avg) and avg > best:
            best, text_col = avg, c
    d["__text"] = d[text_col].astype(str) if text_col else ""

    def yr(v):
        nums = re.findall(r"\d{4}", str(v))
        return max(int(n) for n in nums) if nums else -1

    d["__yr"] = d["year"].map(yr) if "year" in d.columns else -1
    d["country"] = d["country"].astype(str).str.strip()
    return d


def country_spectrum_altair(rank):
    data = rank.copy().reset_index(drop=True)
    data["Rank"] = data.index + 1
    oecd_row = pd.DataFrame({"country": ["OECD"], "score": [OECD_AVERAGE]})
    data = pd.concat([data, oecd_row], ignore_index=True)
    data = data.sort_values("score").reset_index(drop=True)
    data["Rank"] = range(1, len(data) + 1)
    order = data["country"].tolist()
    bars = (
        alt.Chart(data)
        .mark_bar(cornerRadiusTopLeft=2, cornerRadiusTopRight=2)
        .encode(
            x=alt.X("country:N", sort=order, title=None,
                    axis=alt.Axis(labelAngle=-90, labelFontSize=8)),
            y=alt.Y("score:Q", title="Overall STRI"),
            color=alt.Color("score:Q", legend=None, scale=alt.Scale(range=[GREEN, CYAN, TEAL])),
            tooltip=[alt.Tooltip("Rank:Q"), alt.Tooltip("country:N", title="Country"),
                     alt.Tooltip("score:Q", title="STRI", format=".4f")],
        )
        .properties(height=300)
    )
    rule = (
        alt.Chart(pd.DataFrame({"y": [SAMPLE_AVERAGE]}))
        .mark_rule(color=INK, strokeDash=[4, 3])
        .encode(y="y:Q")
    )
    return (bars + rule).configure_view(strokeOpacity=0)


# ---------------------------------------------------------------------------
# Qualitative measures DB: recent measure-level score changes (no LLM)
# ---------------------------------------------------------------------------
def qual_countries(agent):
    col = agent.columns["country"]
    if col not in agent.df.columns:
        return []
    vals = agent.df[col].dropna().astype(str).str.strip().unique()
    return sorted(v for v in vals if v and v.lower() not in ("nan", "none"))


def qual_recent_changes(agent, country, n=3):
    """Top measures whose STRI score moved in the latest year transition for a country."""
    structured = {"countries": [country], "sectors": [], "policy_areas": []}
    sub = agent._filter_scope(structured)
    changed = agent._recent_changes(sub)
    return agent._to_records(changed, with_delta=True)[:n]


# ---------------------------------------------------------------------------
# Conversation memory: rewrite follow-ups into standalone queries
# ---------------------------------------------------------------------------
REWRITE_PROMPT = """You are a query-rewriting assistant for ASTRID, an OECD Services Trade \
Restrictiveness Index (STRI) analytics chatbot.
Given the recent conversation and the user's latest message, rewrite the latest message into a single, \
fully self-contained query answerable without the conversation.
- Resolve references like "same but for X", "that country", "do the same", "and Germany?", "what about 2023".
- Carry over the request type (summary, plot/time series, comparison, score, reforms, definition), sector, \
year and other context from earlier turns when the latest message continues them.
- If the latest message is already self-contained, return it unchanged.
- Do NOT answer. Output ONLY the rewritten query, no quotes or preamble."""


def contextualize(client, model, history, new_query):
    if not history:
        return new_query
    convo = "\n".join(f"{m['role'].upper()}: {m['text']}" for m in history[-6:])
    try:
        resp = client.chat.completions.create(
            model=model,
            messages=[
                {"role": "system", "content": REWRITE_PROMPT},
                {"role": "user", "content": f"Conversation so far:\n{convo}\n\nLatest message:\n{new_query}\n\nStandalone query:"},
            ],
            max_tokens=200, temperature=0,
        )
        out = (resp.choices[0].message.content or "").strip().strip('"').strip()
        return out or new_query
    except Exception as e:  # noqa
        logger.warning("Contextualization failed: %s", e)
        return new_query


def build_history(messages):
    hist = []
    for m in messages:
        if m["role"] == "user":
            hist.append({"role": "user", "text": m.get("resolved") or m.get("content", "")})
        else:
            txt = (m.get("message") or "")[:280]
            if txt:
                hist.append({"role": "assistant", "text": txt})
    return hist


def log_feedback(query, model_response, score):
    logger.info("feedback score=%s", score)
    return


# ---------------------------------------------------------------------------
# Overview tab
# ---------------------------------------------------------------------------
CAPABILITIES = [
    ("📊", "Scores", "Exact STRI values for any country, sector and year — the recorded figure, never an average."),
    ("📈", "Visualisations", "Time-series and ranking charts generated on demand from your question."),
    ("⚖️", "Comparisons", "Benchmark countries or sectors side by side against OECD and regional averages."),
    ("📝", "Summaries", "Full country profiles: overall score, top and bottom sectors, year-on-year change."),
    ("📚", "Definitions", "Plain-language explanations of STRI terms, sectors and methodology."),
    ("🏛️", "Reforms", "Recent regulatory changes recorded by country and sector."),
]


def render_overview(df_quant, df_reforms, qual_agent=None):
    st.markdown(
        """
        <div class="hero">
          <div class="glow"></div>
          <div class="badge">OECD · Services Trade Restrictiveness Index</div>
          <h1>Meet ASTRID</h1>
          <p>Your conversational analyst for the STRI. Ask in plain language — ASTRID retrieves
          scores, builds charts, compares economies, explains methodology and tracks reforms.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    ov = compute_overview(df_quant)

    if ov["ok"]:
        cards = [
            (ov["n_countries"], "Countries"), (ov["n_sectors"], "Sectors"),
            (f'{ov["year_min"]}–{ov["year_max"]}', "Years covered"), (f"{OECD_AVERAGE:.3f}", "OECD average"),
        ]
        html_s = '<div class="grid stat-grid">'
        for k, l in cards:
            html_s += f'<div class="card stat"><div class="k">{k}</div><div class="l">{l}</div></div>'
        st.markdown(html_s + "</div>", unsafe_allow_html=True)

        low_c, low_s = ov["least"]
        high_c, high_s = ov["most"]
        c1, c2 = st.columns(2)
        with c1:
            st.markdown(
                f'<div class="hl low"><div class="lab">Most liberal · {ov["year_max"]}</div>'
                f'<div class="cou">{low_c}</div><div class="sc">Overall STRI {low_s:.4f} — the fewest '
                f'recorded restrictions across services.</div></div>', unsafe_allow_html=True)
        with c2:
            st.markdown(
                f'<div class="hl high"><div class="lab">Most restrictive · {ov["year_max"]}</div>'
                f'<div class="cou">{high_c}</div><div class="sc">Overall STRI {high_s:.4f} — the highest '
                f'level of services trade restrictiveness.</div></div>', unsafe_allow_html=True)

        # --- Interactive chart + qualitative recent-changes pane ---
        left, right = st.columns([1.7, 1], gap="large")
        with left:
            st.markdown('<div class="sec-label">Average STRI score per country · hover for detail</div>', unsafe_allow_html=True)
            st.altair_chart(country_spectrum_altair(ov["ranking"]), use_container_width=True)
        with right:
            st.markdown('<div class="sec-label">Most impactful policy changes by country</div>', unsafe_allow_html=True)
            render_recent_changes(df_reforms, qual_agent)

        # --- Definitions + Movers ---
        d1, d2 = st.columns(2, gap="large")
        with d1:
            st.markdown('<div class="sec-label">Definitions</div>', unsafe_allow_html=True)
            render_definitions()
        with d2:
            st.markdown('<div class="sec-label">Who changed the most</div>', unsafe_allow_html=True)
            render_movers(df_quant)

        st.markdown('<div class="sec-label">Regional averages</div>', unsafe_allow_html=True)
        rhtml = '<div class="grid stat-grid">'
        for r in ["Europe", "Americas", "Asia-Pacific", "Africa"]:
            v = REGIONAL_AVERAGES.get(r)
            if v is not None:
                rhtml += f'<div class="card stat"><div class="k">{v:.3f}</div><div class="l">{r}</div></div>'
        st.markdown(rhtml + "</div>", unsafe_allow_html=True)
    else:
        st.info("Headline statistics could not be computed from the loaded sample. Try a larger sample size.")

    st.markdown('<div class="sec-label">What you can ask</div>', unsafe_allow_html=True)
    caps = '<div class="grid cap-grid">'
    for ic, title, desc in CAPABILITIES:
        caps += f'<div class="card"><div class="ic">{ic}</div><h4>{title}</h4><p>{desc}</p></div>'
    st.markdown(caps + "</div>", unsafe_allow_html=True)

    with st.expander("🔎 Browse the raw dataset"):
        st.dataframe(df_quant, use_container_width=True, height=320)


def render_recent_changes(df_reforms, agent=None):
    """Primary source: the shared qualitative measures agent (same instance the chat
    uses). Falls back to reforms.csv if the qualitative DB isn't loaded."""
    if agent is None:
        st.caption("Qualitative measures DB not configured — showing narrative reforms instead. "
                   "Add QUAL_DATA_PATH to config.py to surface measure-level changes.")
        render_country_reforms(df_reforms)
        return

    countries = qual_countries(agent)
    if not countries:
        render_country_reforms(df_reforms)
        return

    country = st.selectbox("Country", countries, key="ov_qual_country", label_visibility="collapsed")
    try:
        recs = qual_recent_changes(agent, country, 3)
    except Exception as e:  # noqa
        logger.warning("qual recent changes failed: %s", e)
        recs = []

    if not recs:
        st.markdown(
            f'<div class="card"><p>No measure-level score changes recorded for '
            f'{html.escape(country)} in the latest update.</p></div>', unsafe_allow_html=True)
        return

    for rec in recs:
        direction = str(rec.get("direction", "") or "")
        delta = rec.get("delta", 0.0) or 0.0
        arrow = "▲" if direction == "tightened" else "▼"
        color = TEAL if direction == "tightened" else "#1aa179"
        sign = "+" if delta > 0 else ""
        sector_name = SECTOR_CODES.get(str(rec.get("sector", "")).upper(), str(rec.get("sector", "")))
        years = str(rec.get("delta_years", "") or "")
        measure = str(rec.get("measure", "") or "")
        if len(measure) > 320:
            measure = measure[:317] + "…"
        st.markdown(
            f'<div class="reform-card">'
            f'<div style="display:flex;justify-content:space-between;align-items:center;">'
            f'<span class="pill">{html.escape(str(sector_name).title())}</span>'
            f'<span style="color:{color};font-weight:600;">{arrow} {sign}{delta:.4f}</span></div>'
            f'<div style="font-size:.72rem;color:#7a8a8f;margin-top:6px;">{html.escape(years)} · {html.escape(direction)}</div>'
            f'<p style="margin-top:6px;font-size:.85rem;color:#3c4d52;line-height:1.45;">{html.escape(measure)}</p>'
            f'</div>', unsafe_allow_html=True)


def render_country_reforms(df_reforms):
    """Fallback pane: narrative reforms from reforms.csv."""
    dprep = prep_reforms(df_reforms)
    countries = sorted(c for c in dprep["country"].unique()
                       if c and c.lower() not in ("nan", "none", ""))
    if not countries:
        st.info("No reforms data available.")
        return
    country = st.selectbox("Country", countries, key="ov_reform_country", label_visibility="collapsed")
    sub = dprep[dprep["country"] == country].sort_values("__yr", ascending=False).head(3)
    if sub.empty:
        st.markdown('<div class="card"><p>No recorded reforms for this country.</p></div>', unsafe_allow_html=True)
        return
    for _, r in sub.iterrows():
        sector_name = SECTOR_CODES.get(str(r.get("sector", "")).upper(), str(r.get("sector", "")))
        year_disp = "" if r.get("__yr", -1) < 0 else str(r.get("year", ""))
        text = r["__text"]
        if len(text) > 360:
            text = text[:357] + "…"
        st.markdown(
            f'<div class="reform-card">'
            f'<div style="display:flex;justify-content:space-between;align-items:center;">'
            f'<span class="pill">{html.escape(str(sector_name).title())}</span>'
            f'<span style="font-weight:600;color:{TEAL};">{html.escape(year_disp)}</span></div>'
            f'<p style="margin-top:8px;font-size:.85rem;color:#3c4d52;line-height:1.45;">{html.escape(text)}</p>'
            f'</div>', unsafe_allow_html=True)


def render_definitions():
    choice = st.selectbox(
        "Term", ["The STRI — the index itself"] + SECTOR_NAMES,
        key="ov_def", label_visibility="collapsed",
    )
    if choice.startswith("The STRI"):
        text = STRI_DEFINITION.strip()
    else:
        code = NAME_TO_CODE.get(choice, "")
        text = DESC_BY_UPPER.get(code.upper(), "No definition available in the STRI knowledge base.")
    st.markdown(
        f'<div class="card"><h4 style="margin-top:0;">{html.escape(choice)}</h4>'
        f'<p style="line-height:1.55;">{html.escape(text)}</p></div>',
        unsafe_allow_html=True,
    )


def render_movers(df_quant):
    m, latest, prev = compute_movers(df_quant)
    if m.empty:
        st.markdown('<div class="card"><p>Not enough years in the sample to compute change.</p></div>',
                    unsafe_allow_html=True)
        return
    libs = m.nsmallest(3, "delta")
    tights = m.nlargest(3, "delta")

    def rows(frame, kind):
        out = ""
        for _, r in frame.iterrows():
            arrow = "▼" if kind == "lib" else "▲"
            color = "#1aa179" if kind == "lib" else TEAL
            sign = "" if r["delta"] < 0 else "+"
            out += (f'<div class="mover"><span style="font-weight:600;color:{INK};">{r["country"]}</span>'
                    f'<span style="color:{color};font-weight:600;">{arrow} {sign}{r["delta"]:.4f}</span></div>')
        return out

    st.markdown(
        f'<div class="card"><div style="font-size:.78rem;color:#5C6E74;margin-bottom:6px;">'
        f'Change in overall STRI · {prev} → {latest}</div>'
        f'<div style="font-weight:600;color:#1aa179;margin:6px 0 2px;">Liberalised most</div>{rows(libs, "lib")}'
        f'<div style="font-weight:600;color:{TEAL};margin:12px 0 2px;">Tightened most</div>{rows(tights, "tight")}'
        f'<div style="font-size:.74rem;color:#7a8a8f;margin-top:10px;">▼ fewer restrictions · ▲ more restrictions</div>'
        f'</div>',
        unsafe_allow_html=True,
    )


# ---------------------------------------------------------------------------
# Chat tab
# ---------------------------------------------------------------------------
EXAMPLES = {
    "Summaries": [
        "Give me a summary of France's STRI situation",
        "Summarise Australia's STRI profile in 2025",
    ],
    "Plots": [
        "Plot the STRI time series for Germany and Italy in telecommunication",
        "Show a ranking chart of all countries in legal services",
    ],
    "Comparisons": [
        "Compare Japan and Korea in legal services in 2025",
        "Compare Canada and the United States in computer services",
    ],
    "Scores · Reforms · Terms": [
        "What is the STRI score for Spain in insurance in 2024?",
        "What reforms has Canada implemented in telecommunication?",
        "What is the STRI and how is it calculated?",
    ],
}


def set_input(text):
    st.session_state.chat_box = text


def render_chat(chatbot, client, model):
    st.markdown("### 💬 Ask ASTRID")

    st.markdown(
        '<div class="card">'
        '<p style="margin:0;line-height:1.55;">'
        '<b>ASTRID</b> is the STRI team\'s conversational analyst. Ask in plain language for '
        'exact STRI scores, on-demand charts, country and sector comparisons, full country '
        'summaries, methodology definitions, recorded reforms, and the latest year-on-year '
        'changes. ASTRID returns the <b>recorded figures</b> (never averages unless you ask for '
        'them) and adds the underlying regulatory measures as context.'
        '</p></div>',
        unsafe_allow_html=True,
    )

    with st.expander("▶️  Watch: how to use ASTRID"):
        if HOWTO_VIDEO_PATH and os.path.exists(HOWTO_VIDEO_PATH):
            st.video(HOWTO_VIDEO_PATH)
        else:
            st.caption(
                f"No demo video found at “{HOWTO_VIDEO_PATH}”. Drop your .mp4 there "
                "(or set HOWTO_VIDEO_PATH in config.py) to show it here."
            )

    st.caption("ASTRID remembers the conversation — try a follow-up like “same question but for Finland”.")

    cols = st.columns([1, 6])
    with cols[0]:
        if st.button("🧹 Clear chat", use_container_width=True):
            st.session_state.messages = []
            st.rerun()

    for m in st.session_state.messages:
        if m["role"] == "user":
            with st.chat_message("user", avatar="🧑"):
                st.markdown(m["content"])
                if m.get("resolved") and m["resolved"].strip() != m["content"].strip():
                    st.caption(f"↳ understood as: *{m['resolved']}*")
        else:
            with st.chat_message("assistant", avatar="🛰️"):
                if m.get("fig") is not None:
                    st.pyplot(m["fig"], use_container_width=True)
                if m.get("message"):
                    st.markdown(m["message"])
                for i, img in enumerate(m.get("images") or []):
                    st.image(img, width=560, caption=f"Figure {i+1}")

    # Question suggestions: only before the conversation has started.
    if not st.session_state.messages:
        st.markdown(
            '<div class="card"><h4>👋 Start the conversation</h4>'
            '<p>Pick an example below to fill the box, edit it if you like, then press <b>Send</b>.</p></div>',
            unsafe_allow_html=True,
        )
        for label, items in EXAMPLES.items():
            st.markdown(f'<div class="sec-label">{label}</div>', unsafe_allow_html=True)
            ecols = st.columns(len(items))
            for col, ex in zip(ecols, items):
                with col:
                    st.button(ex, key=f"ex_{ex}", on_click=set_input, args=(ex,), use_container_width=True)

    st.text_area("Your question", key="chat_box", height=90,
                 placeholder="e.g. Give me a summary of France's STRI situation")
    send = st.button("Send  ➤", type="primary")

    if send:
        user_text = st.session_state.get("chat_box", "").strip()
        if not user_text:
            st.warning("Type a question or pick an example first.")
        else:
            history = build_history(st.session_state.messages)
            with st.spinner("🔍 Analysing…"):
                resolved = contextualize(client, model, history, user_text)
                try:
                    response = chatbot.invoke(resolved)
                except Exception as e:  # noqa
                    response = f"⚠️ Something went wrong while processing your question: {e}"

            st.session_state.messages.append({"role": "user", "content": user_text, "resolved": resolved})
            if isinstance(response, dict):
                st.session_state.messages.append({
                    "role": "assistant", "message": response.get("message", ""),
                    "fig": response.get("fig"), "images": response.get("images") or [],
                })
            else:
                st.session_state.messages.append(
                    {"role": "assistant", "message": str(response), "fig": None, "images": []})
            st.session_state.clear_box = True
            st.rerun()


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    inject_css()

    st.session_state.setdefault("messages", [])
    st.session_state.setdefault("chat_box", "")
    if st.session_state.pop("clear_box", False):
        st.session_state.chat_box = ""

    with st.sidebar:
        st.markdown("## ⚙️ Configuration")
        sample_size = st.slider("Data sample size (%)", 1, 100, 100)
        max_tokens = st.slider("Response length", 50, 4096, 4096, step=50)
        model_version = st.selectbox("AI model", ["gpt-4.1-mini"], index=0)
        st.markdown("---")
        st.markdown(
            "**ASTRID** is the STRI team's internal assistant for exploring the Services "
            "Trade Restrictiveness Index in natural language. It interprets data, it does "
            "not create or modify datasets, and it complements expert judgement."
        )
        st.markdown(
            '<div style="margin-top:34px;text-align:center;font-size:.6rem;'
            'letter-spacing:.06em;color:#9fb3b8;opacity:.45;user-select:none;">'
            'made with &#9825; by Jasmin</div>',
            unsafe_allow_html=True,
        )

    try:
        df_quant, df_reforms = cached_load_all(NEW_DATA_PATH, REFORMS_DATA_PATH, sample_size, sample_size)
    except Exception as e:  # noqa
        st.error(f"🚨 Data loading failed: {e}")
        st.stop()

    # Load the qualitative measures DB for the chat agent (full, unsampled).
    # Without this the chat's MultiDBAgent gets qual_agent=None and never adds
    # regulatory context (and class-8 "latest changes" reports the DB as not loaded).
    df_qual = None
    if QUAL_DATA_PATH:
        try:
            df_qual = cached_load_qual(QUAL_DATA_PATH)
        except Exception as e:  # noqa
            logger.warning("Qualitative DB load failed (%s); chat will run without it.", e)
            df_qual = None
    else:
        logger.warning("QUAL_DATA_PATH not set — chat will run without qualitative context.")

    if "oa_client" not in st.session_state:
        st.session_state.oa_client = OpenAI(api_key=api_key)
    client = st.session_state.oa_client

    sig = (model_version, max_tokens, sample_size, QUAL_DATA_PATH, df_qual is not None)
    if st.session_state.get("chatbot_sig") != sig:
        with st.spinner("🧠 Initialising ASTRID…"):
            try:
                st.session_state.chatbot = MultiDBAgent(
                    df_quant=df_quant, df_reforms=df_reforms, df_qual=df_qual,
                    model=model_version, max_tokens=max_tokens,
                )
                st.session_state.chatbot_sig = sig
            except Exception as e:  # noqa
                st.error(f"🤖 Chatbot initialisation failed: {e}")
                st.stop()
    chatbot = st.session_state.chatbot
    # Single shared qualitative agent: the one MultiDBAgent built from df_qual.
    # The Overview pane reuses it instead of loading the DB a second time.
    qual_agent = getattr(chatbot, "qual_agent", None)

    tab_overview, tab_chat = st.tabs(["🌍  Overview", "💬  Ask ASTRID"])
    with tab_overview:
        render_overview(df_quant, df_reforms, qual_agent)
    with tab_chat:
        render_chat(chatbot, client, model_version)


if __name__ == "__main__":
    main()
