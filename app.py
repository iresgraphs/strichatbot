# app.py
import os
import logging

import certifi
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
import pandas as pd
import streamlit as st
import openai
from openai import OpenAI

from src.multi_agent import MultiDBAgent
from src.data_loader import load_data
from src.config import NEW_DATA_PATH, REFORMS_DATA_PATH, QUAL_DATA_PATH, OECD_AVERAGE

# ----------------------------------------------------------------------------
# Logging (replaces the previous incorrect `from venv import logger`)
# ----------------------------------------------------------------------------
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("astrid")

# SSL certs (kept from the original app)
os.environ["SSL_CERT_FILE"] = certifi.where()
os.environ["REQUESTS_CA_BUNDLE"] = certifi.where()

# ----------------------------------------------------------------------------
# Page config — must be the first Streamlit call
# ----------------------------------------------------------------------------
st.set_page_config(
    page_title="ASTRID · STRI Analytics",
    page_icon="🤖",
    layout="wide",
)

# API key
api_key = st.secrets["openai_api_key"]
openai.api_key = api_key

# OECD-inspired palette
OECD = {
    "cyan": "#0AB8DF",
    "teal": "#0896B8",
    "green": "#46C7A8",
    "lightgreen": "#8FE3C4",
    "dark": "#1F3B47",
    "gray": "#383838",
}

# Example prompts shown as clickable chips (placeholders are editable)
EXAMPLES = [
    "Give the summary for [country]",
    "Plot the time series for [country] in [sector]",
    "Compare [country] and [country] in [sector] in 2025",
    "What is the STRI score for [country] in [sector] in 2025?",
    "What reforms did [country] implement in [sector]?",
    "What is the STRI and how is it calculated?",
]


# ----------------------------------------------------------------------------
# Styling
# ----------------------------------------------------------------------------
def inject_css():
    st.markdown(
        """
        <style>
        :root {
            --oecd-cyan: #0AB8DF;
            --oecd-teal: #0896B8;
            --oecd-green: #46C7A8;
            --oecd-lightgreen: #8FE3C4;
            --oecd-dark: #1F3B47;
            --oecd-gray: #383838;
        }

        .stApp { background: linear-gradient(180deg, #F3FBFB 0%, #EAF7F6 100%); }

        h1, h2, h3, h4 { color: var(--oecd-dark); }

        /* Hero banner */
        .astrid-hero {
            background: linear-gradient(135deg, #0896B8 0%, #0AB8DF 45%, #46C7A8 100%);
            border-radius: 18px;
            padding: 26px 30px;
            color: #ffffff;
            box-shadow: 0 10px 30px rgba(8,150,184,0.25);
            margin-bottom: 8px;
        }
        .astrid-hero h1 { color: #ffffff; margin: 0 0 6px 0; font-size: 2.0rem; letter-spacing: 0.3px; }
        .astrid-hero p { color: rgba(255,255,255,0.92); margin: 0; font-size: 1.02rem; }
        .astrid-badge {
            display:inline-block; background: rgba(255,255,255,0.18);
            border:1px solid rgba(255,255,255,0.35); border-radius: 999px;
            padding: 3px 12px; font-size: 0.78rem; margin-top: 12px; margin-right: 6px;
        }

        /* Capability cards */
        .cap-grid { display:grid; grid-template-columns: repeat(auto-fit, minmax(220px,1fr)); gap:14px; margin-top: 4px; }
        .cap-card {
            background:#ffffff; border-radius:14px; padding:16px 18px;
            border:1px solid #E1F0EF; border-top:4px solid var(--oecd-teal);
            box-shadow: 0 4px 14px rgba(8,150,184,0.07); transition: transform .15s ease, box-shadow .15s ease;
        }
        .cap-card:hover { transform: translateY(-3px); box-shadow: 0 10px 22px rgba(8,150,184,0.16); }
        .cap-card .cap-ico { font-size: 1.5rem; }
        .cap-card h4 { margin: 6px 0 4px 0; font-size: 1.02rem; color: var(--oecd-dark); }
        .cap-card p { margin:0; font-size: 0.86rem; color: #5a6b6e; line-height: 1.35; }

        /* Metric cards */
        [data-testid="stMetric"] {
            background:#ffffff; border-radius:14px; padding:14px 16px;
            border:1px solid #E1F0EF; box-shadow: 0 4px 14px rgba(8,150,184,0.06);
        }
        [data-testid="stMetricValue"] { color: var(--oecd-teal); }

        /* Tabs */
        .stTabs [data-baseweb="tab-list"] { gap: 6px; }
        .stTabs [data-baseweb="tab"] {
            background:#ffffff; border-radius:10px 10px 0 0; padding: 8px 18px;
            border:1px solid #E1F0EF; border-bottom:none; color: var(--oecd-gray);
        }
        .stTabs [aria-selected="true"] {
            background: linear-gradient(135deg, #0896B8, #46C7A8); color:#ffffff !important;
        }

        /* Buttons (also styles example chips) */
        .stButton > button {
            border-radius: 999px; border:1px solid var(--oecd-teal);
            background:#ffffff; color: var(--oecd-teal); font-weight:600;
            padding: 6px 14px; transition: all .15s ease;
        }
        .stButton > button:hover {
            background: linear-gradient(135deg, #0896B8, #46C7A8);
            color:#ffffff; border-color: transparent;
        }
        .stButton > button[kind="primary"] {
            background: linear-gradient(135deg, #0896B8, #0AB8DF); color:#ffffff; border:none;
        }

        /* Chat bubbles */
        [data-testid="stChatMessage"] {
            background:#ffffff; border-radius:14px; border:1px solid #E6F3F2; padding: 4px 8px;
        }

        .astrid-footer { color:#7a8a8c; font-size:0.8rem; text-align:center; margin-top:18px; }
        .login-card {
            max-width: 420px; margin: 8vh auto 0 auto; background:#ffffff;
            border-radius:18px; padding:28px 30px; border:1px solid #E1F0EF;
            box-shadow: 0 14px 40px rgba(8,150,184,0.16); text-align:center;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


# ----------------------------------------------------------------------------
# Session / auth helpers
# ----------------------------------------------------------------------------
def initialize_session():
    defaults = {
        "chatbot": None,
        "messages": [],
        "data_loaded": False,
        "query_text": "",
        "pending_query": None,
        "cfg_token": None,
        "overall_subset": None,
        "authenticated": False,
    }
    for k, v in defaults.items():
        st.session_state.setdefault(k, v)


def check_password() -> bool:
    """Branded password gate. If no `password` secret is set, access is open."""
    try:
        expected = st.secrets["password"]
    except Exception:
        return True  # no password configured -> don't lock anyone out

    if st.session_state.get("authenticated"):
        return True

    st.markdown(
        """
        <div class="login-card">
            <div style="font-size:2.6rem;">🤖</div>
            <h2 style="margin:6px 0 2px 0;">ASTRID</h2>
            <p style="color:#5a6b6e; margin:0 0 14px 0;">STRI Database Analytics Assistant</p>
        </div>
        """,
        unsafe_allow_html=True,
    )
    c1, c2, c3 = st.columns([1, 2, 1])
    with c2:
        pwd = st.text_input("Enter the access password", type="password", key="pwd_input")
        if st.button("Enter", type="primary", use_container_width=True):
            if pwd == expected:
                st.session_state.authenticated = True
                st.rerun()
            else:
                st.error("Incorrect password. Please try again.")
    return False


# ----------------------------------------------------------------------------
# Data helpers
# ----------------------------------------------------------------------------
def get_col(df: pd.DataFrame, target: str):
    """Case-insensitive column lookup so the overview is robust to naming."""
    for c in df.columns:
        if str(c).strip().lower() == target.lower():
            return c
    for c in df.columns:
        if target.lower() in str(c).strip().lower():
            return c
    return None


def build_overall_subset(df: pd.DataFrame) -> pd.DataFrame:
    """Overall country-level STRI scores (sector == ALLSEC, policy_area == STRI)."""
    cc, cs = get_col(df, "country"), get_col(df, "sector")
    cy, cpa, csc = get_col(df, "year"), get_col(df, "policy_area"), get_col(df, "score")
    if not all([cc, cs, cy, cpa, csc]):
        return pd.DataFrame(columns=["country", "year", "score"])

    d = df.copy()
    mask = (
        d[cs].astype(str).str.strip().str.upper() == "ALLSEC"
    ) & (
        d[cpa].astype(str).str.strip().str.upper() == "STRI"
    )
    d = d.loc[mask, [cc, cy, csc]].copy()
    d.columns = ["country", "year", "score"]
    d["score"] = pd.to_numeric(d["score"], errors="coerce")
    d["year"] = pd.to_numeric(d["year"], errors="coerce").astype("Int64")
    d = d.dropna(subset=["score", "year"])
    return d


def country_bar_fig(subset: pd.DataFrame, year: int):
    sub = subset[subset["year"] == year].dropna(subset=["score"]).copy()
    if sub.empty:
        return None
    sub = sub.copy()
    oecd_row = pd.DataFrame({
        "country": ["OECD"],
        "score": [OECD_AVERAGE],
        "year": [year]
    })
    sub = pd.concat([sub, oecd_row], ignore_index=True)
    sub = sub.sort_values("score", ascending=True)

    cmap = LinearSegmentedColormap.from_list(
        "oecd", [OECD["green"], OECD["cyan"], OECD["teal"]]
    )
    n = len(sub)
    colors = [cmap(i / max(n - 1, 1)) for i in range(n)]

    fig, ax = plt.subplots(figsize=(11, 4.8), dpi=100)
    ax.bar(sub["country"], sub["score"], color=colors, edgecolor="white", linewidth=0.4)
    avg = sub["score"].mean()
    ax.axhline(avg, color=OECD["gray"], linestyle="--", linewidth=1, alpha=0.7)
    ax.text(n - 0.5, avg, f"  sample avg {avg:.3f}", va="bottom", ha="right",
            fontsize=8, color=OECD["gray"])
    ax.set_ylabel("Overall STRI score")
    ax.set_xlabel("Country (ISO3)")
    ax.set_title(f"Overall services trade restrictiveness by country — {year}",
                 fontsize=12, color=OECD["dark"], fontweight="bold")
    ax.set_ylim(bottom=0)
    ax.set_xticks(range(n))
    ax.set_xticklabels(sub["country"], rotation=90, fontsize=7)
    for spine in ["top", "right"]:
        ax.spines[spine].set_visible(False)
    fig.tight_layout()
    return fig


def show_data_overview(df: pd.DataFrame):
    tab1, tab2, tab3 = st.tabs(["Preview", "Statistics", "Data Types"])
    with tab1:
        st.dataframe(df, use_container_width=True)
    with tab2:
        st.write("Summary statistics")
        st.dataframe(df.describe(include="all"), use_container_width=True)
    with tab3:
        st.write("Data types and missing values")
        dtype_df = pd.DataFrame({
            "Column": df.columns,
            "Type": df.dtypes.astype(str),
            "Missing Values": df.isna().sum().values,
        })
        st.dataframe(dtype_df, use_container_width=True)


def log_feedback(query, model_response, score):
    """Feedback hook preserved from the original app (currently a no-op)."""
    logger.info("Feedback received: score=%s", score)
    return


# ----------------------------------------------------------------------------
# Conversation memory: rewrite a follow-up into a standalone query
# ----------------------------------------------------------------------------
def contextualize_query(client: OpenAI, model: str, history: list, new_query: str) -> str:
    """Resolve references ('same but for Finland', 'that country', 'do it again')
    against recent history so the agents receive a self-contained question."""
    prior = [m for m in history if m.get("role") in ("user", "assistant")]
    if not prior:
        return new_query

    lines = []
    for m in prior[-6:]:
        content = m.get("content") or m.get("message") or ""
        content = str(content).strip().replace("\n", " ")
        if len(content) > 500:
            content = content[:500] + " …"
        if content:
            lines.append(f"{m['role'].upper()}: {content}")
    convo = "\n".join(lines)

    system = (
        "You rewrite a user's follow-up into a fully self-contained question about the "
        "OECD STRI (Services Trade Restrictiveness Index). Use the prior conversation to "
        "resolve references such as 'same but for X', 'that country/sector', 'do it again', "
        "pronouns, or omitted countries/sectors/years. Keep the user's intent and any NEW "
        "entities they introduce. If the follow-up is already self-contained, return it "
        "unchanged. Return ONLY the rewritten question, with no preamble or quotes."
    )
    try:
        resp = client.chat.completions.create(
            model=model,
            messages=[
                {"role": "system", "content": system},
                {"role": "user",
                 "content": f"Conversation so far:\n{convo}\n\nFollow-up: {new_query}\n\n"
                            f"Rewritten standalone question:"},
            ],
            max_tokens=200,
            temperature=0,
        )
        rewritten = (resp.choices[0].message.content or "").strip().strip('"')
        return rewritten or new_query
    except Exception as e:
        logger.warning("Contextualization failed, using raw query: %s", e)
        return new_query


# ----------------------------------------------------------------------------
# Input callbacks
# ----------------------------------------------------------------------------
def set_example(text: str):
    st.session_state.query_text = text


def submit_query():
    text = (st.session_state.get("query_text") or "").strip()
    if not text:
        return
    st.session_state.pending_query = text
    st.session_state.query_text = ""


def clear_chat():
    st.session_state.messages = []
    st.session_state.pending_query = None


# ----------------------------------------------------------------------------
# Tab renderers
# ----------------------------------------------------------------------------
def render_overview(df_quant, df_reforms, df_qual):
    st.subheader("What ASTRID can do")
    st.markdown(
        """
        <div class="cap-grid">
            <div class="cap-card"><div class="cap-ico">🔢</div><h4>Scores</h4>
                <p>Exact STRI values for any country, sector and year — no averaging unless you ask.</p></div>
            <div class="cap-card"><div class="cap-ico">⚖️</div><h4>Comparisons</h4>
                <p>Benchmark countries, sectors or years side by side.</p></div>
            <div class="cap-card"><div class="cap-ico">📈</div><h4>Visualisations</h4>
                <p>Rankings and time series generated on the fly from natural language.</p></div>
            <div class="cap-card"><div class="cap-ico">📖</div><h4>Definitions</h4>
                <p>Methodology, indicators and sector definitions from the STRI knowledge base.</p></div>
            <div class="cap-card"><div class="cap-ico">🧭</div><h4>Country summaries</h4>
                <p>Overall score, most/least restrictive sectors and year-on-year change.</p></div>
            <div class="cap-card"><div class="cap-ico">🛠️</div><h4>Reforms</h4>
                <p>Qualitative reforms behind the numbers, drawn from the reforms and regulatory databases.</p></div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.divider()
    st.subheader("Snapshot")

    subset = st.session_state.get("overall_subset")
    if subset is None or subset.empty:
        st.info("Overall country scores could not be computed from the loaded dataset.")
        return

    years = sorted([int(y) for y in subset["year"].dropna().unique()])
    if not years:
        st.info("No yearly overall scores available in the dataset.")
        return

    top_row = st.columns([1, 1, 1, 1, 1.4])
    sel_year = top_row[4].selectbox("Reference year", years, index=len(years) - 1)

    yr = subset[subset["year"] == sel_year].dropna(subset=["score"]).sort_values("score")
    if yr.empty:
        st.info("No overall scores available for the selected year.")
        return

    least = yr.iloc[0]
    most = yr.iloc[-1]
    top_row[0].metric("Least restrictive", str(least["country"]), f"{least['score']:.4f}")
    top_row[1].metric("Most restrictive", str(most["country"]), f"{most['score']:.4f}")
    top_row[2].metric("Sample average", f"{yr['score'].mean():.4f}")
    top_row[3].metric("Countries covered", f"{yr['country'].nunique()}")

    fig = country_bar_fig(subset, sel_year)
    if fig is not None:
        st.pyplot(fig)
        plt.close(fig)
    st.caption("Lower scores indicate fewer trade restrictions (more liberalised); "
               "higher scores indicate greater restrictiveness.")

    st.divider()
    st.markdown(
        f"**Coverage** — {len(df_quant):,} quantitative rows · "
        f"{len(df_reforms):,} reform records · 51 countries · 22 sectors · 2014–2025."
    )


def render_chat(model_version):
    rewrite_client = OpenAI(api_key=api_key)

    # --- Process a pending query first so it appears in the history below ---
    pending = st.session_state.pop("pending_query", None)
    if pending:
        st.session_state.messages.append({"role": "user", "content": pending})
        with st.spinner("🔍 Analyzing…"):
            rewritten = contextualize_query(
                rewrite_client, model_version,
                st.session_state.messages[:-1], pending,
            )
            note = None
            if rewritten.strip().lower() != pending.strip().lower():
                note = f"🧠 Interpreted as: “{rewritten}”"
            try:
                resp = st.session_state.chatbot.invoke(rewritten)
            except Exception as e:
                resp = {"message": f"⚠️ Processing error: {e}"}

        if isinstance(resp, dict):
            asst = {
                "role": "assistant",
                "message": resp.get("message", ""),
                "fig": resp.get("fig"),
                "images": resp.get("images") or [],
                "note": note,
            }
        else:
            asst = {"role": "assistant", "message": str(resp),
                    "fig": None, "images": [], "note": note}
        st.session_state.messages.append(asst)

    # --- History ---
    if not st.session_state.messages:
        st.info("👋 Ask a question below, or tap one of the examples to get started. "
                "ASTRID remembers context — try a question, then a follow-up like "
                "*“same question but for Finland”*.")

    for m in st.session_state.messages:
        with st.chat_message(m["role"]):
            if m["role"] == "user":
                st.markdown(m.get("content", ""))
            else:
                if m.get("note"):
                    st.caption(m["note"])
                if m.get("fig") is not None:
                    st.pyplot(m["fig"])
                if m.get("message"):
                    st.markdown(m["message"])
                for i, img in enumerate(m.get("images") or []):
                    try:
                        st.image(img, width=600, caption=f"Figure {i + 1}")
                    except Exception:
                        pass

    st.divider()

    # --- Example chips ---
    st.markdown("**💡 Try an example** (edit the placeholders, then Send):")
    cols = st.columns(3)
    for i, ex in enumerate(EXAMPLES):
        cols[i % 3].button(ex, key=f"ex_{i}", on_click=set_example,
                           args=(ex,), use_container_width=True)

    # --- Input box (editable, autofilled by examples) ---
    st.text_area(
        "Ask ASTRID",
        key="query_text",
        height=90,
        placeholder="e.g. Give me a summary of France's STRI situation",
        label_visibility="collapsed",
    )
    b1, b2, _ = st.columns([1.1, 1.1, 4])
    b1.button("Send ▶", type="primary", on_click=submit_query, use_container_width=True)
    b2.button("Clear chat", on_click=clear_chat, use_container_width=True)

    # --- Lightweight feedback on the latest answer ---
    if st.session_state.messages and st.session_state.messages[-1]["role"] == "assistant":
        last_q = next((m["content"] for m in reversed(st.session_state.messages)
                       if m["role"] == "user"), "")
        last_a = st.session_state.messages[-1].get("message", "")
        st.markdown("###### Was this helpful?")
        f1, f2, _ = st.columns([1, 1, 6])
        f1.button("👍", key="fb_up",
                  on_click=lambda: log_feedback(last_q, last_a, 5))
        f2.button("👎", key="fb_down",
                  on_click=lambda: log_feedback(last_q, last_a, 1))


def render_datasets(df_quant, df_reforms, df_qual):
    st.subheader("Loaded datasets")
    with st.expander("📊 STRI quantitative dataset", expanded=True):
        show_data_overview(df_quant)
    with st.expander("📘 Reforms qualitative dataset"):
        show_data_overview(df_reforms)
    with st.expander("📝 Qualitative regulatory dataset"):
        show_data_overview(df_qual)


# ----------------------------------------------------------------------------
# Main
# ----------------------------------------------------------------------------
def main():
    inject_css()
    initialize_session()

    if not check_password():
        st.stop()

    # Sidebar configuration
    with st.sidebar:
        st.header("⚙️ Configuration")
        sample_size = st.slider("Data sample size (%)", 1, 100, 100)
        max_tokens = st.slider("Response length", 50, 4096, 4096, step=50)
        model_version = st.selectbox("AI model version", ["gpt-4.1-mini"], index=0)
        st.markdown("---")
        st.markdown(
            """
            **ASTRID** is the STRI team's conversational assistant for exploring the
            Services Trade Restrictiveness Index. Ask questions in natural language —
            compare countries or sectors, clarify definitions, retrieve scores, or
            dig into reforms. It is an internal support tool and does not replace
            expert judgment or create/modify datasets.
            """
        )
        if st.button("🔓 Log out"):
            st.session_state.authenticated = False
            st.rerun()

    # Hero banner
    st.markdown(
        """
        <div class="astrid-hero">
            <h1>🤖 ASTRID</h1>
            <p>Your conversational gateway to the OECD Services Trade Restrictiveness Index.</p>
            <span class="astrid-badge">51 countries</span>
            <span class="astrid-badge">22 sectors</span>
            <span class="astrid-badge">2014 – 2025</span>
            <span class="astrid-badge">🧠 context-aware</span>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # Data loading (cached)
    @st.cache_data(show_spinner="Loading datasets…")
    def cached_load_all(path_quant, path_reforms, path_qual, sample_quant, sample_reforms, qual_sample):
        df_q = load_data(path_quant, sample_quant / 100)
        df_r = load_data(path_reforms, sample_reforms / 100)
        df_qual = load_data(path_qual, qual_sample / 100)
        return df_q, df_r, df_qual

    try:
        df_quant, df_reforms, df_qual = cached_load_all(
            NEW_DATA_PATH, REFORMS_DATA_PATH, QUAL_DATA_PATH, sample_size, sample_size, sample_size
        )
        st.session_state.data_loaded = True
    except Exception as e:
        st.error(f"🚨 Data loading failed: {e}")
        return

    # Precompute overview subset once per dataset
    try:
        st.session_state.overall_subset = build_overall_subset(df_quant)
    except Exception as e:
        logger.warning("Could not build overview subset: %s", e)
        st.session_state.overall_subset = None

    # Initialise / refresh the chatbot when config or data sample changes
    cfg_token = (sample_size, model_version, max_tokens)
    if st.session_state.chatbot is None or st.session_state.cfg_token != cfg_token:
        with st.spinner("🧠 Initializing AI analyst…"):
            try:
                st.session_state.chatbot = MultiDBAgent(
                    df_quant=df_quant,
                    df_reforms=df_reforms,
                    model=model_version,
                    max_tokens=max_tokens,
                    df_qual=df_qual
                )
                st.session_state.cfg_token = cfg_token
            except Exception as e:
                st.error(f"🤖 Chatbot initialization failed: {e}")
                return

    # Tabs
    tab_overview, tab_chat, tab_data = st.tabs(
        ["🏠 Overview", "💬 Chat with ASTRID", "📂 Datasets"]
    )
    with tab_overview:
        render_overview(df_quant, df_reforms, df_qual)
    with tab_chat:
        render_chat(model_version)
    with tab_data:
        render_datasets(df_quant, df_reforms, df_qual)

    st.markdown(
        '<div class="astrid-footer">ASTRID · OECD STRI team · internal analytics assistant</div>',
        unsafe_allow_html=True,
    )


if __name__ == "__main__":
    main()