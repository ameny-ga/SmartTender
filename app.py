"""
app.py — Streamlit UI for SmartTender AI
=========================================
This module is EXCLUSIVELY responsible for the user interface.
All AI logic is delegated to utils.py.
All file-handling logic is delegated to data_loader.py.

Architecture principle: UI layer must contain zero business logic.
Changes to the AI algorithm must NOT require touching this file.

Run command:
    streamlit run app.py
"""

import logging
import os

import pandas as pd
import streamlit as st

from data_loader import (
    load_multiple_uploaded_files,
    load_uploaded_file,
    load_sample_data_directory,
    validate_inputs,
)
from utils import (
    preprocess_text,
    extract_top_keywords,
    compute_match_scores,
    get_score_color,
)

# ---------------------------------------------------------------------------
# Logging configuration — INFO level keeps the console readable during demos
# ---------------------------------------------------------------------------
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Streamlit page configuration — must be the FIRST Streamlit call
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="SmartTender AI — CV Matching Engine",
    page_icon="📋",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---------------------------------------------------------------------------
# Path to the bundled sample data folder (relative to this file)
# ---------------------------------------------------------------------------
SAMPLE_DATA_DIR = os.path.join(os.path.dirname(__file__), "sample_data")

# ---------------------------------------------------------------------------
# Custom CSS — minimal, professional, no framework dependencies
# ---------------------------------------------------------------------------
st.markdown(
    """
    <style>
        /* ------ global typography ------ */
        html, body, [class*="css"] {
            font-family: 'Segoe UI', 'Inter', sans-serif;
        }

        /* ------ header band ------ */
        .hero-banner {
            background: linear-gradient(135deg, #1a1f36 0%, #2d3561 100%);
            border-radius: 10px;
            padding: 2rem 2.5rem;
            margin-bottom: 1.5rem;
            color: white;
        }
        .hero-banner h1 { font-size: 2rem; font-weight: 700; margin-bottom: 0.2rem; }
        .hero-banner p  { font-size: 1rem; opacity: 0.75; margin: 0; }

        /* ------ section titles ------ */
        .section-title {
            font-size: 1.1rem;
            font-weight: 600;
            color: #1a1f36;
            border-left: 4px solid #2d3561;
            padding-left: 0.6rem;
            margin-bottom: 0.8rem;
        }

        /* ------ keyword chip ------ */
        .kw-chip {
            display: inline-block;
            background: #eef0ff;
            color: #2d3561;
            border-radius: 20px;
            padding: 0.25rem 0.75rem;
            margin: 0.2rem;
            font-size: 0.82rem;
            font-weight: 500;
        }

        /* ------ score badge ------ */
        .score-badge {
            display: inline-block;
            border-radius: 6px;
            padding: 0.2rem 0.6rem;
            font-weight: 600;
            font-size: 0.9rem;
            color: white;
        }

        /* ------ info card ------ */
        .info-card {
            background: #f8f9fc;
            border: 1px solid #e0e4f0;
            border-radius: 8px;
            padding: 1rem 1.2rem;
            margin-bottom: 0.8rem;
        }

        /* ------ sidebar tweaks ------ */
        section[data-testid="stSidebar"] { background: #f4f5fb; }

        /* hide Streamlit default burger menu and footer for cleaner demo look */
        #MainMenu { visibility: hidden; }
        footer { visibility: hidden; }
    </style>
    """,
    unsafe_allow_html=True,
)


# ============================================================================
# SECTION 1: HEADER BANNER
# ============================================================================

st.markdown(
    """
    <div class="hero-banner">
        <h1>SmartTender AI</h1>
        <p>Automated CV-to-Tender Matching Engine — Explainable AI | TF-IDF + Cosine Similarity</p>
    </div>
    """,
    unsafe_allow_html=True,
)


# ============================================================================
# SECTION 2: SIDEBAR — Document Upload Panel
# ============================================================================

with st.sidebar:
    st.markdown("## Document Upload")
    st.markdown("---")

    # ---- Tender upload ----
    st.markdown("**Tender Document** (`.txt`)")
    uploaded_tender = st.file_uploader(
        label="Upload tender",
        type=["txt"],
        key="tender_upload",
        label_visibility="collapsed",
    )

    st.markdown("---")

    # ---- CV upload ----
    st.markdown("**Candidate CVs** (`.txt`, multiple allowed)")
    uploaded_cvs = st.file_uploader(
        label="Upload CVs",
        type=["txt"],
        accept_multiple_files=True,
        key="cv_upload",
        label_visibility="collapsed",
    )

    st.markdown("---")

    # ---- Number of keywords to display ----
    top_n_keywords = st.slider(
        label="Keywords to extract",
        min_value=5,
        max_value=30,
        value=15,
        step=1,
        help="Number of top TF-IDF keywords shown from the tender document.",
    )

    st.markdown("---")

    # ---- Demo mode: load bundled sample data ----
    st.markdown("**Demo Mode**")
    use_sample_data = st.checkbox(
        "Use bundled sample data",
        value=False,
        help="Load the pre-built tender + 5 CV profiles from sample_data/",
    )

    st.markdown("---")

    # ---- Run button ----
    run_analysis = st.button(
        "Run Matching Analysis",
        type="primary",
        use_container_width=True,
    )

    # ---- Technology note ----
    st.markdown(
        """
        <div style="margin-top:1.5rem; font-size:0.78rem; color:#888; line-height:1.5;">
        <b>AI Method:</b><br>
        TF-IDF Vectorisation<br>
        Cosine Similarity Scoring<br>
        scikit-learn · Zero external APIs
        </div>
        """,
        unsafe_allow_html=True,
    )


# ============================================================================
# SECTION 3: MAIN CONTENT — Results Dashboard
# ============================================================================

# Guard: only process when the user clicks Run
if not run_analysis:
    # Show a friendly landing prompt
    st.info(
        "Upload a tender document and CV files in the sidebar, then click "
        "**Run Matching Analysis** to generate the ranked candidate report.",
        icon="ℹ️",
    )
    st.stop()


# ---------------------------------------------------------------------------
# 3a. Load documents (sample OR uploaded)
# ---------------------------------------------------------------------------
if use_sample_data:
    logger.info("Demo mode activated — loading sample_data/")
    sample = load_sample_data_directory(SAMPLE_DATA_DIR)
    tender_raw = sample["tender"]
    cv_raw_dict = sample["cvs"]

    if not tender_raw:
        st.error("Sample tender file not found. Ensure sample_data/tender.txt exists.")
        st.stop()
else:
    tender_raw = load_uploaded_file(uploaded_tender)
    cv_raw_dict = load_multiple_uploaded_files(uploaded_cvs) if uploaded_cvs else {}


# ---------------------------------------------------------------------------
# 3b. Validate inputs before processing
# ---------------------------------------------------------------------------
errors = validate_inputs(tender_raw, cv_raw_dict)
if errors:
    for err in errors:
        st.error(err)
    st.stop()


# ---------------------------------------------------------------------------
# 3c. Preprocessing (runs on validated inputs only)
# ---------------------------------------------------------------------------
with st.spinner("Preprocessing documents..."):
    tender_clean = preprocess_text(tender_raw)
    cv_clean_dict = {name: preprocess_text(body) for name, body in cv_raw_dict.items()}


# ============================================================================
# SECTION 4: TENDER OVERVIEW PANEL
# ============================================================================

st.markdown('<div class="section-title">Tender Overview</div>', unsafe_allow_html=True)

col_meta1, col_meta2, col_meta3 = st.columns(3)
col_meta1.metric("Document Length", f"{len(tender_raw):,} chars")
col_meta2.metric("Candidates Loaded", len(cv_raw_dict))
col_meta3.metric("Vocabulary (approx.)", f"{len(set(tender_clean.split())):,} tokens")

with st.expander("View raw tender document", expanded=False):
    st.text_area(
        label="",
        value=tender_raw,
        height=300,
        disabled=True,
        label_visibility="collapsed",
    )


# ============================================================================
# SECTION 5: EXTRACTED KEYWORDS PANEL
# ============================================================================

st.markdown("---")
st.markdown('<div class="section-title">Extracted Tender Skills & Keywords</div>', unsafe_allow_html=True)

with st.spinner("Extracting keywords via TF-IDF..."):
    keywords = extract_top_keywords(tender_clean, top_n=top_n_keywords)

if keywords:
    # Render each keyword as a styled chip
    chips_html = "".join(
        f'<span class="kw-chip">{kw}</span>' for kw in keywords
    )
    st.markdown(chips_html, unsafe_allow_html=True)
else:
    st.warning("No keywords could be extracted from the tender document.")


# ============================================================================
# SECTION 6: MATCHING RESULTS PANEL
# ============================================================================

st.markdown("---")
st.markdown('<div class="section-title">Candidate Matching Results</div>', unsafe_allow_html=True)

with st.spinner("Computing cosine similarity scores..."):
    try:
        results_df = compute_match_scores(tender_clean, cv_clean_dict)
    except ValueError as exc:
        st.error(f"Matching failed: {exc}")
        st.stop()


# ---- 6a. Summary metrics row ----
top_row_cols = st.columns(len(results_df))
for idx, (_, row) in enumerate(results_df.iterrows()):
    score = row["Match Score (%)"]
    color = get_score_color(score)
    top_row_cols[idx].markdown(
        f"""
        <div class="info-card" style="text-align:center;">
            <div style="font-size:0.85rem; color:#555; margin-bottom:0.3rem;">
                #{int(row['Rank'])} {row['Candidate']}
            </div>
            <div class="score-badge" style="background:{color}; font-size:1.2rem;">
                {score}%
            </div>
            <div style="font-size:0.75rem; color:#777; margin-top:0.3rem;">
                {row['Assessment']}
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


# ---- 6b. Full ranked table ----
st.markdown("<br>", unsafe_allow_html=True)

# Colour-map the score column for at-a-glance reading
def _colour_score_row(row):
    """Apply background colour to the Match Score cell based on value."""
    color = get_score_color(row["Match Score (%)"])
    return [
        "",                                          # Rank
        "",                                          # Candidate
        f"background-color:{color}; color:white;",  # Match Score
        "",                                          # Assessment
    ]

styled_df = results_df.style.apply(_colour_score_row, axis=1)

st.dataframe(
    styled_df,
    use_container_width=True,
    hide_index=True,
)


# ---- 6c. Score bar chart ----
st.markdown("---")
st.markdown('<div class="section-title">Score Distribution</div>', unsafe_allow_html=True)

chart_data = results_df.set_index("Candidate")[["Match Score (%)"]].sort_values(
    "Match Score (%)", ascending=True
)
st.bar_chart(chart_data, horizontal=True, color="#2d3561")


# ============================================================================
# SECTION 7: SUCCESS BANNER
# ============================================================================

st.success(
    f"Analysis complete. {len(results_df)} candidate(s) ranked by match score. "
    f"Top match: **{results_df.iloc[0]['Candidate']}** with "
    f"**{results_df.iloc[0]['Match Score (%)']}%** compatibility.",
    icon="✅",
)


# ============================================================================
# SECTION 8: METHODOLOGY FOOTNOTE
# ============================================================================

with st.expander("About the AI methodology", expanded=False):
    st.markdown(
        """
        ### How Matching Works

        **Step 1 — Text Preprocessing**
        All documents are lowercased, stripped of punctuation and stopwords,
        and standalone digit tokens are removed.

        **Step 2 — TF-IDF Vectorisation**
        The tender and all CVs are jointly vectorised using scikit-learn's
        `TfidfVectorizer` with unigrams and bigrams (`ngram_range=(1,2)`).
        Joint fitting ensures IDF weights are consistent across the corpus.

        **Step 3 — Cosine Similarity**
        Each CV vector is compared to the tender vector using cosine similarity.
        The result lies in **[0, 1]** and is converted to a percentage.

        **Why these choices?**
        - TF-IDF is mathematically transparent and requires no training data.
        - Cosine similarity is length-invariant — a short CVs is not penalised
          simply for having fewer words.
        - The full pipeline runs in milliseconds on a standard laptop.

        **Known Limitations**
        - No synonym resolution ("ML" ≠ "machine learning" in this model).
        - No semantic or contextual understanding.
        - Document order is not considered.

        **Roadmap**
        Replace TF-IDF with Sentence-BERT embeddings for semantic similarity;
        add skills ontology to handle synonyms; export ranked reports as PDF.
        """
    )
