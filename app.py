import streamlit as st
import pandas as pd
from datetime import datetime
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# ---------------------------------------------------------
# Page Config
# ---------------------------------------------------------
st.set_page_config(
    page_title="Fintera Co. | Regulatory Reporting RAG Copilot",
    page_icon="📚",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---------------------------------------------------------
# Curated Regulatory Rulebook (Synthetic / Summary Reference)
# ---------------------------------------------------------
def load_default_rulebook() -> pd.DataFrame:
    return pd.DataFrame([
        {
            "Rule ID": "OSFI-LAR-LCR-2026-01",
            "Framework": "Liquidity Risk (LCR)",
            "Jurisdiction": "Canada / OSFI",
            "Effective Date": "2023-04-01",
            "Topic": "HQLA Level 2B Haircut & Cap",
            "Keywords": "hqla level 2b cap haircut lcr 15% 40% equities corporate bonds",
            "Rule Text": (
                "Under OSFI Liquidity Adequacy Requirements (LAR), High-Quality Liquid Assets (HQLA) "
                "Level 2 assets are capped at 40% of total adjusted HQLA, and Level 2B assets (e.g., "
                "eligible corporate debt rated A+ to BBB- and qualifying common equities) are capped "
                "at 15% of total HQLA after applying applicable haircuts (typically 50% for equities)."
            ),
            "Common Exception": "Break occurs when Level 2B pool exceeds 15% after market rally or haircut override is missing.",
        },
        {
            "Rule ID": "OSFI-LAR-NSFR-2026-02",
            "Framework": "Liquidity Risk (NSFR)",
            "Jurisdiction": "Canada / OSFI",
            "Effective Date": "2023-04-01",
            "Topic": "Required Stable Funding (RSF) for Unencumbered Loans",
            "Keywords": "nsfr rsf asf stable funding 1 year maturity retail mortgage",
            "Rule Text": (
                "Net Stable Funding Ratio (NSFR) requires institutions to maintain Available Stable "
                "Funding (ASF) equal to at least 100% of Required Stable Funding (RSF). Unencumbered "
                "performing residential mortgages with residual maturity of one year or more generally "
                "carry a 65% RSF factor if risk-weighted at 35% or less under the Standardized Approach."
            ),
            "Common Exception": "Mismatch between residual maturity buckets (<6m, 6-12m, >=1y) and risk-weight feed triggers RSF drift.",
        },
        {
            "Rule ID": "OSFI-BCAR-2026-03",
            "Framework": "Basel III / BCAR",
            "Jurisdiction": "Canada / OSFI",
            "Effective Date": "2023-02-01",
            "Topic": "Output Floor Transition & Standardized RWA",
            "Keywords": "bcar basel output floor 72.5% irb standardized rwa capital",
            "Rule Text": (
                "OSFI Capital Adequacy Requirements (CAR) phase in an output floor limiting the extent "
                "to which capital requirements calculated using internal ratings-based (IRB) models can "
                "fall below a percentage (phasing up toward 72.5%) of the capital requirement calculated "
                "using the Standardized Approach."
            ),
            "Common Exception": "Parallel run variances arise when collateral haircuts differ between IRB and Standardized feeds.",
        },
        {
            "Rule ID": "OSFI-LE-2026-04",
            "Framework": "Large Exposures / SCCL",
            "Jurisdiction": "Canada / OSFI",
            "Effective Date": "2019-11-01",
            "Topic": "Single Counterparty & Connected Counterparty Aggregation",
            "Keywords": "large exposures sccl connected counterparty 25% tier 1 capital intragroup",
            "Rule Text": (
                "Under OSFI Large Exposures guidelines, the sum of all exposure values of a Domestic "
                "Systemically Important Bank (D-SIB) to a single counterparty or group of connected "
                "counterparties must generally not exceed 25% of eligible Tier 1 capital (15% for "
                "D-SIB-to-D-SIB exposures). Connectedness includes both control and economic interdependence."
            ),
            "Common Exception": "Missing parent-subsidiary hierarchy linkage causes false breaches or under-reported aggregations.",
        },
        {
            "Rule ID": "EMIR-REFIT-2026-05",
            "Framework": "Trade Reporting (EMIR Refit / ISO 20022)",
            "Jurisdiction": "EU / UK",
            "Effective Date": "2024-04-29",
            "Topic": "UPI / UTI Validation & ISO 20022 XML Rejection",
            "Keywords": "emir refit iso 20022 upi uti xml trade repository rejection",
            "Rule Text": (
                "EMIR Refit mandates ISO 20022 XML messaging for derivative trade submissions along "
                "with a standardized Unique Product Identifier (UPI) from ANNA-DSB and a Unique Transaction "
                "Identifier (UTI) shared between counterparties. Action Type 'NEWT' submissions lacking a "
                "valid UPI or carrying malformed LEI/UTI syntax are rejected at the trade repository gateway."
            ),
            "Common Exception": "Gateway rejection ERR-UPI-04 when OTC product attributes do not map to an active ANNA-DSB code.",
        },
        {
            "Rule ID": "BCBS-239-RDARR-2026-06",
            "Framework": "Data Governance (RDARR / BCBS 239)",
            "Jurisdiction": "Global / OSFI",
            "Effective Date": "2016-01-01",
            "Topic": "Data Lineage, Reconciliation & Manual Adjustments",
            "Keywords": "bcbs 239 rdarr lineage reconciliation manual adjustment mca critical data element cde",
            "Rule Text": (
                "Risk Data Aggregation and Risk Reporting (RDARR / BCBS 239) principles expect end-to-end "
                "documented lineage for Critical Data Elements (CDEs), automated reconciliation to finance "
                "general ledgers, and strict logging, approval, and root-cause tracking of all manual "
                "adjustments (overlays) applied prior to regulatory submission."
            ),
            "Common Exception": "Unapproved spreadsheet overlays or missing source-to-target lineage flags fail MCA/audit reviews.",
        },
    ])

# ---------------------------------------------------------
# Retrieval Engine (Local Hybrid TF-IDF + Keyword Boost)
# ---------------------------------------------------------
def retrieve_rules(query: str, rulebook: pd.DataFrame, top_k: int = 3) -> pd.DataFrame:
    corpus = (
        rulebook["Topic"].fillna("")
        + " "
        + rulebook["Framework"].fillna("")
        + " "
        + rulebook["Keywords"].fillna("")
        + " "
        + rulebook["Rule Text"].fillna("")
        + " "
        + rulebook["Common Exception"].fillna("")
    ).tolist()

    vectorizer = TfidfVectorizer(stop_words="english", ngram_range=(1, 2))
    matrix = vectorizer.fit_transform(corpus + [query])
    scores = cosine_similarity(matrix[-1], matrix[:-1]).flatten()

    # Light keyword boost for exact acronyms/terms
    q_tokens = set(query.lower().split())
    boosted_scores = []
    for idx, base_score in enumerate(scores):
        kw_tokens = set(str(rulebook.iloc[idx]["Keywords"]).lower().split())
        overlap = len(q_tokens.intersection(kw_tokens))
        boosted_scores.append(min(1.0, float(base_score) + (overlap * 0.08)))

    result = rulebook.copy()
    result["Relevance Score"] = boosted_scores
    result = result.sort_values("Relevance Score", ascending=False).head(top_k)
    return result

# ---------------------------------------------------------
# Session State
# ---------------------------------------------------------
if "rulebook" not in st.session_state:
    st.session_state.rulebook = load_default_rulebook()
if "audit_log" not in st.session_state:
    st.session_state.audit_log = []

# ---------------------------------------------------------
# Sidebar Controls
# ---------------------------------------------------------
with st.sidebar:
    st.title("📚 Fintera Co.")
    st.caption("Regulatory Reporting RAG Copilot • Synthetic Demo")
    st.divider()

    top_k = st.slider("Max Rule Citations Returned", min_value=1, max_value=5, value=3)
    framework_filter = st.multiselect(
        "Filter Rulebook by Framework",
        options=sorted(st.session_state.rulebook["Framework"].unique()),
        default=sorted(st.session_state.rulebook["Framework"].unique()),
    )

    st.divider()
    st.subheader("Upload Custom Rulebook (Optional)")
    uploaded_file = st.file_uploader(
        "Upload CSV with columns: Rule ID, Framework, Topic, Rule Text",
        type=["csv"],
    )
    if uploaded_file is not None:
        try:
            custom_df = pd.read_csv(uploaded_file)
            required_cols = {"Rule ID", "Framework", "Topic", "Rule Text"}
            if required_cols.issubset(custom_df.columns):
                for col in ["Jurisdiction", "Effective Date", "Keywords", "Common Exception"]:
                    if col not in custom_df.columns:
                        custom_df[col] = ""
                st.session_state.rulebook = custom_df
                st.success(f"Loaded {len(custom_df)} custom rules.")
            else:
                st.error(f"CSV must include: {', '.join(sorted(required_cols))}")
        except Exception as e:
            st.error(f"Could not read CSV: {e}")

    st.divider()
    st.info(
        "**Zero-API Local RAG:**\n\n"
        "Uses deterministic TF-IDF + keyword hybrid retrieval so every answer traces directly "
        "back to a cited Rule ID with no external LLM hallucinations."
    )

active_df = st.session_state.rulebook[
    st.session_state.rulebook["Framework"].isin(framework_filter)
].reset_index(drop=True)

# ---------------------------------------------------------
# Main Header & Tabs
# ---------------------------------------------------------
st.title("Regulatory Reporting RAG Copilot")
st.markdown(
    "Trace plain-English regulatory questions and reporting exceptions directly back to "
    "**OSFI BCAR, LCR/NSFR, Large Exposures, EMIR Refit (ISO 20022), and RDARR** rules."
)

tab_ask, tab_rules, tab_log = st.tabs([
    "🔎 Ask & Trace Rules",
    "📖 Rulebook Explorer",
    "🧾 Citation Audit Log",
])

with tab_ask:
    st.markdown("**Try a quick scenario:**")
    c1, c2, c3 = st.columns(3)
    preset_query = ""
    with c1:
        if st.button("HQLA Level 2B cap breach (LCR)"):
            preset_query = "Why is HQLA Level 2B capped at 15% under LCR?"
    with c2:
        if st.button("EMIR Refit UPI XML rejection"):
            preset_query = "What causes an ISO 20022 UPI rejection under EMIR Refit?"
    with c3:
        if st.button("Large Exposures 25% aggregation"):
            preset_query = "How are connected counterparties aggregated under Large Exposures 25% limit?"

    user_query = st.text_input(
        "Enter your regulatory question or exception code:",
        value=preset_query,
        placeholder="e.g., How should manual adjustments be documented under BCBS 239 RDARR?",
    )

    if user_query and len(active_df) > 0:
        matches = retrieve_rules(user_query, active_df, top_k=top_k)
        top_match = matches.iloc[0]

        st.subheader("Synthesized Guidance")
        st.success(
            f"**Primary Citation:** `{top_match['Rule ID']}` — **{top_match['Topic']}** "
            f"*(Confidence: {top_match['Relevance Score']*100:.1f}%)*\n\n"
            f"{top_match['Rule Text']}"
        )
        if str(top_match["Common Exception"]).strip():
            st.warning(f"**Likely Exception Root Cause:** {top_match['Common Exception']}")

        st.subheader("Cited Source Trail")
        for _, row in matches.iterrows():
            with st.expander(
                f"[{row['Rule ID']}] {row['Topic']}  |  {row['Framework']}  "
                f"(Match: {row['Relevance Score']*100:.1f}%)",
                expanded=(row["Rule ID"] == top_match["Rule ID"]),
            ):
                st.write(f"**Jurisdiction:** {row['Jurisdiction']}  •  **Effective Date:** {row['Effective Date']}")
                st.write(f"**Rule Text:** {row['Rule Text']}")
                if str(row["Common Exception"]).strip():
                    st.write(f"**Exception Note:** {row['Common Exception']}")

        # Log query for audit trail
        st.session_state.audit_log.append({
            "Timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "Query": user_query,
            "Primary Rule ID": top_match["Rule ID"],
            "Framework": top_match["Framework"],
            "Confidence %": round(top_match["Relevance Score"] * 100, 1),
        })

with tab_rules:
    st.subheader(f"Active Rulebook ({len(active_df)} rules)")
    st.dataframe(active_df, use_container_width=True, hide_index=True)

with tab_log:
    st.subheader("Session Citation Audit Log")
    if st.session_state.audit_log:
        log_df = pd.DataFrame(st.session_state.audit_log)
        st.dataframe(log_df, use_container_width=True, hide_index=True)
        csv_bytes = log_df.to_csv(index=False).encode("utf-8")
        st.download_button(
            label="⬇️ Export Audit Trail (CSV)",
            data=csv_bytes,
            file_name="fintera_regulatory_rag_audit_log.csv",
            mime="text/csv",
        )
    else:
        st.info("Run a query in the **Ask & Trace Rules** tab to populate the audit trail.")