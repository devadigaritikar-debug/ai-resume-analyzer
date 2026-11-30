import json
import pandas as pd
import streamlit as st
from analyzer import analyze_multiple_resumes
from sample_data import SYNTHETIC_RESUMES, SYNTHETIC_JDS

st.set_page_config(page_title="AI Multi-Resume Analyzer", layout="wide")
st.title("AI-Powered Multi-Resume Analyzer")
st.write("Analyze and rank multiple resumes against a job description using TF-IDF vectors and Cosine Similarity.")

# --- 1. Job Description Input ---
st.subheader("1. Job Description")
jd_choice = st.selectbox("Choose a synthetic Job Description (or edit below):", list(SYNTHETIC_JDS.keys()))
jd_input = st.text_area("Job Description Text", value=SYNTHETIC_JDS[jd_choice], height=180)

# --- 2. Multiple Resumes Input ---
st.subheader("2. Resumes to Analyze")
input_mode = st.radio(
    "Select Resume Source:",
    ["Use Synthetic Resumes", "Upload Multiple .txt Resumes"],
    horizontal=True,
)

resumes_to_analyze = {}

if input_mode == "Use Synthetic Resumes":
    selected_names = st.multiselect(
        "Select synthetic resumes to compare:",
        options=list(SYNTHETIC_RESUMES.keys()),
        default=list(SYNTHETIC_RESUMES.keys()),
    )
    for name in selected_names:
        with st.expander(f"Edit Resume: {name}"):
            resumes_to_analyze[name] = st.text_area(
                f"Text for {name}", value=SYNTHETIC_RESUMES[name], height=160, key=name
            )
else:
    uploaded_files = st.file_uploader(
        "Upload one or more .txt resume files", type=["txt"], accept_multiple_files=True
    )
    for file in uploaded_files:
        resumes_to_analyze[file.name] = file.read().decode("utf-8", errors="ignore")

# --- 3. Run Analysis ---
if st.button("Analyze All Resumes", type="primary"):
    if not jd_input.strip():
        st.warning("Please enter a Job Description.")
    elif not resumes_to_analyze:
        st.warning("Please select or upload at least one resume.")
    else:
        results = analyze_multiple_resumes(resumes_to_analyze, jd_input)

        # Ranking Summary Table
        st.subheader("Candidate Ranking Leaderboard")
        table_data = [
            {
                "Rank": idx + 1,
                "Candidate": r["candidate"],
                "Match Score (%)": r["match_score_percent"],
                "Matched Skills": len(r["extracted_skills"]["matched_skills"]),
                "Missing Skills (Gaps)": len(r["extracted_skills"]["missing_skills"]),
            }
            for idx, r in enumerate(results)
        ]
        st.dataframe(pd.DataFrame(table_data), use_container_width=True, hide_index=True)

        # Download Full JSON Output
        st.download_button(
            label="Download All Results (JSON)",
            data=json.dumps(results, indent=2),
            file_name="resume_analysis_results.json",
            mime="application/json",
        )

        # Detailed Breakdown per Candidate
        st.subheader("Detailed Analysis per Resume")
        for idx, r in enumerate(results):
            with st.expander(f"#{idx + 1} — {r['candidate']} ({r['match_score_percent']}% Match)", expanded=(idx == 0)):
                st.progress(min(int(r["match_score_percent"]), 100))

                st.markdown("**Resume Summary**")
                st.info(r["resume_summary"])

                c1, c2 = st.columns(2)
                with c1:
                    st.success(f"**Matched Skills:** {', '.join(r['extracted_skills']['matched_skills']) or 'None'}")
                with c2:
                    st.error(f"**Missing Skills (Gaps):** {', '.join(r['extracted_skills']['missing_skills']) or 'None'}")

                st.markdown("**Improvement Suggestions**")
                for tip in r["improvement_suggestions"]:
                    st.write(f"- {tip}")

                st.markdown("**Extracted Skills (JSON)**")
                st.json(r["extracted_skills"])
                