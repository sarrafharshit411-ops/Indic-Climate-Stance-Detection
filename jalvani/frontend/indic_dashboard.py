from collections import Counter
import csv
import hashlib
import json
import re

import pandas as pd
import streamlit as st

from backend.indic import ARCHIVE, MODEL, REPORT, LABELS, predict_batch, read_split
from backend.stance_adjustment import language_of
from backend.submission import LABEL_FORMATS, export, input_rows

CLAIM = "Climate change and global warming is a serious concern."
STYLE = """
<style>
[data-testid="stAppViewContainer"] {background:#0d171e;color:#edf5f2}
[data-testid="stSidebar"] {background:#14242a;border-right:1px solid #284047}
[data-testid="stHeader"] {background:#0d171e}
[data-testid="stMetric"] {background:#172830;border:1px solid #29434b;border-radius:14px;padding:1rem}
.gwsd-hero {background:#152c31;border:1px solid #2d5255;border-left:5px solid #63dbab;
border-radius:16px;padding:clamp(1.1rem,4vw,2.5rem);margin-bottom:1.4rem}
.gwsd-hero h1 {font-weight:300;font-size:clamp(1.9rem,5vw,3.65rem);line-height:1.08;letter-spacing:-.045em;padding:.35rem 0 .8rem}
.gwsd-hero p {color:#bfdbd2;margin:0;font-size:1rem}
.gwsd-brand {font-size:.78rem;letter-spacing:.11em;text-transform:uppercase;color:#91e8c2;font-weight:700}
</style>
"""

@st.cache_data(show_spinner=False)
def split_data(name, modified):
    return read_split(name)

def dataset_panel(report):
    st.subheader("Dataset explorer")
    split = st.radio("Split", list(report["splits"]), horizontal=True)
    rows = split_data(split, ARCHIVE.stat().st_mtime_ns)
    left, right = st.columns(2)
    language = left.selectbox("Language", ["All", *sorted(rows.language.unique())])
    label = right.selectbox("Stance", ["All", *LABELS])
    if language != "All":
        rows = rows[rows.language == language]
    if label != "All":
        rows = rows[rows.label == label]
    stats = rows.groupby(["label", "language"]).size().rename("Rows").reset_index()
    st.bar_chart(stats, x="label", y="Rows", color="language", stack=False)
    st.caption(f"{len(rows):,} matching rows. The first 100 are shown below.")
    st.dataframe(rows[["text", "language", "label", "source"]].head(100), hide_index=True)
    with st.expander("Split integrity checks"):
        st.dataframe(pd.DataFrame.from_dict(report["overlaps"], orient="index"))
        st.caption("Overlap counts use source IDs, semantic group IDs and normalized exact text.")

def results_panel(report):
    chosen = report["selected"]
    st.subheader("Model results")
    st.write(f'{chosen["model"]} · {chosen["rows"]:,} training rows')
    scope = st.radio("Score on", ["Validation", "Internal test"], horizontal=True)
    scores = chosen["validation"] if scope == "Validation" else report["internal_test"]
    columns = st.columns(3)
    for column, group in zip(columns, ["Overall", "Hindi", "Bengali"]):
        column.metric(f"{group} macro-F1", f'{scores[group]["macro_f1"]:.1%}')
    st.dataframe([{"Language": lang, "Macro-F1": f'{s["macro_f1"]:.2%}', "Micro-F1 / Accuracy": f'{s["accuracy"]:.2%}',
                   "Weighted-F1": f'{s["weighted_f1"]:.2%}'} for lang,s in scores.items()], hide_index=True)
    language = st.selectbox("Confusion matrix", list(scores))
    st.dataframe(pd.DataFrame(scores[language]["confusion"], index=LABELS, columns=LABELS))
    st.caption("Rows are actual labels. Columns are predictions. Internal scores use the archive’s labeled holdout.")
    with st.expander("Validation comparison"):
        st.dataframe(sorted([{"Model": c["model"], "Training data": c["training_set"], "Rows": c["rows"],
                              "Macro-F1": round(c["validation"]["Overall"]["macro_f1"],4)}
                             for c in report["candidates"]], key=lambda row: row["Macro-F1"], reverse=True), hide_index=True)

def prediction_panel():
    st.subheader("Predict stance")
    with st.form("stance_prediction"):
        sentence = st.text_area("Hindi or Bengali text", height=145, max_chars=50000)
        submitted = st.form_submit_button("Classify stance", type="primary")
    if submitted:
        if not sentence.strip():
            st.error("Enter a comment.")
        else:
            label = LABEL_FORMATS["Indic archive"][predict_batch([sentence])[0]]
            st.success(label)
            lang = language_of(sentence)
            if lang == "English":
                st.caption("No Hindi or Bengali script was detected. The model was evaluated only on Hindi and Bengali.")
            else:
                st.caption(f"Detected script · {lang}")

def submission_panel():
    st.subheader("Evaluation submission")
    st.write("Upload the professor’s UTF-8 input.csv with the exact columns Id and text.")
    left, right = st.columns(2)
    group = left.text_input("Group ID", placeholder="Enter your assigned group ID")
    style = right.selectbox("Output labels", ["Submission", "Indic archive"], format_func={
        "Submission": "AGREES / DISAGREES / NEUTRAL", "Indic archive": "Favour / Against / None"
    }.get)
    st.caption("Use the spelling in the professor’s instructions. The first option follows the supplied example.")
    upload = st.file_uploader("Evaluation CSV", type=["csv"])
    if upload is None:
        return
    payload = upload.getvalue()
    try:
        rows = input_rows(payload)
    except (ValueError, csv.Error) as exc:
        st.error(str(exc))
        return
    st.success(f"{len(rows):,} input rows validated. IDs are unique and every row has text.")
    scripts = Counter(language_of(sentence) for _, sentence in rows)
    st.caption(f"Detected scripts · Hindi {scripts['Hindi']:,} · Bengali {scripts['Bengali']:,} · Other or romanized {scripts['English']:,}")
    st.dataframe(pd.DataFrame(rows[:8], columns=["Id", "text"]), hide_index=True)
    if not re.fullmatch(r"[A-Za-z0-9_-]{1,64}", group):
        st.info("Enter a group ID using letters, digits, underscores or hyphens.")
        return
    key = (hashlib.sha256(payload).hexdigest(), group, style, MODEL.stat().st_mtime_ns)
    if st.button("Generate validated output", type="primary"):
        with st.spinner("Classifying comments and checking output…"):
            try:
                output = export(payload, predict_batch, style)
                st.session_state["indic_csv"] = (key, output)
            except (ValueError, csv.Error) as exc:
                st.error(str(exc))
    cached = st.session_state.get("indic_csv")
    if cached is not None and cached[0] == key:
        name = f"output_{group}.csv"
        st.success(f"{len(rows):,} predictions verified with original ID order and valid labels.")
        st.download_button(f"Download {name}", cached[1], name, "text/csv", on_click="ignore")

def main():
    st.set_page_config(page_title="JALVANI AI · जलवाणी", page_icon="🌿", layout="wide")
    st.markdown(STYLE, unsafe_allow_html=True)
    st.sidebar.title("JALVANI AI")
    st.sidebar.caption("Hindi and Bengali")
    page = st.sidebar.radio("Workspace", ["Dataset", "Model results", "Live prediction", "Evaluation CSV"])
    st.markdown(f'<div class="gwsd-hero"><h1 lang="hi">जलवाणी</h1><div class="gwsd-brand">JALVANI AI</div><p><em>Understanding voices. Decoding climate perspectives.</em></p><p>Multilingual AI for Climate Stance Detection</p></div>', unsafe_allow_html=True)
    if not (ARCHIVE.is_file() and MODEL.is_file() and REPORT.is_file()):
        st.error("The Indic archive or trained model is missing from the project.")
        return
    report = json.loads(REPORT.read_text(encoding="utf-8"))
    if page == "Dataset":
        cols = st.columns(3)
        for col,(name, info) in zip(cols,report["splits"].items()):
            col.metric(name, f'{info["rows"]:,} rows')
        st.caption("Training includes 2,000 synthetic rows. The supplied validation and internal test contain human-labeled rows.")
        dataset_panel(report)
    elif page == "Model results":
        results_panel(report)
    elif page == "Live prediction":
        prediction_panel()
    else:
        submission_panel()
