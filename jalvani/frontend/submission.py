import csv
import re
from collections import Counter

import streamlit as st

from backend.submission import LABEL_FORMATS, export, input_rows, predictor


def render(records, best):
    if not best:
        st.warning("No validated model available.")
        return
    choices = {r["id"]: r["model"] for r in records}
    uid = st.selectbox("Evaluation model", list(choices), index=list(choices).index(best["id"]),
                       format_func=choices.get)
    group = st.session_state.get("submission_group", "")
    if not re.fullmatch(r"[A-Za-z0-9_-]{1,64}", group):
        st.info("Enter your group ID on the Settings page.")
        return
    style = st.selectbox("Output label format", list(LABEL_FORMATS))
    file = st.file_uploader("Evaluation CSV (Id,text)", type="csv")
    if file:
        payload = file.getvalue()
        try:
            rows = input_rows(payload)
            languages = Counter("Bengali" if any("\u0980" <= c <= "\u09ff" for c in t) else
                                "Hindi" if any("\u0900" <= c <= "\u097f" for c in t) else "English" for _, t in rows)
            st.write({"Rows": len(rows), "Missing text": 0, **languages})
            if st.button("Generate predictions"):
                bar = st.progress(0.0)
                output = export(payload, predictor(uid), style, bar.progress)
                st.success(f"Validated all {len(rows)} predictions and IDs.")
                st.download_button("Download predictions", output, f"output_{group}.csv", "text/csv")
        except (UnicodeError, ValueError, csv.Error) as exc:
            st.error(str(exc))
