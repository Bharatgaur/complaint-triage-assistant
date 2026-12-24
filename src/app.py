import pandas as pd
import streamlit as st

from triage import Triage

AUTO_ROUTE = 0.8


@st.cache_resource
def load_model():
    df = pd.read_parquet("data/processed/complaints.parquet")
    df = df[df["month"].isin(["2026-03", "2026-04", "2026-05", "2026-06"])]
    return Triage(df)


st.title("Complaint Triage Assistant")
st.caption(
    "Demo on public CFPB complaint narratives (March to June 2026). "
    "Every line of the card comes from a real past complaint. No generated text."
)

text = st.text_area("Paste a consumer complaint", height=200)

if st.button("Triage") and text.strip():
    out = load_model().run(text)

    col1, col2 = st.columns(2)
    col1.metric("Predicted category", out["product"])
    col2.metric("Confidence", f"{out['confidence']:.0%}")

    if out["confidence"] >= AUTO_ROUTE :
        st.success("Route automatically to the " + out["product"] + " team.")
    else:
        st.warning("Low confidence: send to a human for review.")

    st.write("Suggested issue (a suggestion only, about 4 in 10 are exact):", out["issue"])

    st.subheader("Most similar past complaints in this category")
    for s in out["similar"]:
        with st.expander(f"ID {s['id']} | similarity {s['similarity']} | {s['issue']}"):
            st.write(s["snippet"])