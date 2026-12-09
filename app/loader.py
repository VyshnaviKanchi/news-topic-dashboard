import pandas as pd
import streamlit as st

SCHEMA = {
    "topic_info.parquet": {"Topic", "Count", "Name"},
    "topics_over_time.parquet": {"Topic", "Frequency", "Timestamp"},
    "docs_topics.parquet": {"date", "headline", "topic", "x", "y"},
}

def _read(name, base="artifacts/"):
    df = pd.read_parquet(base + name)
    missing = SCHEMA[name] - set(df.columns)
    if missing:
        st.error(f"{name} is missing columns: {sorted(missing)}. Ask the teammate who produced it.")
        st.stop()
    return df

@st.cache_data
def load_all():
    info = _read("topic_info.parquet")
    tot = _read("topics_over_time.parquet")
    docs = _read("docs_topics.parquet")
    tot["Timestamp"] = pd.to_datetime(tot["Timestamp"])
    docs["date"] = pd.to_datetime(docs["date"])
    return info, tot, docs
