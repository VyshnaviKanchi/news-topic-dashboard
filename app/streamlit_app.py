import plotly.express as px
import streamlit as st
from loader import load_all

st.set_page_config(page_title="News Topic Discovery", layout="wide")
info, tot, docs = load_all()
info = info[info["Topic"] != -1].copy()
info["Name"] = info["Name"].str.replace(r"^-?\d+_", "", regex=True)
names = dict(zip(info["Topic"], info["Name"]))

st.title("News Topic Discovery Dashboard📰🗞️")
tab1, tab2, tab3 = st.tabs(["Topics✨", "Trends📊", "Article map📈"])

with tab1:
    q = st.text_input("Search topics by keyword")
    view = info[info["Name"].str.contains(q, case=False, regex=False)] if q else info
    shown = view.sort_values("Topic").copy()
    shown["Topic"] = shown["Topic"] + 1
    #shown = shown.rename(columns={"Topic": "No."})
    st.dataframe(shown, hide_index=True, width="stretch")
    if len(view):
        pick = st.selectbox("Sample headlines for topic", view["Topic"], format_func=lambda t: names[t])
        for h in docs[docs["topic"] == pick]["headline"].head(10):
            st.markdown(f"- {h}")

with tab2:
    chosen = st.multiselect("Compare topics", list(names), default=list(names)[:4],
                            format_func=lambda t: names[t])
    d = tot[tot["Topic"].isin(chosen)].copy()
    d["Topic name"] = d["Topic"].map(names)
    st.plotly_chart(px.line(d, x="Timestamp", y="Frequency", color="Topic name"), width='stretch')

with tab3:
    pts = docs[docs["topic"] != -1]
    s = pts.sample(min(8000, len(pts)), random_state=1).copy()
    s["Topic name"] = s["topic"].map(names)
    fig = px.scatter(s, x="x", y="y", color="Topic name", hover_data=["headline"], opacity=0.6)
    if len(names) > 15:
        fig.update_layout(showlegend=False)
    st.plotly_chart(fig, width="stretch")