import streamlit as st
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

st.set_page_config(layout="wide")

data = pd.read_csv("Mine_ERW_Classified.csv")
data["Year"] = pd.to_datetime(data["Incident_D"]).dt.year

search_columns = [
    "Year",
    "Province",
    "District",
    "Commune",
    "Village",
    "Landuse",
    "DEVICES",
    "ERW_TYPE",
    "MINE_TYPE",
    "Setting/Use",
    "Cas. By Num",
    "Max Severity"
]

data["Search_Text"] = data[search_columns].fillna("").astype(str).agg(" ".join, axis=1)
data["Search_Text"] += " " + data["Cas. By Num"] + " casualties"

vectorizer = TfidfVectorizer(
    stop_words="english",
    ngram_range=(1, 2)
)
vectors = vectorizer.fit_transform(data["Search_Text"])

st.title("Mine & ERW Incident Explorer")
st.write("Mine and Explosive Remnants of War, 2005-2013")

query = st.text_input(
    "Search Incidents",
    placeholder="Enter a query..."
)

st.sidebar.header("Filter Incidents")

facets = [
    "Setting/Use",
    "Cas. By Num",
    "Max Severity",
    "Classification Source",
    "Setting Method",
    "Year",
    "Province",
    "Landuse",
    "DEVICES"
]

filtered = data.copy()

for facet in facets:
    selected = st.sidebar.multiselect(
        facet, sorted(data[facet].dropna().unique())
    )

    if selected:
        filtered = filtered[filtered[facet].isin(selected)]

col1, col2, col3, col4 = st.columns(4)

if query.strip():
    query_vector = vectorizer.transform([query])
    scores = cosine_similarity(query_vector, vectors).flatten()

    filtered["Relevance"] = scores[filtered.index]
    filtered = filtered[filtered["Relevance"] > 0]
    filtered = filtered.sort_values("Relevance", ascending=False)

col1.metric("Incidents", len(filtered))
col2.metric("Victims", int(filtered["VICTIM"].sum()))
col3.metric("Injuries", int(filtered["INJURE"].sum()))
col4.metric("Deaths", int(filtered["KILLED"].sum()))

st.subheader("Incident Distributions")

chart1, chart2, chart3 = st.columns(3)

with chart1:
    st.write("Setting/Use")
    st.bar_chart(filtered["Setting/Use"].value_counts())

with chart2:
    st.write("Casualties by Number")
    st.bar_chart(filtered["Cas. By Num"].value_counts().rename_axis("Category"))

with chart3:
    st.write("Maximum Severity")
    st.bar_chart(filtered["Max Severity"].value_counts())

display_columns = [
    "IncidentID",
    "Incident_D",
    "Province",
    "Setting/Use",
    "Cas. By Num",
    "Max Severity",
    "DEVICES",
    "VICTIM",
    "Classification Source"
]

if query.strip():
    display_columns.insert(0, "Relevance")
    filtered["Relevance"] = filtered["Relevance"].round(3)

st.subheader("Matching Incidents")

st.dataframe(
    filtered[display_columns],
    use_container_width=True,
    hide_index=True
)