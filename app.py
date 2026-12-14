import streamlit as st
import folium
from streamlit_folium import st_folium

from llm_parser import parse_question
from query_engine import run_query

st.set_page_config(page_title="Natural Language GIS Query", layout="wide")
st.title("Natural Language GIS Query Tool")
st.caption("Bhilai-Durg, OpenStreetMap data. Layers: roads, schools, water, hospitals")

question = st.text_input("Ask a question", "schools within 50 meters of a road")

if st.button("Run") and question.strip():
    with st.spinner("Thinking..."):
        try:
            spec = parse_question(question)
            gdf = run_query(spec)
            st.session_state["result"] = (question, spec, gdf, None)
        except Exception as e:
            st.session_state["result"] = (question, None, None, str(e))

if "result" in st.session_state:
    q, spec, gdf, error = st.session_state["result"]
    if spec is not None:
        with st.expander("What the LLM understood", expanded=True):
            st.json(spec)
    if error:
        st.error(f"Rejected: {error}")
    else:
        st.success(f"{len(gdf)} features found")
        gdf = gdf.head(3000).to_crs(4326).copy()   # cap size, convert for the map
        if "name" not in gdf.columns:
            gdf["name"] = "unnamed"
        gdf["name"] = gdf["name"].fillna("unnamed").astype(str)
        m = folium.Map(location=[21.20, 81.33], zoom_start=12)
        folium.GeoJson(gdf[["name", "geometry"]],
                       tooltip=folium.GeoJsonTooltip(fields=["name"])).add_to(m)
        st_folium(m, width=1000, height=550, returned_objects=[])