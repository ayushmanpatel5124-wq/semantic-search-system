import streamlit as st
import requests
import time

API_URL = "http://127.0.0.1:8000/query"
STATS_URL = "http://127.0.0.1:8000/cache/stats"

st.set_page_config(
    page_title="Semantic Search",
    page_icon="🔎",
    layout="wide"
)

# ---------- Custom Styling ----------
st.markdown("""
<style>
.main-title {
    font-size:40px;
    font-weight:700;
}

.result-card {
    background-color:#f5f5f5;
    padding:15px;
    border-radius:10px;
    margin-bottom:10px;
}

.badge {
    padding:4px 10px;
    border-radius:6px;
    font-size:12px;
    color:white;
}

.cache-hit { background-color:#2ecc71; }
.cache-miss { background-color:#e74c3c; }
.cluster { background-color:#3498db; }

</style>
""", unsafe_allow_html=True)

# ---------- Header ----------
st.markdown('<div class="main-title">🔎 Semantic Search System</div>', unsafe_allow_html=True)
st.write("Fast semantic document retrieval using embeddings, FAISS, fuzzy clustering and semantic cache.")
st.write("Developed by **Ayushman Patel**")

st.divider()

# ---------- Search Input ----------
query = st.text_input("Enter search query", placeholder="Example: space shuttle launch")

col1, col2 = st.columns([1,1])

with col1:
    search_btn = st.button("Search")

with col2:
    stats_btn = st.button("Show Cache Stats")

# ---------- Search Logic ----------
if search_btn and query:

    start = time.time()

    response = requests.post(API_URL, json={"query": query})
    data = response.json()

    end = time.time()

    st.subheader("Search Results")

    cache_class = "cache-hit" if data["cache_hit"] else "cache-miss"
    cache_label = "CACHE HIT" if data["cache_hit"] else "CACHE MISS"

    st.markdown(
        f'<span class="badge {cache_class}">{cache_label}</span>'
        f' <span class="badge cluster">Cluster {data["cluster"]}</span>'
        f' ⏱ {round(end-start,3)} sec',
        unsafe_allow_html=True
    )

    st.write("")

    for r in data["results"]:

        score = r["similarity_score"]

        st.markdown('<div class="result-card">', unsafe_allow_html=True)

        st.write(f"**Document ID:** {r['doc_id']}")

        st.progress(score)

        st.write(f"Similarity Score: **{score:.4f}**")

        st.markdown("</div>", unsafe_allow_html=True)

# ---------- Cache Stats ----------
if stats_btn:

    stats = requests.get(STATS_URL).json()

    st.subheader("Cache Statistics")

    col1, col2, col3 = st.columns(3)

    col1.metric("Entries", stats["entries"])
    col2.metric("Cache Hits", stats["hits"])
    col3.metric("Cache Misses", stats["misses"])