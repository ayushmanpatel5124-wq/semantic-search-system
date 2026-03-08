import numpy as np
import faiss

from sentence_transformers import SentenceTransformer
from sklearn.datasets import fetch_20newsgroups

from app.clustering import FuzzyCluster
from app.cache import SemanticCache


class SemanticSearchEngine:

    def __init__(self):

        print("Loading dataset...")

        dataset = fetch_20newsgroups(
            subset="all",
            remove=("headers", "footers", "quotes")
        )

        documents = dataset.data

        print("Loading embedding model...")

        self.model = SentenceTransformer("all-MiniLM-L6-v2")

        print("Generating embeddings...")

        embeddings = self.model.encode(documents, show_progress_bar=True)

        embeddings = np.array(embeddings).astype("float32")

        faiss.normalize_L2(embeddings)

        self.embeddings = embeddings

        dim = embeddings.shape[1]

        print("Building FAISS index...")

        self.index = faiss.IndexFlatIP(dim)

        self.index.add(embeddings)

        print("Training fuzzy clustering...")

        self.cluster_model = FuzzyCluster()

        self.cluster_model.fit(embeddings)

        print("Initializing semantic cache...")

        self.cache = SemanticCache(dim)

        print("System ready!")

    def embed_query(self, query):

        emb = self.model.encode([query])

        emb = np.array(emb).astype("float32")

        faiss.normalize_L2(emb)

        return emb
    
    def search(self, query):

     query_embedding = self.embed_query(query)

     cluster = self.cluster_model.predict(query_embedding)

     cached = self.cache.lookup(query_embedding, cluster)

    # CACHE HIT
     if cached:
        return {
            "query": query,
            "cache_hit": True,
            "cluster": cluster,
            "results": cached
        }

     scores, ids = self.index.search(query_embedding, 5)

     results = []

     for score, idx in zip(scores[0], ids[0]):
        results.append({
            "doc_id": int(idx),
            "similarity_score": float(score)
        })

     self.cache.insert(query_embedding, results, cluster)

     return {
        "query": query,
        "cache_hit": False,
        "cluster": cluster,
        "results": results
    }