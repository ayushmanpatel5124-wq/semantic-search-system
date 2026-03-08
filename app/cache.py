import faiss


class SemanticCache:

    def __init__(self, dimension, clusters=15):

        self.cache_vectors = {}
        self.cache_results = {}

        self.hits = 0
        self.misses = 0

        for i in range(clusters):

            self.cache_vectors[i] = faiss.IndexFlatIP(dimension)

            self.cache_results[i] = []

    def lookup(self, embedding, cluster):

        index = self.cache_vectors[cluster]

        if index.ntotal == 0:
            self.misses += 1
            return None

        scores, ids = index.search(embedding, 1)

        if scores[0][0] > 0.85:

            self.hits += 1

            return self.cache_results[cluster][ids[0][0]]

        self.misses += 1

        return None

    def insert(self, embedding, results, cluster):

        self.cache_vectors[cluster].add(embedding)

        self.cache_results[cluster].append(results)

    def stats(self):

        entries = sum(len(v) for v in self.cache_results.values())

        return {
            "entries": entries,
            "hits": self.hits,
            "misses": self.misses
        }

    def clear(self):

        for k in self.cache_vectors:

            self.cache_vectors[k].reset()

            self.cache_results[k] = []