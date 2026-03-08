import numpy as np
from sklearn.mixture import GaussianMixture


class FuzzyCluster:

    def __init__(self, n_clusters=15):

        self.model = GaussianMixture(
            n_components=n_clusters,
            random_state=42
        )

    def fit(self, embeddings):

        self.model.fit(embeddings)

    def predict(self, embedding):

        probs = self.model.predict_proba(embedding)

        cluster = int(np.argmax(probs))

        return cluster