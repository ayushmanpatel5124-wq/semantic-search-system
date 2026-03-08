from sklearn.datasets import fetch_20newsgroups


class DatasetLoader:

    def load_dataset(self):

        dataset = fetch_20newsgroups(
            subset="all",
            remove=("headers", "footers", "quotes")
        )

        return dataset.data