from rank_bm25 import BM25Okapi


class BM25Retriever:

    def __init__(self, docs):

        self.docs = docs

        self.tokenized_docs = [
            doc.page_content.split()
            for doc in docs
        ]

        self.bm25 = BM25Okapi(
            self.tokenized_docs
        )

    def retrieve(
        self,
        query,
        k=5
    ):

        tokenized_query = query.split()

        scores = self.bm25.get_scores(
            tokenized_query
        )

        ranked = sorted(
            zip(scores, self.docs),
            reverse=True,
            key=lambda x: x[0]
        )

        return [
            doc
            for _, doc in ranked[:k]
        ]