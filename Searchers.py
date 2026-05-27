from InvertedIndexes import InvertedIndexTantivy


class BM25_searcher:
    def __init__(self, index_path, doc_to_segment_count, thresh=0.5, macro_B=0.75):
        self.index = InvertedIndexTantivy(index_path)
        self.doc_to_segment_count = doc_to_segment_count

        self.avg_segment_count = sum(self.doc_to_segment_count.values())
        if len(self.doc_to_segment_count) > 0:
            self.avg_segment_count = self.avg_segment_count / len(self.doc_to_segment_count)
        else:
            self.avg_segment_count = 1

        self.B = macro_B
        self.thresh = thresh

    def search(self, query_paragraphs, top_k=5, pool_size_per_query=100):
        """
        Executes a BM25 search for a full case (list of paragraphs).
        Aggregates the segment hits and returns the top-K scored documents.
        """
        aggregated_segment_scores = {}

        # 1. Execute search for every paragraph in the query case
        for para in query_paragraphs:
            # We fetch a larger pool per paragraph to ensure good document-level coverage
            hits = self.index.search(para, pool_size_per_query)

            # 2. Pool the scores at the segment level
            for case_id, para_id, score in hits:
                key = (case_id, para_id)
                # Sum the score if multiple query paragraphs hit this same target paragraph
                aggregated_segment_scores[key] = aggregated_segment_scores.get(key, 0.0) + score

        # Reconstruct the tuple format expected by the roll-up functions
        combined_segment_results = [
            (case_id, para_id, score)
            for (case_id, para_id), score in aggregated_segment_scores.items()
        ]

        # 3. Roll up to the document level using your custom Macro-BM25 formula
        scored_documents = self.doc_to_B25_segment(combined_segment_results)

        # Return only the top_k requested cases
        return scored_documents[:top_k]

    def doc_to_max_segment(self, segment_search_results):
        document_scores = {}

        for case_id, paragraph_id, score in segment_search_results:
            prev_score = document_scores.get(case_id, 0.0)
            document_scores[case_id] = max(score, prev_score)

        retrieved_documents = [(doc_id, score) for doc_id, score in document_scores.items()]
        retrieved_documents = sorted(retrieved_documents, key=lambda x: x[1], reverse=True)

        if not retrieved_documents:
            return []

        thresh_score = self.thresh * retrieved_documents[0][1]

        # Modified to return a list of tuples containing both doc_id and score
        final_results = [(doc_id, score) for doc_id, score in retrieved_documents if score >= thresh_score]
        return final_results

    def doc_to_B25_segment(self, segment_search_results):
        K = 1.2
        B = self.B
        document_scores = {}

        for case_id, paragraph_id, score in segment_search_results:
            prev_score = document_scores.get(case_id, 0.0)
            document_scores[case_id] = prev_score + score

        tmp = {}
        for doc_id, score in document_scores.items():
            seg_count = self.doc_to_segment_count.get(doc_id, 1)

            # Macro BM25 Formula
            res = (score * (K + 1)) / (score + K * (1 - B + B * (seg_count / self.avg_segment_count)))
            tmp[doc_id] = res

        document_scores = tmp

        retrieved_documents = [(doc_id, score) for doc_id, score in document_scores.items()]
        retrieved_documents = sorted(retrieved_documents, key=lambda x: x[1], reverse=True)

        if not retrieved_documents:
            return []

        thresh_score = self.thresh * retrieved_documents[0][1]

        # Modified to return a list of tuples containing both doc_id and score
        final_results = [(doc_id, score) for doc_id, score in retrieved_documents if score >= thresh_score]
        return final_results


