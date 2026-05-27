import os
import re
import shutil
from pathlib import Path

import tantivy
from nltk.corpus import stopwords
from tantivy import SchemaBuilder, TextAnalyzerBuilder, Tokenizer, Filter


# TODO : adjust implementation so it can create the index without the need to use the full documents_dict
class InvertedIndexTantivy:
    def __init__(self, index_path):
        schema = InvertedIndexTantivy.get_schema()
        tokenizer = InvertedIndexTantivy.get_tokenizer()
        Path(index_path).mkdir(parents=True, exist_ok=True)
        self.index = tantivy.Index(schema, path=index_path)
        self.index.register_tokenizer("legal_tokenizer", tokenizer)

    @staticmethod
    def generate_index(all_cases, index_path):
        shutil.rmtree(index_path)
        os.makedirs(index_path, exist_ok=True)
        schema = InvertedIndexTantivy.get_schema()
        tokenizer = InvertedIndexTantivy.get_tokenizer()

        index = tantivy.Index(schema, path=index_path)
        index.register_tokenizer("legal_tokenizer", tokenizer)


        # 5. SETUP WRITER AND LOOP
        # 2GB RAM budget (Ample space for 46k documents)
        writer = index.writer(heap_size=2 * 1024 * 1024 * 1024)
        print(f"Starting Indexing for {len(all_cases)} documents...")
        for case_id, paragraph_id, text in all_cases:
        # Pass kwargs directly to tantivy.Document as you successfully did before
            writer.add_document(tantivy.Document(
                case_id=str(case_id),
                paragraph_id=str(paragraph_id),
                text=str(text)
            ))

        # 6. FINALIZE
        print("Flushing index to disk and merging segments...")
        writer.commit()
        writer.wait_merging_threads()
        print("Lexical Indexing complete!")

    def query_parser(self,query):
        safe_query_string = InvertedIndexTantivy.sanitize_query(query)
        if not safe_query_string.strip():
            return None
        try:
            return self.index.parse_query(safe_query_string, ["text"])
        except ValueError:
            return None
    @staticmethod
    def get_schema():
        schema_builder = SchemaBuilder()
        schema_builder.add_text_field("case_id", stored=True)
        schema_builder.add_text_field("paragraph_id", stored=True)
        schema_builder.add_text_field("text", stored=True, tokenizer_name="legal_tokenizer")
        schema = schema_builder.build()

        return schema

    @staticmethod
    def get_tokenizer():
        LEGAL_STOPWORDS = [
            "court", "plaintiff", "defendant", "appellant", "appellee", "judgment",
            "ruling", "order", "affirmed", "reversed", "remanded", "petition",
            "motion", "counsel", "testimony", "evidence", "proceedings", "district",
            "circuit", "supreme", "pursuant", "herein", "thereto", "foregoing"
        ]
        STANDARD_ENGLISH = stopwords.words('english')
        COMBINED_STOPWORDS = LEGAL_STOPWORDS + STANDARD_ENGLISH

        tokenizer = (
            tantivy.TextAnalyzerBuilder(tantivy.Tokenizer.regex(r"(?i)([a-z0-9]+)"))
            .filter(Filter.lowercase())
            .filter(Filter.custom_stopword(COMBINED_STOPWORDS))
            .filter(Filter.stemmer("english"))
            .build()
        )

        return tokenizer

    @staticmethod
    def sanitize_query(raw_query):
        """
        Strips out all punctuation and lowercases the text to prevent
        Tantivy from misinterpreting uppercase words as boolean operators (AND, OR, NOT).
        """
        clean_text = re.sub(r'[^a-zA-Z0-9\s]', ' ', raw_query)
        return clean_text.lower()

    def search(self, query, top_k):
        searcher = self.index.searcher()

        query = self.query_parser(query)
        if query is None:
            return []

        results = searcher.search(query, top_k)
        tmp = []
        for score, segment_address in results.hits:
            doc = searcher.doc(segment_address)
            case_id = doc["case_id"][0]
            paragraph_id = doc["paragraph_id"][0]
            tmp.append((case_id, paragraph_id, score))
        return tmp