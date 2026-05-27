from DataBaseGenerator import *
from InvertedIndexes import InvertedIndexTantivy

paragraphs_DB = "Databases/Paragraphs.db"
original_text_DB = "Databases/LegalCases.db"
paragraphs_inverted_index_DB = "Databases/ParagraphsInvertedIndex"
def configure_original_test_database():
    train_cases_dir = "RawFiles/task1_train_files_2026"
    train_citations_file = "RawFiles/task1_train_labels_2026.json"
    test_cases_dir = "RawFiles/task1_test_files_2026"
    test_citations_file = "RawFiles/task1_test_labels_2026.json"

    database = OriginalTextDatabase(original_text_DB)
    try:
        database.extract_records(train_cases_dir, train_citations_file)
        database.extract_records(test_cases_dir, test_citations_file)
    finally:
        database.close()

def configure_paragraphs_database():
    train_cases_dir = "RawFiles/task1_train_files_2026"
    test_cases_dir = "RawFiles/task1_test_files_2026"

    database = ParagraphDatabase(paragraphs_DB)
    try:
        database.extract_records(train_cases_dir)
        database.extract_records(test_cases_dir)
    finally:
        database.close()

def configure_paragraphs_inverted_index():
    my_db = ParagraphDatabase(paragraphs_DB)
    all_records = my_db.get_all_records()
    inverted_index = InvertedIndexTantivy(paragraphs_inverted_index_DB)
    InvertedIndexTantivy.generate_index(all_records, paragraphs_inverted_index_DB)


# if __name__ == "__main__":
#     configure_original_test_database()
#     configure_paragraphs_database()
#     configure_paragraphs_inverted_index()
