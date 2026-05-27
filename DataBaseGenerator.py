import sqlite3
import json
import os
from pathlib import Path
import re

from tqdm import tqdm

class OriginalTextDatabase:
    def __init__(self, db_name):
        Path(db_name).parent.mkdir(parents=True, exist_ok=True)
        self.db_name = db_name
        self.conn = sqlite3.connect(db_name)
        self.cursor = self.conn.cursor()
        self.cursor.execute('''
                CREATE TABLE IF NOT EXISTS cases (
                    case_id TEXT PRIMARY KEY,
                    original_text TEXT,
                    citations TEXT
                )
            ''')
        # Performance trick: WAL mode allows faster concurrent writes/reads
        self.cursor.execute("PRAGMA journal_mode=WAL;")
        self.conn.commit()

    def add_many_records(self, records):
        """Batch insert records for maximum efficiency."""
        if not records:
            return
        query = "INSERT OR IGNORE INTO cases (case_id, original_text, citations) VALUES (?, ?, ?)"
        self.cursor.executemany(query, records)
        self.conn.commit()

    def add_record(self, record):
        query = "INSERT OR IGNORE INTO cases (case_id, original_text, citations) VALUES (?, ?, ?)"
        self.cursor.execute(query, record)
        self.conn.commit()

    def extract_records(self, cases_dir, citations_file, batch_size=100):
        """Parses files and populates the database using batching."""
        if os.path.exists(citations_file):
            with open(citations_file, 'r', encoding='utf-8') as f:
                citations_map = json.load(f)
        else:
            citations_map = {}
            print(f"Warning: {citations_file} not found.")

        path_list = list(Path(cases_dir).glob("*.txt"))
        counter = 0
        curr_batch = []

        print(f"Reading files from {cases_dir}...")

        with tqdm(total=len(path_list), desc="Indexing Cases", unit="file") as pbar:
            for file_path in path_list:
                case_id = file_path.stem
                filename = file_path.name
                try:
                    with open(file_path, 'r', encoding='utf-8') as f:
                        text = f.read()

                    raw_citations = citations_map.get(filename, [])
                    clean_citations = [c.replace(".txt", "") for c in raw_citations]

                    curr_batch.append((case_id, text, json.dumps(clean_citations)))
                    if len(curr_batch) >= batch_size:
                        self.add_many_records(curr_batch)
                        curr_batch = []

                    counter += 1
                except Exception as e:
                    # Use pbar.write to avoid breaking the progress bar layout
                    pbar.write(f"Error processing {filename}: {e}")

                # Update progress bar by 1 for every file
                pbar.update(1)

        # --- Handle the remaining records ---
        if curr_batch:
            self.add_many_records(curr_batch)

        print(f"Successfully indexed {counter} cases into {self.db_name}.")

    def get_all_case_citations_pairs(self):
        self.cursor.execute("SELECT case_id, citations FROM cases")
        result = self.cursor.fetchall()
        return [(case_id, json.loads(citations)) for (case_id, citations) in result]

    def close(self):
        """Cleanly close the connection."""
        self.conn.close()

class ParagraphDatabase:
    def __init__(self, db_name):
        Path(db_name).parent.mkdir(parents=True, exist_ok=True)
        self.db_name = db_name
        self.conn = sqlite3.connect(db_name)
        self.cursor = self.conn.cursor()
        self.cursor.execute('''
                    CREATE TABLE IF NOT EXISTS paragraphs (
                        case_id TEXT,
                        paragraph_id TEXT,
                        text TEXT,
                        PRIMARY KEY (case_id, paragraph_id)
                    )
                ''')
        # Performance trick: WAL mode allows faster concurrent writes/reads
        self.cursor.execute("PRAGMA journal_mode=WAL;")
        self.conn.commit()

    def add_many_records(self, records):
        """Batch insert records for maximum efficiency."""
        if not records:
            return
        query = "INSERT OR IGNORE INTO paragraphs (case_id, paragraph_id, text) VALUES (?, ?, ?)"
        self.cursor.executemany(query, records)
        self.conn.commit()

    def extract_records(self, cases_dir, batch_size=100):
        """Parses files and populates the database using batching."""
        path_list = list(Path(cases_dir).glob("*.txt"))
        counter = 0
        curr_batch = []

        print(f"Reading files from {cases_dir}...")

        with tqdm(total=len(path_list), desc="Indexing Cases", unit="file") as pbar:
            for file_path in path_list:
                case_id = file_path.stem
                filename = file_path.name
                try:
                    with open(file_path, 'r', encoding='utf-8') as f:
                        text = f.read()

                    paragraph_dict = self.__extract_paragraphs(text)
                    for (paragraph_id, paragraph_text) in paragraph_dict.items():
                        curr_batch.append((case_id, paragraph_id, paragraph_text))
                        if len(curr_batch) >= batch_size:
                            self.add_many_records(curr_batch)
                            curr_batch = []

                    counter += 1
                except Exception as e:
                    # Use pbar.write to avoid breaking the progress bar layout
                    pbar.write(f"Error processing {filename}: {e}")

                # Update progress bar by 1 for every file
                pbar.update(1)

        # --- Handle the remaining records ---
        if curr_batch:
            self.add_many_records(curr_batch)

        print(f"Successfully indexed {counter} cases into {self.db_name}.")

    def close(self):
        """Cleanly close the connection."""
        self.conn.close()

    def __split_long_text(self, text: str, max_length: int) -> list:
        """
        Splits a long string into chunks without breaking words in half.
        """
        if len(text) <= max_length:
            return [text]

        chunks = []
        while len(text) > max_length:
            split_at = text.rfind(' ', 0, max_length)
            if split_at == -1:
                split_at = max_length

            chunks.append(text[:split_at].strip())
            text = text[split_at:].strip()

        if text:
            chunks.append(text.strip())

        return chunks

    def __extract_paragraphs(self, text, max_length = 500) :
        """
        Extracts paragraphs using sequential logic to ignore false positives,
        splits them if they are too long, and assigns fresh sequential IDs.
        """
        # 1. Normalize text (removes newlines, bullets, excess spaces)
        text = text.replace('\n', ' ').replace('•', ' ')
        text = re.sub(r'\s+', ' ', text)

        pattern = r'\[(\d{1,3})\]'
        start_indices = [match.start() for match in re.finditer(pattern, text)]

        raw_paragraphs = []

        # 2. Extract logical paragraphs using the rolling count logic
        if start_indices:
            rolling_count = 1

            for i in range(len(start_indices)):
                start = start_indices[i]
                target_text = text[start:start + 6]

                match = re.search(pattern, target_text)
                if not match:
                    continue

                number = int(match.group(1))
                end = start_indices[i + 1] if i + 1 < len(start_indices) else len(text)

                check_no = number - rolling_count

                # If it's a valid paragraph marker (within our +6 buffer)
                if 0 <= check_no <= 6:
                    marker_len = len(match.group(0))
                    # Append the text WITHOUT the valid marker
                    content = text[start + marker_len:end].strip()
                    raw_paragraphs.append(content)
                    rolling_count = number + 1
                else:
                    # It's an inline citation/footnote (e.g., year [2022])
                    # Append the text INCLUDING the marker to the previous paragraph
                    if len(raw_paragraphs) > 0:
                        raw_paragraphs[-1] += " " + text[start:end].strip()
                    else:
                        # Failsafe: if the text starts with a random citation before para 1
                        raw_paragraphs.append(text[start:end].strip())
        else:
            # If no markers exist at all, treat the whole text as one paragraph
            raw_paragraphs.append(text)

        # 3. Chunk long paragraphs and assign final sequential IDs
        final_paragraphs = {}
        new_id = 1

        for para in raw_paragraphs:
            if not para.strip():
                continue

            chunks = self.__split_long_text(para, max_length)
            for chunk in chunks:
                final_paragraphs[str(new_id)] = chunk
                new_id += 1

        return final_paragraphs





    def get_all_records(self):
        self.cursor.execute("SELECT * FROM paragraphs")
        return self.cursor.fetchall()

    def get_all_paragraph_ids(self):
        self.cursor.execute("SELECT case_id, paragraph_id FROM paragraphs")
        return self.cursor.fetchall()

    def get_paragraphs_by_case(self, case_id):
        """Fetches all paragraphs for a specific case, ordered by ID."""
        self.cursor.execute(
            "SELECT text FROM paragraphs WHERE case_id = ? ORDER BY paragraph_id ASC",
            (case_id,)
        )
        # Returns a flat list of strings
        return [row[0] for row in self.cursor.fetchall()]

    def get_case_to_paragraph_count(self):
        """Much faster than loading all records: uses SQL aggregation."""
        self.cursor.execute("SELECT case_id, COUNT(*) FROM paragraphs GROUP BY case_id")
        return self.cursor.fetchall()
