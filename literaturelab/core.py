"""Corpus persistence, embedding wrapper, and compatibility exports."""
from contextlib import contextmanager
import hashlib
import json
from pathlib import Path
import re
import sqlite3
import threading
import unicodedata

import numpy as np


class InputError(ValueError):
    pass


def normalize(text):
    return re.sub(r'\s+', ' ', unicodedata.normalize('NFKC', text)).strip()


INDEX_POLICY_VERSION = 'v2-appendix-evidence'

from .pdf_ingest import extract_paper_records  # noqa: E402
from .retrieval import (  # noqa: E402,F401
    broad_question,
    normalize_question,
    overview_question,
    question_terms,
    rrf,
    search_corpus,
)


class Embedder:
    def __init__(self, path):
        self.path = path
        self.model = None
        self.lock = threading.Lock()

    def encode(self, texts, query=False):
        with self.lock:
            if self.model is None:
                from fastembed import TextEmbedding
                if not (self.path / 'model_optimized.onnx').exists():
                    raise InputError('Embedding model is missing. Run Setup.ps1 first.')
                self.model = TextEmbedding(
                    'BAAI/bge-small-en-v1.5',
                    specific_model_path=str(self.path),
                    local_files_only=True,
                    providers=['CPUExecutionProvider'],
                    threads=4,
                )
            method = self.model.query_embed if query else self.model.embed
            rows = np.asarray(list(method(texts)), dtype=np.float32)
            return rows / np.maximum(np.linalg.norm(rows, axis=1, keepdims=True), 1e-8)


class Corpus:
    def __init__(self, root, embedder=None):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        (self.root / 'pdfs').mkdir(exist_ok=True)
        self.embedder = embedder or Embedder(self.root.parent / 'models/bge')
        self.lock = threading.RLock()
        with self.db() as db:
            db.executescript('''
                CREATE TABLE IF NOT EXISTS papers(id TEXT PRIMARY KEY, metadata TEXT NOT NULL);
                CREATE TABLE IF NOT EXISTS nodes(id TEXT PRIMARY KEY, paper_id TEXT NOT NULL, metadata TEXT NOT NULL, vector BLOB NOT NULL);
                CREATE VIRTUAL TABLE IF NOT EXISTS search USING fts5(id UNINDEXED, text, title, section);
                CREATE TABLE IF NOT EXISTS history(id TEXT PRIMARY KEY, created TEXT NOT NULL, result TEXT NOT NULL);
                CREATE TABLE IF NOT EXISTS cache(key TEXT PRIMARY KEY, result TEXT NOT NULL);
            ''')

    @contextmanager
    def db(self):
        db = sqlite3.connect(self.root / 'library.sqlite3', timeout=30)
        try:
            yield db
            db.commit()
        except Exception:
            db.rollback()
            raise
        finally:
            db.close()

    def papers(self):
        with self.db() as db:
            return [json.loads(row[0]) for row in db.execute('SELECT metadata FROM papers ORDER BY rowid')]

    def nodes(self):
        with self.db() as db:
            return [json.loads(row[0]) for row in db.execute('SELECT metadata FROM nodes ORDER BY rowid')]

    def ingest(self, raw, filename, title=None, aliases=None):
        if len(raw) > 20 * 1024**2 or not raw.startswith(b'%PDF-'):
            raise InputError('Upload a valid PDF smaller than 20 MB.')
        digest = hashlib.sha256(raw).hexdigest()
        paper_id = digest[:16]
        with self.lock:
            existing = next((p for p in self.papers() if p['id'] == paper_id), None)
            if existing:
                return dict(existing, duplicate=True)
            paper, nodes = extract_paper_records(raw, filename, digest, title, aliases)
            vectors = self.embedder.encode([f"{n['title']} / {n['section']}\n{n['text']}" for n in nodes])
            pdf_path = self.root / 'pdfs' / f'{paper_id}.pdf'
            pdf_path.write_bytes(raw)
            with self.db() as db:
                db.execute('INSERT INTO papers VALUES (?,?)', (paper_id, json.dumps(paper)))
                db.executemany('INSERT INTO nodes VALUES (?,?,?,?)', [(n['id'], paper_id, json.dumps(n), v.tobytes()) for n, v in zip(nodes, vectors)])
                db.executemany('INSERT INTO search(id,text,title,section) VALUES (?,?,?,?)', [(n['id'], n['text'], n['title'], n['section']) for n in nodes])
            return dict(paper, duplicate=False)

    def delete(self, paper_id):
        with self.lock, self.db() as db:
            if not db.execute('SELECT 1 FROM papers WHERE id=?', (paper_id,)).fetchone():
                raise InputError('Paper not found.')
            db.execute('DELETE FROM search WHERE id IN (SELECT id FROM nodes WHERE paper_id=?)', (paper_id,))
            db.execute('DELETE FROM nodes WHERE paper_id=?', (paper_id,))
            db.execute('DELETE FROM papers WHERE id=?', (paper_id,))
            db.execute('DELETE FROM cache')
            # Keep past research notes, but source PDFs removed by the user are no longer accessible.
            (self.root / 'pdfs' / f'{paper_id}.pdf').unlink(missing_ok=True)

    def search(self, question, paper_ids=None, strategy='adaptive'):
        return search_corpus(self.db, self.embedder, self.papers(), question, paper_ids, strategy)
