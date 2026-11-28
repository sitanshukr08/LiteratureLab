"""Persistent SQLite conversation sessions, turn lifecycle, and availability projection."""
from contextlib import contextmanager
from datetime import datetime, timezone
import json
import threading
import uuid

from .common import InputError

PROVIDERS = {'auto', 'gemini', 'groq'}
STRATEGIES = {'dense', 'hybrid', 'adaptive'}
OUTCOMES = {'answer', 'partial', 'clarify', 'inspect', 'social', 'redirect', 'abstain', 'error'}
UNSET = object()


class SessionNotFoundError(InputError):
    pass


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _default_context() -> dict:
    return {'referent_paper_ids': [], 'pending': None}


def _project_result(result_json: str | None, available_ids: set[str]) -> dict | None:
    if not result_json:
        return None
    result = json.loads(result_json)
    for claim in result.get('claims', []):
        for ref in claim.get('evidence', []):
            pid = ref.get('paper_id')
            if pid is not None:
                ref['source_available'] = pid in available_ids
    for node in result.get('evidence', []):
        pid = node.get('paper_id')
        if pid is not None:
            node['source_available'] = pid in available_ids
    return result


class SessionStore:
    def __init__(self, corpus):
        self.corpus = corpus
        self.lock = threading.RLock()
        now = _now()
        with self._db() as db:
            db.executescript('''
                CREATE TABLE IF NOT EXISTS sessions(
                    id TEXT PRIMARY KEY, created TEXT NOT NULL, updated TEXT NOT NULL,
                    paper_ids TEXT NOT NULL,
                    provider TEXT NOT NULL CHECK(provider IN ('auto','gemini','groq')),
                    strategy TEXT NOT NULL CHECK(strategy IN ('dense','hybrid','adaptive')),
                    context TEXT NOT NULL);
                CREATE TABLE IF NOT EXISTS turns(
                    id TEXT PRIMARY KEY, session_id TEXT NOT NULL REFERENCES sessions(id),
                    seq INTEGER NOT NULL, created TEXT NOT NULL, updated TEXT NOT NULL,
                    message TEXT NOT NULL, resolved_query TEXT, scope TEXT NOT NULL,
                    status TEXT NOT NULL CHECK(status IN ('processing','completed','failed')),
                    outcome TEXT, result TEXT, error TEXT, attempt INTEGER NOT NULL DEFAULT 1,
                    UNIQUE(session_id, seq));
                CREATE INDEX IF NOT EXISTS idx_turns_session_seq ON turns(session_id, seq);
            ''')
            db.execute(
                "UPDATE turns SET status='failed', outcome='error', result=NULL, "
                "error='Interrupted by application restart. Retry this turn.', updated=? WHERE status='processing'",
                (now,),
            )

    @contextmanager
    def _db(self):
        with self.corpus.db() as db:
            db.execute('PRAGMA foreign_keys = ON')
            yield db

    def _available_ids(self) -> set[str]:
        return {
            p['id'] for p in self.corpus.papers()
            if (self.corpus.root / 'pdfs' / f"{p['id']}.pdf").exists()
        }

    def _validate_papers(self, paper_ids) -> list[str]:
        raw = list(paper_ids or [])
        if len(raw) > 30:
            raise InputError('Select at most 30 papers per session.')
        deduped = list(dict.fromkeys(raw))
        known = {p['id'] for p in self.corpus.papers()}
        if not set(deduped) <= known:
            raise InputError('One or more selected papers do not exist in the library.')
        return deduped

    def _validate_prefs(self, provider: str, strategy: str):
        if provider not in PROVIDERS:
            raise InputError('Choose auto, gemini, or groq as the provider.')
        if strategy not in STRATEGIES:
            raise InputError('Choose dense, hybrid, or adaptive as the retrieval strategy.')

    def _format_session(self, row, available: set[str], turns: list[dict] | None = None) -> dict:
        stored = json.loads(row[3])
        avail = [pid for pid in stored if pid in available]
        unavail = [pid for pid in stored if pid not in available]
        data = {
            'id': row[0], 'created': row[1], 'updated': row[2],
            'paper_ids': stored, 'available_paper_ids': avail, 'unavailable_paper_ids': unavail,
            'provider': row[4], 'strategy': row[5], 'context': json.loads(row[6]),
        }
        if turns is not None:
            data['turns'] = turns
        return data

    def _format_turn(self, row, available: set[str]) -> dict:
        return {
            'id': row[0], 'session_id': row[1], 'seq': row[2], 'created': row[3], 'updated': row[4],
            'message': row[5], 'resolved_query': row[6], 'scope': json.loads(row[7]),
            'status': row[8], 'outcome': row[9], 'result': _project_result(row[10], available),
            'error': row[11], 'attempt': row[12],
        }

    def create_session(self, paper_ids=None, provider='auto', strategy='adaptive') -> dict:
        self._validate_prefs(provider, strategy)
        selected = self._validate_papers(paper_ids)
        sid, now, ctx = uuid.uuid4().hex, _now(), _default_context()
        with self.lock, self._db() as db:
            db.execute(
                'INSERT INTO sessions(id,created,updated,paper_ids,provider,strategy,context) VALUES (?,?,?,?,?,?,?)',
                (sid, now, now, json.dumps(selected), provider, strategy, json.dumps(ctx)),
            )
            row = db.execute('SELECT id,created,updated,paper_ids,provider,strategy,context FROM sessions WHERE id=?', (sid,)).fetchone()
        return self._format_session(row, self._available_ids(), [])

    def list_sessions(self) -> list[dict]:
        available = self._available_ids()
        with self._db() as db:
            rows = db.execute(
                'SELECT s.id,s.created,s.updated,s.paper_ids,s.provider,s.strategy,s.context,COUNT(t.id) '
                'FROM sessions s LEFT JOIN turns t ON t.session_id=s.id '
                'GROUP BY s.id ORDER BY s.updated DESC, s.rowid DESC LIMIT 50'
            ).fetchall()
        return [dict(self._format_session(r[:7], available), turn_count=r[7]) for r in rows]

    def get_session(self, session_id: str) -> dict:
        available = self._available_ids()
        with self._db() as db:
            row = db.execute(
                'SELECT id,created,updated,paper_ids,provider,strategy,context FROM sessions WHERE id=?',
                (session_id,),
            ).fetchone()
            if not row:
                raise SessionNotFoundError('Session not found.')
            turn_rows = db.execute(
                'SELECT id,session_id,seq,created,updated,message,resolved_query,scope,status,outcome,result,error,attempt '
                'FROM turns WHERE session_id=? ORDER BY seq ASC',
                (session_id,),
            ).fetchall()
        return self._format_session(row, available, [self._format_turn(t, available) for t in turn_rows])

    def update_session(self, session_id: str, paper_ids=UNSET, provider=UNSET, strategy=UNSET) -> dict:
        with self.lock, self._db() as db:
            row = db.execute(
                'SELECT id,created,updated,paper_ids,provider,strategy,context FROM sessions WHERE id=?',
                (session_id,),
            ).fetchone()
            if not row:
                raise SessionNotFoundError('Session not found.')
            new_papers = json.loads(row[3]) if paper_ids is UNSET else self._validate_papers(paper_ids)
            new_provider = row[4] if provider is UNSET else provider
            new_strategy = row[5] if strategy is UNSET else strategy
            self._validate_prefs(new_provider, new_strategy)
            ctx = json.loads(row[6])
            if paper_ids is not UNSET:
                allowed = set(new_papers)
                ctx['referent_paper_ids'] = [pid for pid in ctx.get('referent_paper_ids', []) if pid in allowed]
            db.execute(
                'UPDATE sessions SET updated=?, paper_ids=?, provider=?, strategy=?, context=? WHERE id=?',
                (_now(), json.dumps(new_papers), new_provider, new_strategy, json.dumps(ctx), session_id),
            )
        return self.get_session(session_id)

    def _fetch_turn(self, db, turn_id: str, available: set[str]) -> dict:
        row = db.execute(
            'SELECT id,session_id,seq,created,updated,message,resolved_query,scope,status,outcome,result,error,attempt '
            'FROM turns WHERE id=?',
            (turn_id,),
        ).fetchone()
        return self._format_turn(row, available)

    @staticmethod
    def _scope_snapshot(paper_ids_json: str, provider: str, strategy: str, available: set[str]) -> dict:
        stored = json.loads(paper_ids_json)
        return {
            'paper_ids': [p for p in stored if p in available],
            'unavailable_paper_ids': [p for p in stored if p not in available],
            'provider': provider,
            'strategy': strategy,
        }

    def begin_turn(self, session_id: str, message: str, resolved_query: str | None = None) -> dict:
        if not isinstance(message, str) or not message.strip() or len(message) > 1200:
            raise InputError('Ask a question between 1 and 1200 characters.')
        available = self._available_ids()
        with self.lock, self._db() as db:
            row = db.execute('SELECT paper_ids,provider,strategy FROM sessions WHERE id=?', (session_id,)).fetchone()
            if not row:
                raise SessionNotFoundError('Session not found.')
            if db.execute("SELECT 1 FROM turns WHERE session_id=? AND status='processing'", (session_id,)).fetchone():
                raise InputError('Another turn is already processing in this session.')
            scope = self._scope_snapshot(row[0], row[1], row[2], available)
            seq = db.execute('SELECT COALESCE(MAX(seq),0) FROM turns WHERE session_id=?', (session_id,)).fetchone()[0] + 1
            tid, now = uuid.uuid4().hex, _now()
            db.execute(
                'INSERT INTO turns(id,session_id,seq,created,updated,message,resolved_query,scope,status,attempt) '
                "VALUES (?,?,?,?,?,?,?,?,'processing',1)",
                (tid, session_id, seq, now, now, message, resolved_query, json.dumps(scope)),
            )
            db.execute('UPDATE sessions SET updated=? WHERE id=?', (now, session_id))
            return self._fetch_turn(db, tid, available)

    def complete_turn(self, session_id: str, turn_id: str, *, outcome: str, result: dict | None = None,
                      resolved_query: str | None = None, context: dict | None = None, expected_attempt: int | None = None) -> dict:
        if outcome not in OUTCOMES:
            raise InputError('Invalid turn outcome.')
        now = _now()
        with self.lock, self._db() as db:
            row = db.execute('SELECT status,attempt,resolved_query FROM turns WHERE id=? AND session_id=?', (turn_id, session_id)).fetchone()
            if not row:
                raise InputError('Turn not found in this session.')
            if row[0] != 'processing' or (expected_attempt is not None and row[1] != expected_attempt):
                raise InputError('Turn is no longer active for completion.')
            final_query = row[2] if resolved_query is None else resolved_query
            db.execute(
                "UPDATE turns SET status='completed', outcome=?, result=?, error=NULL, resolved_query=?, updated=? WHERE id=?",
                (outcome, json.dumps(result) if result is not None else None, final_query, now, turn_id),
            )
            if context is not None:
                db.execute('UPDATE sessions SET context=?, updated=? WHERE id=?', (json.dumps(context), now, session_id))
            else:
                db.execute('UPDATE sessions SET updated=? WHERE id=?', (now, session_id))
            return self._fetch_turn(db, turn_id, self._available_ids())

    def fail_turn(self, session_id: str, turn_id: str, error: str, *, expected_attempt: int | None = None) -> dict:
        now = _now()
        with self.lock, self._db() as db:
            row = db.execute('SELECT status,attempt FROM turns WHERE id=? AND session_id=?', (turn_id, session_id)).fetchone()
            if not row:
                raise InputError('Turn not found in this session.')
            if row[0] != 'processing' or (expected_attempt is not None and row[1] != expected_attempt):
                raise InputError('Turn is no longer active for failure recording.')
            db.execute(
                "UPDATE turns SET status='failed', outcome='error', result=NULL, error=?, updated=? WHERE id=?",
                (str(error)[:400], now, turn_id),
            )
            db.execute('UPDATE sessions SET updated=? WHERE id=?', (now, session_id))
            return self._fetch_turn(db, turn_id, self._available_ids())

    def retry_last_turn(self, session_id: str) -> dict:
        available = self._available_ids()
        with self.lock, self._db() as db:
            s_row = db.execute('SELECT paper_ids,provider,strategy FROM sessions WHERE id=?', (session_id,)).fetchone()
            if not s_row:
                raise SessionNotFoundError('Session not found.')
            t_row = db.execute(
                'SELECT id,status,attempt FROM turns WHERE session_id=? ORDER BY seq DESC LIMIT 1', (session_id,),
            ).fetchone()
            if not t_row or t_row[1] != 'failed':
                raise InputError('Only the latest failed turn can be retried.')
            scope = self._scope_snapshot(s_row[0], s_row[1], s_row[2], available)
            now = _now()
            db.execute(
                "UPDATE turns SET status='processing', outcome=NULL, result=NULL, error=NULL, scope=?, attempt=?, updated=? WHERE id=?",
                (json.dumps(scope), t_row[2] + 1, now, t_row[0]),
            )
            db.execute('UPDATE sessions SET updated=? WHERE id=?', (now, session_id))
            return self._fetch_turn(db, t_row[0], available)

    def bounded_history(self, session_id: str, max_messages: int = 8, max_words: int = 2000) -> list[dict]:
        session = self.get_session(session_id)
        messages = []
        for turn in session['turns']:
            if turn['status'] != 'completed':
                continue
            messages.append({'role': 'user', 'content': turn['message']})
            result = turn.get('result') or {}
            claims = [c.get('text', '') for c in result.get('claims', []) if c.get('text')]
            reply = result.get('reply') or (' '.join(claims) if claims else '')
            if reply.strip():
                messages.append({'role': 'assistant', 'content': reply.strip()})
        window, words = [], 0
        for msg in reversed(messages):
            count = len(msg['content'].split())
            if len(window) >= max_messages or (window and words + count > max_words) or count > max_words:
                break
            window.append(msg)
            words += count
        return list(reversed(window))
