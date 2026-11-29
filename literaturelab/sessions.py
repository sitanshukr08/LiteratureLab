"""Persistent SQLite conversation sessions and atomic turn lifecycle."""
from contextlib import contextmanager
from datetime import datetime, timezone
import json
import threading
import uuid

from .common import InputError
from .session_helpers import (
    FAILURE_MESSAGES,
    MAX_HISTORY_MESSAGES,
    MAX_HISTORY_WORDS,
    bounded_history_window,
    project_result,
    safe_error_message,
    validate_context,
)

PROVIDERS = {'auto', 'gemini', 'groq'}
STRATEGIES = {'dense', 'hybrid', 'adaptive'}
COMPLETED_OUTCOMES = {'answer', 'partial', 'clarify', 'inspect', 'social', 'redirect', 'abstain'}
UNSET = object()


class SessionNotFoundError(InputError):
    pass


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _default_context() -> dict:
    return {'referent_paper_ids': [], 'pending': None}


class SessionStore:
    """Single-user session store assuming one active application owner per SQLite database."""

    def __init__(self, corpus):
        self.corpus = corpus
        self.lock = threading.RLock()
        now = _now()
        with self._db(immediate=True) as db:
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
                "UPDATE turns SET status='failed', outcome='error', result=NULL, error=?, updated=? WHERE status='processing'",
                (FAILURE_MESSAGES['interrupted'], now),
            )

    @contextmanager
    def _db(self, immediate: bool = False):
        with self.corpus.db() as db:
            db.execute('PRAGMA foreign_keys = ON')
            if immediate:
                db.execute('BEGIN IMMEDIATE')
            yield db

    def _available_ids_in_db(self, db) -> set[str]:
        rows = db.execute('SELECT id FROM papers').fetchall()
        return {r[0] for r in rows if (self.corpus.root / 'pdfs' / f'{r[0]}.pdf').exists()}

    def _validate_papers(self, paper_ids, db) -> list[str]:
        raw = list(paper_ids or [])
        if len(raw) > 30:
            raise InputError('Select at most 30 papers per session.')
        deduped = list(dict.fromkeys(raw))
        known = {r[0] for r in db.execute('SELECT id FROM papers').fetchall()}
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
        ctx = json.loads(row[6])
        lost = [pid for pid in ctx.get('referent_paper_ids', []) if pid in stored and pid not in available]
        ctx['referent_paper_ids'] = [pid for pid in ctx.get('referent_paper_ids', []) if pid in available]
        data = {
            'id': row[0], 'created': row[1], 'updated': row[2],
            'paper_ids': stored, 'unavailable_referent_paper_ids': lost,
            'available_paper_ids': [pid for pid in stored if pid in available],
            'unavailable_paper_ids': [pid for pid in stored if pid not in available],
            'provider': row[4], 'strategy': row[5], 'context': ctx,
        }
        if turns is not None:
            data['turns'] = turns
        return data

    def _format_turn(self, row, available: set[str]) -> dict:
        return {
            'id': row[0], 'session_id': row[1], 'seq': row[2], 'created': row[3], 'updated': row[4],
            'message': row[5], 'resolved_query': row[6], 'scope': json.loads(row[7]),
            'status': row[8], 'outcome': row[9], 'result': project_result(row[10], available),
            'error': row[11], 'attempt': row[12],
        }

    def _fetch_turn(self, db, turn_id: str, available: set[str]) -> dict:
        row = db.execute(
            'SELECT id,session_id,seq,created,updated,message,resolved_query,scope,status,outcome,result,error,attempt '
            'FROM turns WHERE id=?', (turn_id,),
        ).fetchone()
        return self._format_turn(row, available)

    @staticmethod
    def _scope_snapshot(paper_ids_json: str, provider: str, strategy: str, available: set[str]) -> dict:
        stored = json.loads(paper_ids_json)
        return {
            'paper_ids': [p for p in stored if p in available],
            'unavailable_paper_ids': [p for p in stored if p not in available],
            'provider': provider, 'strategy': strategy,
        }

    def create_session(self, paper_ids=None, provider='auto', strategy='adaptive') -> dict:
        self._validate_prefs(provider, strategy)
        sid, now, ctx = uuid.uuid4().hex, _now(), _default_context()
        with self.lock, self._db(immediate=True) as db:
            selected = self._validate_papers(paper_ids, db)
            db.execute(
                'INSERT INTO sessions(id,created,updated,paper_ids,provider,strategy,context) VALUES (?,?,?,?,?,?,?)',
                (sid, now, now, json.dumps(selected), provider, strategy, json.dumps(ctx)),
            )
            row = db.execute('SELECT id,created,updated,paper_ids,provider,strategy,context FROM sessions WHERE id=?', (sid,)).fetchone()
            return self._format_session(row, self._available_ids_in_db(db), [])

    def list_sessions(self) -> list[dict]:
        with self._db() as db:
            available = self._available_ids_in_db(db)
            rows = db.execute(
                'SELECT s.id,s.created,s.updated,s.paper_ids,s.provider,s.strategy,s.context,COUNT(t.id) '
                'FROM sessions s LEFT JOIN turns t ON t.session_id=s.id '
                'GROUP BY s.id ORDER BY s.updated DESC, s.rowid DESC'
            ).fetchall()
        return [dict(self._format_session(r[:7], available), turn_count=r[7]) for r in rows]

    def get_session(self, session_id: str) -> dict:
        with self._db() as db:
            available = self._available_ids_in_db(db)
            row = db.execute('SELECT id,created,updated,paper_ids,provider,strategy,context FROM sessions WHERE id=?', (session_id,)).fetchone()
            if not row:
                raise SessionNotFoundError('Session not found.')
            turn_rows = db.execute(
                'SELECT id,session_id,seq,created,updated,message,resolved_query,scope,status,outcome,result,error,attempt '
                'FROM turns WHERE session_id=? ORDER BY seq ASC', (session_id,),
            ).fetchall()
        return self._format_session(row, available, [self._format_turn(t, available) for t in turn_rows])

    def update_session(self, session_id: str, paper_ids=UNSET, provider=UNSET, strategy=UNSET) -> dict:
        with self.lock, self._db(immediate=True) as db:
            row = db.execute('SELECT id,created,updated,paper_ids,provider,strategy,context FROM sessions WHERE id=?', (session_id,)).fetchone()
            if not row:
                raise SessionNotFoundError('Session not found.')
            if db.execute("SELECT 1 FROM turns WHERE session_id=? AND status='processing'", (session_id,)).fetchone():
                raise InputError('Cannot change session sources or preferences while a turn is processing.')
            new_papers = json.loads(row[3]) if paper_ids is UNSET else self._validate_papers(paper_ids, db)
            new_provider = row[4] if provider is UNSET else provider
            new_strategy = row[5] if strategy is UNSET else strategy
            self._validate_prefs(new_provider, new_strategy)
            ctx = json.loads(row[6])
            if paper_ids is not UNSET:
                allowed = set(new_papers)
                ctx['referent_paper_ids'] = [pid for pid in ctx.get('referent_paper_ids', []) if pid in allowed]
                pending = ctx.get('pending')
                if isinstance(pending, dict) and pending.get('reason') in {'paper', 'unavailable'}:
                    candidates = [pid for pid in pending.get('candidate_paper_ids', []) if pid in allowed]
                    ctx['pending'] = dict(pending, candidate_paper_ids=candidates) if candidates else None
            db.execute(
                'UPDATE sessions SET updated=?, paper_ids=?, provider=?, strategy=?, context=? WHERE id=?',
                (_now(), json.dumps(new_papers), new_provider, new_strategy, json.dumps(ctx), session_id),
            )
        return self.get_session(session_id)

    def begin_turn(self, session_id: str, message: str, resolved_query: str | None = None) -> dict:
        if not isinstance(message, str) or not message.strip() or len(message) > 1200:
            raise InputError('Ask a question between 1 and 1200 characters.')
        with self.lock, self._db(immediate=True) as db:
            row = db.execute('SELECT paper_ids,provider,strategy FROM sessions WHERE id=?', (session_id,)).fetchone()
            if not row:
                raise SessionNotFoundError('Session not found.')
            if db.execute("SELECT 1 FROM turns WHERE session_id=? AND status='processing'", (session_id,)).fetchone():
                raise InputError('Another turn is already processing in this session.')
            available = self._available_ids_in_db(db)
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

    def complete_turn(self, session_id: str, turn_id: str, *, expected_attempt: int, outcome: str,
                      result: dict | None = None, resolved_query: str | None = None, context: dict | None = None) -> dict:
        if isinstance(expected_attempt, bool) or not isinstance(expected_attempt, int) or expected_attempt < 1:
            raise InputError('A valid expected_attempt integer is required.')
        if outcome not in COMPLETED_OUTCOMES:
            raise InputError('Invalid completed turn outcome.')
        now = _now()
        with self.lock, self._db(immediate=True) as db:
            row = db.execute('SELECT status,attempt,resolved_query,scope FROM turns WHERE id=? AND session_id=?', (turn_id, session_id)).fetchone()
            if not row:
                raise InputError('Turn not found in this session.')
            if row[0] != 'processing' or row[1] != expected_attempt:
                raise InputError('Turn is no longer active for completion.')
            available = self._available_ids_in_db(db)
            effective_allowed = set(json.loads(row[3]).get('paper_ids', [])) & available
            validated_ctx = validate_context(context, effective_allowed) if context is not None else None
            final_query = row[2] if resolved_query is None else resolved_query
            cur = db.execute(
                "UPDATE turns SET status='completed', outcome=?, result=?, error=NULL, resolved_query=?, updated=? "
                "WHERE id=? AND session_id=? AND status='processing' AND attempt=?",
                (outcome, json.dumps(result) if result is not None else None, final_query, now, turn_id, session_id, expected_attempt),
            )
            if cur.rowcount != 1:
                raise InputError('Turn is no longer active for completion.')
            if validated_ctx is not None:
                db.execute('UPDATE sessions SET context=?, updated=? WHERE id=?', (json.dumps(validated_ctx), now, session_id))
            else:
                db.execute('UPDATE sessions SET updated=? WHERE id=?', (now, session_id))
            return self._fetch_turn(db, turn_id, available)

    def fail_turn(self, session_id: str, turn_id: str, error: str, *, expected_attempt: int) -> dict:
        if isinstance(expected_attempt, bool) or not isinstance(expected_attempt, int) or expected_attempt < 1:
            raise InputError('A valid expected_attempt integer is required.')
        safe_error = safe_error_message(error)
        now = _now()
        with self.lock, self._db(immediate=True) as db:
            cur = db.execute(
                "UPDATE turns SET status='failed', outcome='error', result=NULL, error=?, updated=? "
                "WHERE id=? AND session_id=? AND status='processing' AND attempt=?",
                (safe_error, now, turn_id, session_id, expected_attempt),
            )
            if cur.rowcount != 1:
                raise InputError('Turn is no longer active for failure recording.')
            db.execute('UPDATE sessions SET updated=? WHERE id=?', (now, session_id))
            return self._fetch_turn(db, turn_id, self._available_ids_in_db(db))

    def retry_last_turn(self, session_id: str) -> dict:
        with self.lock, self._db(immediate=True) as db:
            s_row = db.execute('SELECT paper_ids,provider,strategy FROM sessions WHERE id=?', (session_id,)).fetchone()
            if not s_row:
                raise SessionNotFoundError('Session not found.')
            t_row = db.execute('SELECT id,status,attempt FROM turns WHERE session_id=? ORDER BY seq DESC LIMIT 1', (session_id,)).fetchone()
            if not t_row or t_row[1] != 'failed':
                raise InputError('Only the latest failed turn can be retried.')
            available = self._available_ids_in_db(db)
            scope = self._scope_snapshot(s_row[0], s_row[1], s_row[2], available)
            now = _now()
            cur = db.execute(
                "UPDATE turns SET status='processing', outcome=NULL, result=NULL, error=NULL, resolved_query=NULL, "
                "scope=?, attempt=?, updated=? WHERE id=? AND status='failed' AND attempt=?",
                (json.dumps(scope), t_row[2] + 1, now, t_row[0], t_row[2]),
            )
            if cur.rowcount != 1:
                raise InputError('Only the latest failed turn can be retried.')
            db.execute('UPDATE sessions SET updated=? WHERE id=?', (now, session_id))
            return self._fetch_turn(db, t_row[0], available)

    def bounded_history(self, session_id: str, max_messages: int = MAX_HISTORY_MESSAGES,
                        max_words: int = MAX_HISTORY_WORDS) -> list[dict]:
        return bounded_history_window(self.get_session(session_id)['turns'], max_messages, max_words)
