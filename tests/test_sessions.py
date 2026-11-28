from concurrent.futures import ThreadPoolExecutor

from fastapi.testclient import TestClient
import pytest

from literaturelab.api import create_app
from literaturelab.core import Corpus, InputError
from literaturelab.sessions import SessionStore
from test_core import FakeEmbedder, pdf_bytes


@pytest.fixture
def env(tmp_path):
    corpus = Corpus(tmp_path, FakeEmbedder())
    p1 = corpus.ingest(pdf_bytes('Paper One'), 'one.pdf')
    p2 = corpus.ingest(pdf_bytes('Paper Two'), 'two.pdf')
    store = SessionStore(corpus)
    return corpus, store, p1['id'], p2['id']


def test_persistence_across_restart_and_legacy_db_compatibility(tmp_path):
    corpus = Corpus(tmp_path, FakeEmbedder())
    p1 = corpus.ingest(pdf_bytes('Paper One'), 'one.pdf')
    with corpus.db() as db:
        db.execute("INSERT INTO history VALUES ('h1', '2026-01-01T00:00:00Z', '{\"question\":\"old\"}')")
        db.execute("INSERT INTO cache VALUES ('c1', '{\"cached\":true}')")
    store = SessionStore(corpus)
    s = store.create_session([p1['id']])
    t1 = store.begin_turn(s['id'], 'First question?')
    store.complete_turn(s['id'], t1['id'], expected_attempt=t1['attempt'], outcome='answer',
                        result={'claims': [{'text': 'Fact 1.', 'evidence': [{'paper_id': p1['id'], 'pages': [1], 'quote': 'Recursive retrieval'}]}]})
    t2 = store.begin_turn(s['id'], 'Follow up?')
    store.complete_turn(s['id'], t2['id'], expected_attempt=t2['attempt'], outcome='answer',
                        result={'claims': [{'text': 'Fact 2.', 'evidence': []}]})

    reopened_corpus = Corpus(tmp_path, FakeEmbedder())
    reopened_store = SessionStore(reopened_corpus)
    loaded = reopened_store.get_session(s['id'])
    assert [t['message'] for t in loaded['turns']] == ['First question?', 'Follow up?']
    assert [t['seq'] for t in loaded['turns']] == [1, 2]
    assert len(reopened_corpus.papers()) == 1
    with reopened_corpus.db() as db:
        assert db.execute('SELECT COUNT(*) FROM history').fetchone()[0] == 1
        assert db.execute('SELECT COUNT(*) FROM cache').fetchone()[0] == 1


def test_session_isolation_scope_validation_and_context_guards(env):
    corpus, store, p1, p2 = env
    s1 = store.create_session([p1])
    s2 = store.create_session([p2])
    t1 = store.begin_turn(s1['id'], 'Question for one')
    # Active processing turn blocks incompatible scope/preference updates
    with pytest.raises(InputError):
        store.update_session(s1['id'], paper_ids=[p2])
    # Out-of-scope or malformed context cannot complete a turn
    with pytest.raises(InputError):
        store.complete_turn(s1['id'], t1['id'], expected_attempt=t1['attempt'], outcome='answer',
                            context={'referent_paper_ids': [p2], 'pending': None})
    assert store.get_session(s1['id'])['turns'][0]['status'] == 'processing'

    store.complete_turn(s1['id'], t1['id'], expected_attempt=t1['attempt'], outcome='answer',
                        context={'referent_paper_ids': [p1], 'pending': 'clarify'})
    with pytest.raises(InputError):
        store.complete_turn(s2['id'], t1['id'], expected_attempt=1, outcome='answer')
    with pytest.raises(InputError):
        store.create_session(['missing-paper'])
    with pytest.raises(InputError):
        store.create_session([p1] * 31)

    empty = store.create_session([])
    assert empty['paper_ids'] == [] and empty['available_paper_ids'] == []

    updated = store.update_session(s1['id'], paper_ids=[p2])
    assert updated['paper_ids'] == [p2]
    assert updated['context']['referent_paper_ids'] == []
    assert len(updated['turns']) == 1

    # Deletion during an active turn blocks retaining the deleted paper as active referent
    t2 = store.begin_turn(s1['id'], 'Question before deletion')
    corpus.delete(p2)
    with pytest.raises(InputError):
        store.complete_turn(s1['id'], t2['id'], expected_attempt=t2['attempt'], outcome='answer',
                            context={'referent_paper_ids': [p2], 'pending': None})
    store.complete_turn(s1['id'], t2['id'], expected_attempt=t2['attempt'], outcome='answer',
                        context={'referent_paper_ids': [], 'pending': None})

    # Previously retained referent is excluded from active context after later deletion
    s3 = store.create_session([p1])
    t3 = store.begin_turn(s3['id'], 'Keep referent')
    store.complete_turn(s3['id'], t3['id'], expected_attempt=t3['attempt'], outcome='answer',
                        context={'referent_paper_ids': [p1], 'pending': None})
    corpus.delete(p1)
    assert store.get_session(s3['id'])['context']['referent_paper_ids'] == []


def test_turn_lifecycle_mandatory_attempt_retry_reset_and_concurrent_exclusivity(env):
    corpus, store, p1, p2 = env
    s = store.create_session([p1])
    t1 = store.begin_turn(s['id'], 'Initial question', resolved_query='old resolved query')
    with pytest.raises(TypeError):
        store.complete_turn(s['id'], t1['id'], outcome='answer')
    with pytest.raises(TypeError):
        store.fail_turn(s['id'], t1['id'], 'Quota reached')
    with pytest.raises(InputError):
        store.complete_turn(s['id'], t1['id'], expected_attempt=t1['attempt'], outcome='error', result={'claims': []})
    with pytest.raises(InputError):
        store.begin_turn(s['id'], 'Concurrent turn')

    store.fail_turn(s['id'], t1['id'], 'provider_quota', expected_attempt=t1['attempt'])
    loaded = store.get_session(s['id'])
    assert loaded['turns'][0]['status'] == 'failed' and loaded['turns'][0]['result'] is None
    assert 'quota' in loaded['turns'][0]['error'].lower()
    store.update_session(s['id'], paper_ids=[p2])

    # Concurrent retry across two independent SessionStore instances: only one succeeds
    store_b = SessionStore(Corpus(corpus.root, FakeEmbedder()))
    with ThreadPoolExecutor(max_workers=2) as pool:
        futures = [pool.submit(st.retry_last_turn, s['id']) for st in (store, store_b)]
        outcomes = []
        for f in futures:
            try:
                outcomes.append(('ok', f.result()))
            except InputError as exc:
                outcomes.append(('err', str(exc)))
    oks = [val for kind, val in outcomes if kind == 'ok']
    errs = [val for kind, val in outcomes if kind == 'err']
    assert len(oks) == 1 and len(errs) == 1
    retried = oks[0]
    assert retried['id'] == t1['id'] and retried['attempt'] == 2
    assert retried['resolved_query'] is None and retried['scope']['paper_ids'] == [p2]

    with pytest.raises(InputError):
        store.complete_turn(s['id'], t1['id'], expected_attempt=1, outcome='answer')
    with pytest.raises(InputError):
        store.fail_turn(s['id'], t1['id'], 'Late error', expected_attempt=1)
    store.complete_turn(s['id'], t1['id'], expected_attempt=2, outcome='answer', result={'claims': []})
    with pytest.raises(InputError):
        store.retry_last_turn(s['id'])

    # Unknown or secret-shaped error strings still transition to failed with generic safe message and remain retryable
    t3 = store.begin_turn(s['id'], 'Secret failure test')
    failed_t3 = store.fail_turn(s['id'], t3['id'], 'gsk_synthetic_secret_should_not_persist', expected_attempt=t3['attempt'])
    assert failed_t3['status'] == 'failed' and failed_t3['result'] is None
    assert 'gsk_synthetic_secret' not in failed_t3['error']
    retried_t3 = store.retry_last_turn(s['id'])
    assert retried_t3['id'] == t3['id'] and retried_t3['attempt'] == 2
    store.complete_turn(s['id'], t3['id'], expected_attempt=2, outcome='answer', result={'claims': []})

    t2 = store.begin_turn(s['id'], 'Interrupted question')
    restarted = SessionStore(corpus)
    after = restarted.get_session(s['id'])
    assert after['turns'][-1]['id'] == t2['id'] and after['turns'][-1]['status'] == 'failed'


def test_deleted_source_and_independent_bounded_history_and_unbounded_listing(env):
    corpus, store, p1, p2 = env
    s = store.create_session([p1, p2])
    t1 = store.begin_turn(s['id'], 'Cite paper one')
    store.complete_turn(s['id'], t1['id'], expected_attempt=t1['attempt'], outcome='answer', result={
        'claims': [{'text': 'Supported claim.', 'evidence': [{'paper_id': p1, 'pages': [1], 'quote': 'text'}]}]
    })
    corpus.delete(p1)
    loaded = store.get_session(s['id'])
    assert loaded['paper_ids'] == [p1, p2]
    assert loaded['available_paper_ids'] == [p2]
    assert loaded['unavailable_paper_ids'] == [p1]
    assert loaded['turns'][0]['result']['claims'][0]['evidence'][0]['source_available'] is False

    # 8-message limit with short turns (6 turns = 12 messages -> 8 returned, 6+1=7 stored)
    for i in range(6):
        ti = store.begin_turn(s['id'], f'Short question {i}')
        store.complete_turn(s['id'], ti['id'], expected_attempt=ti['attempt'], outcome='answer', result={'claims': [{'text': f'Short answer {i}'}]})
    msg_window = store.bounded_history(s['id'], max_messages=20, max_words=5000)
    assert len(msg_window) == 8
    assert len(store.get_session(s['id'])['turns']) == 7

    # 2,000-word limit with < 8 messages (3 turns = 6 messages > 2,000 words)
    s_long = store.create_session([p2])
    for i in range(3):
        ti = store.begin_turn(s_long['id'], f'Long q{i} ' + ('a ' * 300))
        store.complete_turn(s_long['id'], ti['id'], expected_attempt=ti['attempt'], outcome='answer',
                            result={'claims': [{'text': 'b ' * 500}]})
    word_window = store.bounded_history(s_long['id'], max_messages=8, max_words=5000)
    assert len(word_window) < 6
    assert sum(len(m['content'].split()) for m in word_window) <= 2000
    assert len(store.get_session(s_long['id'])['turns']) == 3

    # Unbounded session listing (> 50 sessions)
    for _ in range(52):
        store.create_session([])
    assert len(store.list_sessions()) >= 54


def test_session_api_endpoints_and_security_boundaries(tmp_path):
    corpus = Corpus(tmp_path, FakeEmbedder())
    p1 = corpus.ingest(pdf_bytes('Paper One'), 'one.pdf')['id']
    p2 = corpus.ingest(pdf_bytes('Paper Two'), 'two.pdf')['id']
    client = TestClient(create_app(corpus), base_url='http://localhost')

    created = client.post('/api/sessions', json={'paper_ids': [p1, p1]})
    assert created.status_code == 200
    sid = created.json()['id']
    assert created.json()['paper_ids'] == [p1] and created.json()['provider'] == 'auto'

    assert any(row['id'] == sid for row in client.get('/api/sessions').json())
    assert client.get(f'/api/sessions/{sid}').status_code == 200
    assert client.get('/api/sessions/unknown').status_code == 404

    patched = client.patch(f'/api/sessions/{sid}', json={'provider': 'gemini'})
    assert patched.status_code == 200 and patched.json()['paper_ids'] == [p1] and patched.json()['provider'] == 'gemini'
    cleared = client.patch(f'/api/sessions/{sid}', json={'paper_ids': []})
    assert cleared.status_code == 200 and cleared.json()['paper_ids'] == []

    assert client.post('/api/sessions', json={'paper_ids': [p2], 'unexpected': 1}).status_code == 422
    assert client.post('/api/sessions', json={'paper_ids': ['missing']}).status_code == 400
    assert client.patch(f'/api/sessions/{sid}', json={'provider': 'groq'}, headers={'Origin': 'https://evil.example'}).status_code == 403
