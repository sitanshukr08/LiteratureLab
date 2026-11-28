from fastapi.testclient import TestClient
import pytest

from literaturelab.api import create_app
from literaturelab.core import Corpus, InputError
from literaturelab.sessions import SessionNotFoundError, SessionStore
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
    store.complete_turn(s['id'], t1['id'], outcome='answer', result={'claims': [{'text': 'Fact 1.', 'evidence': [{'paper_id': p1['id'], 'pages': [1], 'quote': 'Recursive retrieval'}]}]})
    t2 = store.begin_turn(s['id'], 'Follow up?')
    store.complete_turn(s['id'], t2['id'], outcome='answer', result={'claims': [{'text': 'Fact 2.', 'evidence': []}]})

    # Reopen via new Corpus and SessionStore instances
    reopened_corpus = Corpus(tmp_path, FakeEmbedder())
    reopened_store = SessionStore(reopened_corpus)
    loaded = reopened_store.get_session(s['id'])
    assert [t['message'] for t in loaded['turns']] == ['First question?', 'Follow up?']
    assert [t['seq'] for t in loaded['turns']] == [1, 2]
    assert len(reopened_corpus.papers()) == 1
    with reopened_corpus.db() as db:
        assert db.execute('SELECT COUNT(*) FROM history').fetchone()[0] == 1
        assert db.execute('SELECT COUNT(*) FROM cache').fetchone()[0] == 1


def test_session_isolation_and_scope_validation(env):
    corpus, store, p1, p2 = env
    s1 = store.create_session([p1])
    s2 = store.create_session([p2])
    t1 = store.begin_turn(s1['id'], 'Question for one')
    store.complete_turn(s1['id'], t1['id'], outcome='answer', context={'referent_paper_ids': [p1], 'pending': 'clarify'})
    with pytest.raises(InputError):
        store.complete_turn(s2['id'], t1['id'], outcome='answer')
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


def test_turn_lifecycle_retry_and_restart_recovery(env):
    corpus, store, p1, _ = env
    s = store.create_session([p1])
    t1 = store.begin_turn(s['id'], 'Initial question')
    with pytest.raises(InputError):
        store.begin_turn(s['id'], 'Concurrent turn')
    store.fail_turn(s['id'], t1['id'], 'Quota reached')
    loaded = store.get_session(s['id'])
    assert loaded['turns'][0]['status'] == 'failed' and loaded['turns'][0]['result'] is None

    retried = store.retry_last_turn(s['id'])
    assert retried['id'] == t1['id'] and retried['attempt'] == 2 and retried['message'] == 'Initial question'
    with pytest.raises(InputError):
        store.complete_turn(s['id'], t1['id'], outcome='answer', expected_attempt=1)
    store.complete_turn(s['id'], t1['id'], outcome='answer', result={'claims': []}, expected_attempt=2)
    with pytest.raises(InputError):
        store.retry_last_turn(s['id'])

    # Simulate crash during processing, then restart
    t2 = store.begin_turn(s['id'], 'Interrupted question')
    restarted = SessionStore(corpus)
    after = restarted.get_session(s['id'])
    assert after['turns'][-1]['id'] == t2['id'] and after['turns'][-1]['status'] == 'failed'


def test_deleted_source_availability_and_bounded_history(env):
    corpus, store, p1, p2 = env
    s = store.create_session([p1, p2])
    t1 = store.begin_turn(s['id'], 'Cite paper one')
    store.complete_turn(s['id'], t1['id'], outcome='answer', result={
        'claims': [{'text': 'Supported claim.', 'evidence': [{'paper_id': p1, 'pages': [1], 'quote': 'text'}]}]
    })
    corpus.delete(p1)
    loaded = store.get_session(s['id'])
    assert loaded['paper_ids'] == [p1, p2]
    assert loaded['available_paper_ids'] == [p2]
    assert loaded['unavailable_paper_ids'] == [p1]
    assert loaded['turns'][0]['result']['claims'][0]['evidence'][0]['source_available'] is False

    # Bounded history: 8-message and 2,000-word caps without deleting stored turns
    for i in range(6):
        ti = store.begin_turn(s['id'], f'Question {i} ' + ('word ' * 180))
        store.complete_turn(s['id'], ti['id'], outcome='answer', result={'claims': [{'text': 'Answer ' + ('term ' * 180)}]})
    window = store.bounded_history(s['id'])
    assert len(window) <= 8
    assert sum(len(m['content'].split()) for m in window) <= 2000
    assert len(store.get_session(s['id'])['turns']) == 7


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
