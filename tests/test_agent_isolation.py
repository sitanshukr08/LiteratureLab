"""Paper-specific context filtering and restart checks for Stage 3A."""
import json

from fastapi.testclient import TestClient

from literaturelab.api import create_app
from literaturelab.core import Corpus
from test_agent import env, send  # reuse the synthetic PDF/provider integration fixture
from test_core import FakeEmbedder


def test_model_history_excludes_other_paper_scientific_answer(env):
    corpus, app, client, first, second, a, b = env
    sid = client.post('/api/sessions', json={'paper_ids': [a, b]}).json()['id']
    assert send(client, sid, 'What is the Atlas method?').json()['outcome'] == 'answer'
    assert send(client, sid, 'What is the Beacon method?').json()['outcome'] == 'answer'
    answer = send(client, sid, 'and could you elaborate on Atlas?').json()
    assert answer['result']['trace']['requested_papers'] == [a]
    decisions = [messages for name, messages in first.calls if name == 'Decision']
    assert decisions
    prompt = json.loads(decisions[-1][-1]['content'])
    assert all('Beacon method' not in item['content'] for item in prompt['history'])
    assert len(prompt['history']) <= 8
    assert sum(len(item['content'].split()) for item in prompt['history']) <= 2000
    assert {ref['paper_id'] for claim in answer['result']['claims']
            for ref in claim['evidence']} == {a}


def test_identical_wording_and_selection_change_stay_isolated_after_restart(env):
    corpus, app, client, first, second, a, b = env
    sa = client.post('/api/sessions', json={'paper_ids': [a]}).json()['id']
    sb = client.post('/api/sessions', json={'paper_ids': [b]}).json()['id']
    for sid, paper in ((sa, a), (sb, b)):
        result = send(client, sid, 'What is the method?').json()
        assert result['result']['trace']['requested_papers'] == [paper]
        assert {ref['paper_id'] for claim in result['result']['claims']
                for ref in claim['evidence']} == {paper}
    switched = client.patch(f'/api/sessions/{sb}', json={'paper_ids': [a]}).json()
    assert switched['context']['referent_paper_ids'] == []
    reopened = create_app(Corpus(corpus.root, FakeEmbedder()))
    reopened.state.engine.provider = app.state.engine.provider
    client_after = TestClient(reopened, base_url='http://localhost')
    follow = send(client_after, sb, 'What is the method?').json()
    assert follow['result']['trace']['requested_papers'] == [a]
    assert {ref['paper_id'] for claim in follow['result']['claims']
            for ref in claim['evidence']} == {a}


def test_pending_candidates_revalidate_on_selection_change(env):
    corpus, app, client, first, second, a, b = env
    sid = client.post('/api/sessions', json={'paper_ids': [a, b]}).json()['id']
    send(client, sid, 'Compare Atlas and Beacon methods')
    pending = send(client, sid, 'what is its limitation?').json()
    assert pending['outcome'] == 'clarify'
    updated = client.patch(f'/api/sessions/{sid}', json={'paper_ids': [a]}).json()
    assert updated['context']['referent_paper_ids'] == [a]
    assert updated['context']['pending']['candidate_paper_ids'] == [a]
    resolved = send(client, sid, 'Atlas').json()
    assert resolved['result']['trace']['requested_papers'] == [a]
