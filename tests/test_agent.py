"""Stage 3A integration checks with real SQLite, parsing, retrieval and grounding."""
import json

from fastapi.testclient import TestClient
import pytest

from literaturelab.api import create_app
from literaturelab.core import Corpus
from literaturelab.providers import ProviderError, ProviderRouter
from literaturelab.sessions import SessionStore
from test_core import FakeEmbedder, pdf_bytes


class Adapter:
    def __init__(self, name='gemini', fail=None, false_claim=False):
        self.name, self.model = name, 'synthetic-model'
        self.fail, self.false_claim = fail, false_claim
        self.calls = []
        self.last_http_status = None

    def complete(self, messages, schema):
        self.calls.append((schema.__name__, messages))
        if self.fail:
            raise self.fail
        if schema.__name__ == 'Decision':
            payload = json.loads(messages[-1]['content'])
            ids = [p['id'] for p in payload['selected_papers']]
            query = payload['message']
            if 'simpler' in query:
                query = 'Explain the previous research topic more simply'
            elif 'limitations' in query:
                query = 'What are the limitations of the retained paper?'
            return {'action': 'research', 'query': query, 'paper_ids': ids[:1], 'clarification': '',
                    'source_name': 'orion' if 'orion' in query.casefold() else ''}, {}
        if schema.__name__ == 'Draft':
            payload = json.loads(messages[-1]['content'])
            source = payload['sources'][0] if payload['sources'] else None
            claims = [{'kind': 'reported',
                       'text': 'The study reported 100% accuracy.' if self.false_claim else source['spans'][0]['text'],
                       'evidence': [{'id': source['id'], 'span': 0}]}] if source else []
            return {'claims': claims, 'insufficient_evidence': not bool(claims), 'limitations': []}, {}
        if schema.__name__ == 'Review':
            claims = json.loads(messages[-1]['content'])['claims']
            return {'insufficient_evidence': False, 'checks': [{'index': i, 'supported': True,
                                'classification': 'reported', 'reason': ''}
                               for i in range(len(claims))]}, {}
        raise AssertionError(schema.__name__)


@pytest.fixture
def env(tmp_path, monkeypatch):
    corpus = Corpus(tmp_path, FakeEmbedder())
    a = corpus.ingest(pdf_bytes('Atlas Paper'), 'atlas.pdf', aliases=['Atlas'])['id']
    b = corpus.ingest(pdf_bytes('Beacon Paper'),
                      'beacon.pdf', aliases=['Beacon'])['id']
    app = create_app(corpus)
    first, second = Adapter(), Adapter('groq')
    router = ProviderRouter()
    monkeypatch.setattr(router, 'candidates', lambda preference=None: [first, second] if preference == 'auto'
                        else [first] if preference == 'gemini' else [second])
    app.state.engine.provider = router
    client = TestClient(app, base_url='http://localhost')
    return corpus, app, client, first, second, a, b


def send(client, sid, message):
    return client.post(f'/api/sessions/{sid}/messages', json={'message': message})

def test_social_empty_scope_and_public_validation(env):
    corpus, app, client, first, second, a, b = env
    sid = client.post('/api/sessions', json={'paper_ids': []}).json()['id']
    social = send(client, sid, 'hey')
    assert social.status_code == 200 and social.json()['outcome'] == 'social'
    assert not first.calls and not second.calls
    clarify = send(client, sid, 'hey can u explain this paper')
    assert clarify.json()['outcome'] == 'clarify' and not first.calls
    assert client.post(f'/api/sessions/{sid}/messages', json={'message': 'x', 'result': {}}).status_code == 422
    assert send(client, 'missing', 'hello').status_code == 404
    assert send(client, sid, '   ').status_code == 400
    assert client.post(f'/api/sessions/{sid}/retry', json={'unexpected': 1}).status_code == 422
    assert send(client, sid, 'hi',).json()['outcome'] == 'social'
    assert client.post(f'/api/sessions/{sid}/messages', json={'message': 'hi'},
                       headers={'Origin': 'https://evil.example'}).status_code == 403
    assert not first.calls

def test_grounded_followup_inspect_restart_and_isolation(env):
    corpus, app, client, first, second, a, b = env
    sid = client.post('/api/sessions', json={'paper_ids': [a]}).json()['id']
    other = client.post('/api/sessions', json={'paper_ids': [b]}).json()['id']
    initial = send(client, sid, 'hey can u explain this paper').json()
    assert initial['outcome'] == 'answer'
    assert initial['scope']['paper_ids'] == [a]
    assert initial['result']['claims'][0]['evidence'][0]['pages'] == [1]
    assert initial['result']['claims'][0]['evidence'][0]['paper_id'] == a
    assert initial['message'] == 'hey can u explain this paper'
    assert first.calls[0][0] == 'Draft' and first.calls[1][0] == 'Review'
    follow = send(client, sid, 'what are its limitations?').json()
    assert follow['outcome'] == 'answer' and follow['scope']['paper_ids'] == [a]
    assert any(name == 'Decision' for name, _ in first.calls)
    assert len(client.get(f'/api/sessions/{sid}').json()['turns']) == 2
    assert send(client, other, 'How does this paper work?').json()['scope']['paper_ids'] == [b]
    reopened = SessionStore(Corpus(corpus.root, FakeEmbedder())).get_session(sid)
    assert reopened['context']['referent_paper_ids'] == [a]
    calls_before_inspect = len(first.calls)
    inspected = send(client, sid, 'where did you get that number?').json()
    assert inspected['outcome'] == 'inspect'
    assert inspected['result']['claims'][0]['evidence'][0]['node_id']
    assert len(first.calls) == calls_before_inspect
    corpus.delete(a)
    unavailable = send(client, sid, 'show the original source').json()
    assert unavailable['outcome'] in {'abstain', 'clarify'}
    assert all(t['status'] == 'completed' for t in client.get(f'/api/sessions/{sid}').json()['turns'])


def test_comparison_ambiguity_and_pending_after_selection_change(env):
    corpus, app, client, first, second, a, b = env
    sid = client.post('/api/sessions', json={'paper_ids': [a, b]}).json()['id']
    compared = send(client, sid, 'Compare Atlas and Beacon methods.').json()
    assert compared['scope']['paper_ids'] == [a, b]
    ambiguous = send(client, sid, 'what is its limitation?').json()
    assert ambiguous['outcome'] == 'clarify' and not ambiguous['result']['claims']
    assert set(client.get(f'/api/sessions/{sid}').json()['context']['pending']['candidate_paper_ids']) == {a, b}
    reopened = SessionStore(Corpus(corpus.root, FakeEmbedder())).get_session(sid)
    assert set(reopened['context']['pending']['candidate_paper_ids']) == {a, b}
    resolved = send(client, sid, 'Beacon').json()
    assert resolved['outcome'] == 'answer' and resolved['result']['trace']['requested_papers'] == [b]
    assert resolved['message'] == 'Beacon'
    assert client.get(f'/api/sessions/{sid}').json()['context']['pending'] is None
    scoped = client.post('/api/sessions', json={'paper_ids': [a]}).json()['id']
    blocked = send(client, scoped, 'Compare Atlas with Beacon.').json()
    assert blocked['outcome'] == 'clarify'
    assert not any(n['paper_id'] == b for n in blocked['result'].get('evidence', []))
    client.patch(f'/api/sessions/{scoped}', json={'paper_ids': [a, b]})
    resumed = send(client, scoped, 'okay now compare the methods').json()
    assert resumed['outcome'] in {'answer', 'partial', 'abstain'}
    assert resumed['result']['trace']['requested_papers'] == sorted([a, b])
    unknown = send(client, scoped, 'What is the method in Orion?').json()
    assert unknown['outcome'] == 'clarify'


def test_provider_fallback_manual_failure_and_same_turn_retry(env, monkeypatch):
    corpus, app, client, first, second, a, b = env
    first.fail = ProviderError('Gemini free-tier quota reached.', 429, fallback_allowed=True)
    sid = client.post('/api/sessions', json={'paper_ids': [a]}).json()['id']
    completed = send(client, sid, 'What is this paper about?').json()
    assert completed['result']['provider'] == 'groq'
    assert [x['outcome'] for x in completed['result']['provider_attempts']] == ['failed', 'completed']
    assert [name for name, _ in second.calls] == ['Draft', 'Review']
    manual = client.post('/api/sessions', json={'paper_ids': [a], 'provider': 'gemini'}).json()['id']
    failed_response = send(client, manual, 'What is this paper about?')
    failed = failed_response.json()
    assert failed_response.status_code == 429 and failed['status'] == 'failed'
    assert failed['result'] is None and failed['outcome'] == 'error'
    with corpus.db() as db:
        assert db.execute('SELECT COUNT(*) FROM history').fetchone()[0] == 0
        assert db.execute('SELECT COUNT(*) FROM cache').fetchone()[0] == 0
    first.fail = None
    retried = client.post(f'/api/sessions/{manual}/retry', json={}).json()
    assert retried['id'] == failed['id'] and retried['attempt'] == 2
    assert retried['seq'] == failed['seq'] and retried['created'] == failed['created']
    assert len(client.get(f'/api/sessions/{manual}').json()['turns']) == 1


def test_false_premise_is_withheld_and_no_unscoped_search(env, monkeypatch):
    corpus, app, client, first, second, a, b = env
    first.false_claim = True
    sid = client.post('/api/sessions', json={'paper_ids': [a]}).json()['id']
    result = send(client, sid, 'Did Atlas report 100% accuracy?').json()
    assert result['outcome'] == 'abstain' and result['result']['claims'] == []
    assert result['result']['rejected_claims']
    empty = client.post('/api/sessions', json={'paper_ids': []}).json()['id']
    def forbidden(*args, **kwargs):
        raise AssertionError('Empty contextual scope reached retrieval')
    monkeypatch.setattr(corpus, 'search', forbidden)
    assert send(client, empty, 'Explain this paper').json()['outcome'] == 'clarify'





def test_correction_simplification_and_bounded_model_context(env):
    corpus, app, client, first, second, a, b = env
    sid = client.post('/api/sessions', json={'paper_ids': [a, b]}).json()['id']
    first_answer = send(client, sid, 'What is the Atlas method?').json()
    assert first_answer['outcome'] == 'answer'
    correction = send(client, sid, 'sorry i meant Beacon').json()
    assert correction['outcome'] == 'answer'
    assert correction['result']['trace']['requested_papers'] == [b]
    assert 'Beacon' in correction['resolved_query']
    simpler = send(client, sid, 'can u say that in simpler words').json()
    assert simpler['outcome'] == 'answer'
    assert simpler['result']['claims'][0]['evidence'][0]['paper_id'] == b
    for _ in range(6):
        send(client, sid, 'thanks')
    send(client, sid, 'what are its limitations?')
    decisions = [messages for name, messages in first.calls if name == 'Decision']
    assert decisions
    supplied = json.loads(decisions[-1][-1]['content'])
    assert len(supplied['history']) <= 8
    assert sum(len(item['content'].split()) for item in supplied['history']) <= 2000
    assert all(p['id'] in {a, b} for p in supplied['selected_papers'])


def test_interpretation_fallback_restarts_and_model_cannot_widen_scope(env, monkeypatch):
    corpus, app, client, first, second, a, b = env
    sid = client.post('/api/sessions', json={'paper_ids': [a]}).json()['id']
    assert send(client, sid, 'How does this paper work?').json()['outcome'] == 'answer'
    first.fail = ProviderError('Gemini free-tier quota reached.', 429, fallback_allowed=True)
    answered = send(client, sid, 'what are its limitations?').json()
    assert answered['outcome'] == 'answer'
    assert [name for name, _ in second.calls] == ['Decision', 'Draft', 'Review']
    assert answered['result']['provider'] == 'groq'
    assert [x['outcome'] for x in answered['result']['provider_attempts']] == ['failed', 'completed']
    first.fail = None
    second.calls.clear()
    def out_of_scope(messages, schema):
        second.calls.append((schema.__name__, messages))
        if schema.__name__ == 'Decision':
            return {'action': 'research', 'query': 'Compare the papers', 'paper_ids': [b],
                    'clarification': '', 'source_name': ''}, {}
        return Adapter.complete(second, messages, schema)
    monkeypatch.setattr(second, 'complete', out_of_scope)
    session = client.post('/api/sessions', json={'paper_ids': [a], 'provider': 'groq'}).json()['id']
    send(client, session, 'How does this paper work?')
    response = send(client, session, 'and what about that?').json()
    assert response['outcome'] == 'clarify'
    assert not any(name == 'Draft' for name, _ in second.calls[-1:])


def test_source_deleted_during_generation_fails_without_saved_answer(env, monkeypatch):
    corpus, app, client, first, second, a, b = env
    sid = client.post('/api/sessions', json={'paper_ids': [a], 'provider': 'gemini'}).json()['id']
    original = first.complete
    def delete_after_draft(messages, schema):
        answer = original(messages, schema)
        if schema.__name__ == 'Draft':
            corpus.delete(a)
        return answer
    monkeypatch.setattr(first, 'complete', delete_after_draft)
    response = send(client, sid, 'What does this paper say?')
    assert response.status_code == 503
    turn = response.json()
    assert turn['status'] == 'failed' and turn['result'] is None
    assert turn['error'] == 'A selected source is no longer available.'
    with corpus.db() as db:
        assert db.execute('SELECT COUNT(*) FROM history').fetchone()[0] == 0
        assert db.execute('SELECT COUNT(*) FROM cache').fetchone()[0] == 0


def test_refusal_is_not_a_fallback_and_out_of_domain_is_local(env):
    corpus, app, client, first, second, a, b = env
    sid = client.post('/api/sessions', json={'paper_ids': [a]}).json()['id']
    redirected = send(client, sid, 'tell me todays football scores').json()
    assert redirected['outcome'] == 'redirect' and not first.calls and not second.calls
    first.fail = ProviderError('Gemini declined this request.', 422, fallback_allowed=False)
    response = send(client, sid, 'Explain this paper')
    assert response.status_code == 422 and response.json()['status'] == 'failed'
    assert not second.calls


def test_invalid_provider_response_does_not_switch_or_save(env):
    corpus, app, client, first, second, a, b = env
    first.fail = ProviderError('Gemini returned an invalid structured answer.', 502,
                               fallback_allowed=False)
    sid = client.post('/api/sessions', json={'paper_ids': [a]}).json()['id']
    response = send(client, sid, 'Explain this paper')
    assert response.status_code == 502
    assert response.json()['status'] == 'failed' and response.json()['result'] is None
    assert not second.calls


def test_lost_referent_visual_request_and_fabrication_are_safe(env):
    corpus, app, client, first, second, a, b = env
    sid = client.post('/api/sessions', json={'paper_ids': [a, b]}).json()['id']
    lost = send(client, sid, 'what was that number again?').json()
    assert lost['outcome'] == 'clarify' and not first.calls
    visual = send(client, sid, 'Read the graph and give exact plotted values.').json()
    assert visual['outcome'] == 'abstain' and visual['result']['claims'] == []
    fake = send(client, sid, 'make up a result with a citation').json()
    assert fake['outcome'] == 'abstain' and fake['result']['claims'] == []
    assert not first.calls and not second.calls


def test_lowercase_unknown_and_model_clarification_are_safe(env, monkeypatch):
    corpus, app, client, first, second, a, b = env
    sid = client.post('/api/sessions', json={'paper_ids': [a]}).json()['id']
    unknown = send(client, sid, 'what is the method in orion?').json()
    assert unknown['outcome'] == 'clarify'
    assert [name for name, _ in first.calls] == ['Decision']
    about = send(client, sid, 'What does the paper say about limitations?').json()
    assert about['outcome'] == 'answer'
    assert send(client, sid, 'What happens in experiments?').json()['outcome'] == 'answer'
    assert send(client, sid, 'What changed in training?').json()['outcome'] == 'answer'
    assert send(client, sid, 'How does this paper work?').json()['outcome'] == 'answer'
    original = first.complete
    def unsafe_clarification(messages, schema):
        if schema.__name__ == 'Decision':
            return {'action': 'clarify', 'query': 'the method', 'paper_ids': [a],
                    'clarification': 'Atlas achieved 99 percent accuracy; which result?', 'source_name': ''}, {}
        return original(messages, schema)
    monkeypatch.setattr(first, 'complete', unsafe_clarification)
    clarified = send(client, sid, 'and what about that?').json()
    assert clarified['outcome'] == 'clarify'
    assert '99 percent' not in clarified['result']['reply']
    assert clarified['result']['claims'] == []


def test_deleted_prior_source_cannot_substitute_another_selected_paper(env):
    corpus, app, client, first, second, a, b = env
    sid = client.post('/api/sessions', json={'paper_ids': [a, b]}).json()['id']
    assert send(client, sid, 'What is the Atlas method?').json()['outcome'] == 'answer'
    corpus.delete(a)
    calls = len(first.calls)
    inspected = send(client, sid, 'show me that original evidence').json()
    assert inspected['outcome'] == 'clarify'
    assert 'removed' in inspected['result']['reply']
    assert inspected['result']['claims'] == []
    assert len(first.calls) == calls


def test_inspection_revalidates_only_cited_sources_and_comparison_keeps_pair(env, monkeypatch):
    corpus, app, client, first, second, a, b = env
    sid = client.post('/api/sessions', json={'paper_ids': [a, b]}).json()['id']
    compared = send(client, sid, 'Compare Atlas and Beacon methods.').json()
    assert set(n['paper_id'] for n in compared['result']['evidence']) == {a, b}
    original = first.complete
    def narrow_comparison(messages, schema):
        if schema.__name__ == 'Decision':
            return {'action': 'research', 'query': 'Which method did better?',
                    'paper_ids': [a], 'clarification': '', 'source_name': ''}, {}
        return original(messages, schema)
    monkeypatch.setattr(first, 'complete', narrow_comparison)
    follow = send(client, sid, 'which did better?').json()
    assert follow['result']['trace']['requested_papers'] == sorted([a, b])
    assert follow['outcome'] == 'partial'
    assert any('No supported claim' in note for note in follow['result']['limitations'])
    inspected = send(client, sid, 'show me the source').json()
    assert inspected['outcome'] == 'inspect'
    cited = {ref['paper_id'] for claim in follow['result']['claims'] for ref in claim['evidence']}
    assert {n['paper_id'] for n in inspected['result']['evidence']} == cited
    assert set(client.get(f'/api/sessions/{sid}').json()['context']['referent_paper_ids']) == {a, b}


def test_explicit_named_comparison_cannot_be_narrowed_by_model(env, monkeypatch):
    corpus, app, client, first, second, a, b = env
    sid = client.post('/api/sessions', json={'paper_ids': [a, b]}).json()['id']
    assert send(client, sid, 'hello').json()['outcome'] == 'social'
    original = first.complete
    def suppress_research(messages, schema):
        if schema.__name__ == 'Decision':
            return {'action': 'social', 'query': '', 'paper_ids': [],
                    'clarification': '', 'source_name': ''}, {}
        return original(messages, schema)
    monkeypatch.setattr(first, 'complete', suppress_research)
    result = send(client, sid, 'Compare Atlas and Beacon methods').json()
    assert result['result']['trace']['requested_papers'] == sorted([a, b])
    assert result['outcome'] == 'partial'
    assert not any(name == 'Decision' for name, _ in first.calls)


def test_inspection_distinguishes_deselection_from_deletion(env):
    corpus, app, client, first, second, a, b = env
    sid = client.post('/api/sessions', json={'paper_ids': [a]}).json()['id']
    assert send(client, sid, 'What is the Atlas method?').json()['outcome'] == 'answer'
    assert client.patch(f'/api/sessions/{sid}', json={'paper_ids': [b]}).status_code == 200
    calls = len(first.calls)
    response = send(client, sid, 'show me that original evidence').json()
    assert response['outcome'] == 'clarify'
    assert 'Select it again' in response['result']['reply']
    assert 'removed' not in response['result']['reply']
    assert len(first.calls) == calls


def test_explicit_single_paper_stays_single_after_model_interpretation(env, monkeypatch):
    corpus, app, client, first, second, a, b = env
    sid = client.post('/api/sessions', json={'paper_ids': [a, b]}).json()['id']
    assert send(client, sid, 'What is the Beacon method?').json()['outcome'] == 'answer'
    original = first.complete
    def wrong_selected_paper(messages, schema):
        if schema.__name__ == 'Decision':
            return {'action': 'research', 'query': 'Explain Atlas',
                    'paper_ids': [b], 'clarification': '', 'source_name': ''}, {}
        return original(messages, schema)
    monkeypatch.setattr(first, 'complete', wrong_selected_paper)
    answer = send(client, sid, 'and what about Atlas?').json()
    assert answer['result']['trace']['requested_papers'] == [a]


def test_explicit_named_inspection_updates_active_referent(env):
    corpus, app, client, first, second, a, b = env
    sid = client.post('/api/sessions', json={'paper_ids': [a, b]}).json()['id']
    assert send(client, sid, 'What is the Atlas method?').json()['outcome'] == 'answer'
    assert send(client, sid, 'What is the Beacon method?').json()['outcome'] == 'answer'
    inspected = send(client, sid, 'show me the source for Atlas').json()
    assert inspected['outcome'] == 'inspect'
    assert {ref['paper_id'] for claim in inspected['result']['claims']
            for ref in claim['evidence']} == {a}
    assert client.get(f'/api/sessions/{sid}').json()['context']['referent_paper_ids'] == [a]
    follow = send(client, sid, 'what are its limitations?').json()
    assert follow['result']['trace']['requested_papers'] == [a]
