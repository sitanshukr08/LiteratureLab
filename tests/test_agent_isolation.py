"""Paper-specific context filtering and restart checks for Stage 3A."""
import json

import pytest

from fastapi.testclient import TestClient

from literaturelab.api import create_app
from literaturelab.core import Corpus
from test_agent import env, send  # reuse the synthetic PDF/provider integration fixture
from test_core import FakeEmbedder, pdf_bytes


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


def test_old_matching_paper_cannot_reenter_bounded_model_history(env):
    corpus, app, client, first, second, a, b = env
    sid = client.post('/api/sessions', json={'paper_ids': [a, b]}).json()['id']
    assert send(client, sid, 'What is the Atlas method?').json()['outcome'] == 'answer'
    for _ in range(4):
        assert send(client, sid, 'What is the Beacon method?').json()['outcome'] == 'answer'
    assert send(client, sid, 'hi').json()['outcome'] == 'social'
    result = send(client, sid, 'and elaborate on Atlas').json()
    assert result['result']['trace']['requested_papers'] == [a]
    prompt = json.loads([messages for name, messages in first.calls if name == 'Decision'][-1][-1]['content'])
    assert all('Atlas method' not in item['content'] for item in prompt['history'])
    assert all('Beacon method' not in item['content'] for item in prompt['history'])


def test_comparison_history_excludes_unrelated_selected_paper(env):
    corpus, app, client, first, second, a, b = env
    c = corpus.ingest(pdf_bytes('Cedar Paper'), 'cedar.pdf', aliases=['Cedar'])['id']
    sid = client.post('/api/sessions', json={'paper_ids': [a, b, c]}).json()['id']
    assert send(client, sid, 'What is the Cedar method?').json()['outcome'] == 'answer'
    assert send(client, sid, 'Compare Atlas and Beacon methods').json()['outcome'] in {'answer', 'partial'}
    result = send(client, sid, 'compare their limitations').json()
    assert set(result['result']['trace']['requested_papers']) == {a, b}
    prompt = json.loads([messages for name, messages in first.calls if name == 'Decision'][-1][-1]['content'])
    assert all('Cedar method' not in item['content'] for item in prompt['history'])
    assert any('Atlas and Beacon' in item['content'] for item in prompt['history'])


def test_query_carry_rejects_deselected_previous_paper(env):
    corpus, app, client, first, second, a, b = env
    sid = client.post('/api/sessions', json={'paper_ids': [b]}).json()['id']
    assert send(client, sid, 'What is the Beacon method?').json()['outcome'] == 'answer'
    client.patch(f'/api/sessions/{sid}', json={'paper_ids': [a]})
    calls_before = len(first.calls)
    follow = send(client, sid, 'what about Atlas?').json()
    assert follow['outcome'] == 'clarify'
    assert not follow['resolved_query']
    assert 'Atlas' in follow['result']['reply']
    assert len(first.calls) == calls_before


def test_query_carry_retargets_compatible_previous_paper(env):
    corpus, app, client, first, second, a, b = env
    sid = client.post('/api/sessions', json={'paper_ids': [a, b]}).json()['id']
    assert send(client, sid, 'What is the Beacon method?').json()['outcome'] == 'answer'
    follow = send(client, sid, 'what about Atlas?').json()
    assert follow['result']['trace']['requested_papers'] == [a]
    assert 'Atlas' in follow['resolved_query']
    assert 'Beacon' not in follow['resolved_query']


def test_query_carry_does_not_rewrite_a_comparison_into_one_paper(env):
    corpus, app, client, first, second, a, b = env
    sid = client.post('/api/sessions', json={'paper_ids': [a, b]}).json()['id']
    assert send(client, sid, 'Compare Atlas and Beacon methods').json()['outcome'] in {'answer', 'partial'}
    calls_before = len(first.calls)
    follow = send(client, sid, 'what about Atlas?').json()
    assert follow['outcome'] == 'clarify'
    assert follow['resolved_query'] is None
    assert 'Atlas' in follow['result']['reply']
    assert len(first.calls) == calls_before


def test_topical_in_phrases_are_not_unknown_paper_references(env):
    corpus, app, client, first, second, a, b = env
    sid = client.post('/api/sessions', json={'paper_ids': [a]}).json()['id']
    for question in ('What accuracy in experiments?',
                     'What is the accuracy in different datasets?'):
        turn = send(client, sid, question).json()
        assert turn['outcome'] in {'answer', 'partial', 'abstain'}
        assert turn['result']['trace']['requested_papers'] == [a]
    unknown = send(client, sid, 'What is the method in Orion Paper?').json()
    assert unknown['outcome'] == 'clarify'


def test_dataset_name_is_not_treated_as_an_unselected_paper(env):
    corpus, app, client, first, second, a, b = env
    sid = client.post('/api/sessions', json={'paper_ids': [a]}).json()['id']
    for question in ('What is the method in training?', 'What was the accuracy in LabQA?'):
        turn = send(client, sid, question).json()
        assert turn['outcome'] in {'answer', 'partial', 'abstain'}
        assert turn['result']['trace']['requested_papers'] == [a]


def test_shared_selected_alias_requires_clarification_before_retrieval(env):
    corpus, app, client, first, second, a, b = env
    c = corpus.ingest(pdf_bytes('Cedar Paper'), 'cedar.pdf', aliases=['Atlas'])['id']
    sid = client.post('/api/sessions', json={'paper_ids': [a, c]}).json()['id']
    turn = send(client, sid, 'What is the Atlas method?').json()
    assert turn['outcome'] == 'clarify'
    assert 'Atlas Paper' in turn['result']['reply']
    assert 'Cedar Paper' in turn['result']['reply']
    assert not first.calls and not second.calls


def test_shared_alias_with_unselected_paper_keeps_selected_source(env):
    corpus, app, client, first, second, a, b = env
    corpus.ingest(pdf_bytes('Cedar Paper'), 'cedar.pdf', aliases=['Atlas'])
    sid = client.post('/api/sessions', json={'paper_ids': [a]}).json()['id']
    turn = send(client, sid, 'What is the Atlas method?').json()
    assert turn['outcome'] in {'answer', 'partial', 'abstain'}
    assert turn['result']['trace']['requested_papers'] == [a]


def test_shared_unselected_alias_does_not_poison_pending_selection(env):
    corpus, app, client, first, second, a, b = env
    c = corpus.ingest(pdf_bytes('Cedar Paper'), 'cedar.pdf', aliases=['Atlas'])['id']
    sid = client.post('/api/sessions', json={'paper_ids': [a]}).json()['id']
    pending = send(client, sid, 'Compare Atlas and Beacon methods').json()
    assert pending['outcome'] == 'clarify'
    assert set(client.get(f'/api/sessions/{sid}').json()['context']['pending']['candidate_paper_ids']) == {a, b}
    client.patch(f'/api/sessions/{sid}', json={'paper_ids': [a, b]})
    resumed = send(client, sid, 'okay now compare methods').json()
    assert set(resumed['result']['trace']['requested_papers']) == {a, b}
    assert c not in resumed['scope']['paper_ids']


def test_pending_tasks_respect_current_intent_and_required_sources(env):
    corpus, app, client, first, second, a, b = env
    c = corpus.ingest(pdf_bytes('Cedar Paper'), 'cedar.pdf', aliases=['Cedar'])['id']
    sid = client.post('/api/sessions', json={'paper_ids': [a]}).json()['id']
    send(client, sid, 'Compare Atlas and Beacon methods')
    assert send(client, sid, 'Atlas').json()['outcome'] == 'clarify'
    client.patch(f'/api/sessions/{sid}', json={'paper_ids': [a, b, c]})
    assert send(client, sid, 'Beacon').json()['outcome'] == 'clarify'
    cedar = send(client, sid, 'okay now explain Cedar').json()
    assert cedar['result']['trace']['requested_papers'] == [c]
    send(client, sid, 'Compare Atlas and Beacon methods')
    assert send(client, sid, 'what is its limitation?').json()['outcome'] == 'clarify'
    assert send(client, sid, 'okay').json()['outcome'] == 'social'
    session = client.get(f'/api/sessions/{sid}').json()
    assert session['context']['pending']['reason'] == 'paper'
    assert send(client, sid, 'Atlas').json()['result']['trace']['requested_papers'] == [a]


def test_abstention_switches_referent_before_anaphoric_followup(env):
    corpus, app, client, first, second, a, b = env
    sid = client.post('/api/sessions', json={'paper_ids': [a, b]}).json()['id']
    send(client, sid, 'Explain Beacon method')
    first.false_claim = True
    assert send(client, sid, 'Explain Atlas method').json()['outcome'] == 'abstain'
    assert client.get(f'/api/sessions/{sid}').json()['context']['referent_paper_ids'] == [a]
    first.false_claim = False
    result = send(client, sid, 'what are its limitations?').json()
    assert result['result']['trace']['requested_papers'] == [a]
    assert {r['paper_id'] for c in result['result']['claims'] for r in c['evidence']} == {a}


def test_deleted_referent_does_not_substitute_remaining_paper(env):
    corpus, app, client, first, second, a, b = env
    sid = client.post('/api/sessions', json={'paper_ids': [a, b]}).json()['id']
    send(client, sid, 'Explain Atlas method')
    corpus.delete(a)
    calls = len(first.calls)
    assert send(client, sid, 'what are its limitations?').json()['outcome'] == 'clarify'
    assert len(first.calls) == calls
    assert client.get(f'/api/sessions/{sid}').json()['context']['referent_paper_ids'] == []
    result = send(client, sid, 'Explain Beacon method').json()
    assert result['result']['trace']['requested_papers'] == [b]
    assert {r['paper_id'] for c in result['result']['claims'] for r in c['evidence']} == {b}


def test_pending_selection_keeps_deleted_required_participant(env):
    corpus, app, client, first, second, a, b = env
    sid = client.post('/api/sessions', json={'paper_ids': [a]}).json()['id']
    send(client, sid, 'Compare Atlas and Beacon methods')
    corpus.delete(b)
    assert send(client, sid, 'okay now compare methods').json()['outcome'] == 'clarify'
    assert set(client.get(f'/api/sessions/{sid}').json()['context']['pending']['candidate_paper_ids']) == {a, b}


@pytest.mark.parametrize('reply', ['Beacon', 'okay now explain Cedar', 'okay'])
def test_pending_lead_cases_independently(env, reply):
    corpus, app, client, first, second, a, b = env
    c = corpus.ingest(pdf_bytes('Cedar Paper'), 'cedar.pdf', aliases=['Cedar'])['id']
    sid = client.post('/api/sessions', json={'paper_ids': [a]}).json()['id']
    send(client, sid, 'Compare Atlas and Beacon methods')
    client.patch(f'/api/sessions/{sid}', json={'paper_ids': [a, b, c]})
    if reply == 'okay':
        send(client, sid, 'Compare Atlas and Beacon methods')
        send(client, sid, 'what is its limitation?')
    turn = send(client, sid, reply).json()
    if reply == 'Beacon':
        assert turn['outcome'] == 'clarify'
    elif reply == 'okay':
        assert turn['outcome'] == 'social'
        assert client.get(f'/api/sessions/{sid}').json()['context']['pending']['reason'] == 'paper'
    else:
        assert turn['result']['trace']['requested_papers'] == [c]


@pytest.mark.parametrize('comparison,acknowledgements', [(False, 4), (True, 0), (False, -1)])
def test_deleted_referent_survives_acknowledgements_and_comparison(env, comparison, acknowledgements):
    corpus, app, client, first, second, a, b = env
    sid = client.post('/api/sessions', json={'paper_ids': [a, b]}).json()['id']
    send(client, sid, 'Compare Atlas and Beacon methods' if comparison else 'Explain Atlas method')
    corpus.delete(a)
    if acknowledgements == -1:
        assert send(client, sid, 'tell me a joke').json()['outcome'] == 'redirect'
    for _ in range(acknowledgements):
        send(client, sid, 'okay')
    calls = len(first.calls)
    turn = send(client, sid, 'compare their limitations' if comparison else 'what are its limitations?').json()
    assert turn['outcome'] == 'clarify'
    assert len(first.calls) == calls


def test_deliberate_selection_change_clears_unavailable_pending(env):
    corpus, app, client, first, second, a, b = env
    sid = client.post('/api/sessions', json={'paper_ids': [a, b]}).json()['id']
    send(client, sid, 'Explain Atlas method')
    corpus.delete(a)
    assert send(client, sid, 'what are its limitations?').json()['outcome'] == 'clarify'
    updated = client.patch(f'/api/sessions/{sid}', json={'paper_ids': [b]}).json()
    assert updated['context']['pending'] is None
    result = send(client, sid, 'what are its limitations?').json()
    assert result['result']['trace']['requested_papers'] == [b]


@pytest.mark.parametrize('question', ['what are the limitations of this paper?', 'explain this paper',
                                      'Explain more simply', 'What about the limitations?'])
def test_deleted_source_requires_new_valid_target(env, question):
    corpus, app, client, first, second, a, b = env
    sid = client.post('/api/sessions', json={'paper_ids': [a, b]}).json()['id']
    send(client, sid, 'Explain Atlas method')
    corpus.delete(a)
    calls = len(first.calls)
    assert send(client, sid, question).json()['outcome'] == 'clarify'
    assert len(first.calls) == calls
    explicit = send(client, sid, 'Explain Beacon method').json()
    assert explicit['result']['trace']['requested_papers'] == [b]


def test_restored_marker_acknowledgement_is_not_research(env):
    corpus, app, client, first, second, a, b = env
    original = (corpus.root / 'pdfs' / f'{a}.pdf').read_bytes()
    sid = client.post('/api/sessions', json={'paper_ids': [a, b]}).json()['id']
    send(client, sid, 'Explain Atlas method')
    corpus.delete(a)
    assert send(client, sid, 'what are its limitations?').json()['outcome'] == 'clarify'
    assert corpus.ingest(original, 'atlas.pdf', aliases=['Atlas'])['id'] == a
    calls = len(first.calls)
    ack = send(client, sid, 'okay').json()
    assert ack['outcome'] == 'social' and ack['resolved_query'] is None
    assert len(first.calls) == calls
    follow = send(client, sid, 'what are the limitations of this paper?').json()
    assert follow['result']['trace']['requested_papers'] == [a]
    assert follow['resolved_query'].strip()
    assert {r['paper_id'] for c in follow['result']['claims'] for r in c['evidence']} == {a}


def test_unavailable_reference_blocks_unscoped_inspection(env, monkeypatch):
    corpus, app, client, first, second, a, b = env
    sid = client.post('/api/sessions', json={'paper_ids': [a, b]}).json()['id']
    send(client, sid, 'Explain Beacon method')
    send(client, sid, 'Explain Atlas method')
    corpus.delete(a)
    # An explicit unavailable marker must gate inspection before an older answer is chosen.
    assert send(client, sid, 'what are its limitations?').json()['outcome'] == 'clarify'
    calls = len(first.calls)
    inspected = []
    original_inspect = app.state.agent._inspect
    def observe_inspection(*args):
        inspected.append(args)
        return original_inspect(*args)
    monkeypatch.setattr(app.state.agent, '_inspect', observe_inspection)
    turn = send(client, sid, 'show the original source').json()
    assert turn['outcome'] == 'clarify'
    assert not inspected and len(first.calls) == calls


def test_unknown_source_cannot_erase_unavailable_intended_reference(env):
    corpus, app, client, first, second, a, b = env
    sid = client.post('/api/sessions', json={'paper_ids': [a, b]}).json()['id']
    send(client, sid, 'Explain Atlas method')
    corpus.delete(a)
    calls = len(first.calls)
    assert send(client, sid, 'Explain Orion paper').json()['outcome'] == 'clarify'
    assert send(client, sid, 'What about the limitations?').json()['outcome'] == 'clarify'
    assert len(first.calls) == calls


def test_ambiguous_alias_is_not_a_valid_replacement_for_unavailable_source(env):
    corpus, app, client, first, second, a, b = env
    c = corpus.ingest(pdf_bytes('Cedar Paper'), 'cedar.pdf', aliases=['Shared'])['id']
    d = corpus.ingest(pdf_bytes('Delta Paper'), 'delta.pdf', aliases=['Shared'])['id']
    sid = client.post('/api/sessions', json={'paper_ids': [a, b, c, d]}).json()['id']
    send(client, sid, 'Explain Atlas method')
    corpus.delete(a)
    calls = len(first.calls)
    assert send(client, sid, 'Explain Shared method').json()['outcome'] == 'clarify'
    assert send(client, sid, 'What about the limitations?').json()['outcome'] == 'clarify'
    assert len(first.calls) == calls


def test_empty_scope_does_not_erase_unavailable_identity_before_partial_restore(env):
    corpus, app, client, first, second, a, b = env
    original_b = (corpus.root / 'pdfs' / f'{b}.pdf').read_bytes()
    sid = client.post('/api/sessions', json={'paper_ids': [a, b]}).json()['id']
    send(client, sid, 'Explain Atlas method')
    corpus.delete(a)
    corpus.delete(b)
    assert send(client, sid, 'Explain more simply').json()['outcome'] == 'clarify'
    corpus.ingest(original_b, 'beacon.pdf', aliases=['Beacon'])
    calls = len(first.calls)
    assert send(client, sid, 'What limitations?').json()['outcome'] == 'clarify'
    assert len(first.calls) == calls
