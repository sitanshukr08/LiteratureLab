"""Structured reasoning boundaries: real session/retrieval, mocked providers only."""
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from literaturelab.context import Decision
from literaturelab.providers import Gemini, Groq, ProviderError
from literaturelab.synthesis import Draft, Review, validate_claims
from test_agent import env, send


@pytest.mark.parametrize('message', [
    "Rather than discuss the limitations, explain Atlas's reported accuracy.",
    'Instead, what accuracy did Atlas report?',
    'Sorry, explain Atlas accuracy rather than repeat the limitations.',
    'Explain Beacon accuracy instead of its limitations.',
])
def test_substantive_current_task_wins_over_contrast_words(env, message):
    corpus, app, client, first, second, a, b = env
    sid = client.post('/api/sessions', json={'paper_ids': [a, b]}).json()['id']
    send(client, sid, 'What are Atlas limitations?')
    response = send(client, sid, message)
    assert response.status_code == 200
    turn = response.json()
    assert turn['resolved_query'] == message
    payload = json.loads([m for name, m in first.calls if name == 'Draft'][-1][-1]['content'])
    assert payload['task']['original_message'] == message
    assert payload['task']['request'] == message
    target = b if 'Beacon' in message else a
    assert turn['result']['trace']['requested_papers'] == [target]
    assert {r['paper_id'] for c in turn['result']['claims'] for r in c['evidence']} == {target}


@pytest.mark.parametrize('message', ['Sorry, I meant Beacon.', 'what about Beacon please'])
def test_complete_reference_substitution_keeps_the_prior_task(env, message):
    corpus, app, client, first, second, a, b = env
    sid = client.post('/api/sessions', json={'paper_ids': [a, b]}).json()['id']
    original = 'Explain Atlas evidence budget and why its limit matters.'
    send(client, sid, original)
    turn = send(client, sid, message).json()
    assert turn['outcome'] == 'answer'
    assert turn['result']['trace']['requested_papers'] == [b]
    payload = json.loads([m for name, m in first.calls if name == 'Draft'][-1][-1]['content'])
    assert 'evidence budget and why its limit matters' in payload['task']['request']
    assert 'Beacon' in payload['task']['request']
    assert 'Atlas' not in payload['task']['request']


def test_reference_substitution_preserves_semantics_beyond_retrieval_keywords(env, monkeypatch):
    corpus, app, client, first, second, a, b = env
    sid = client.post('/api/sessions', json={'paper_ids': [a, b]}).json()['id']
    send(client, sid, 'Explain Atlas method')
    original_complete = first.complete
    request = 'Would you assess that design and recommend a test?'
    def complete(messages, schema):
        if schema.__name__ == 'Decision':
            first.calls.append(('Decision', messages))
            return {'action': 'research', 'query': 'Atlas method', 'paper_ids': [a],
                    'clarification': '', 'source_name': ''}, {}
        return original_complete(messages, schema)
    monkeypatch.setattr(first, 'complete', complete)
    assert send(client, sid, request).json()['outcome'] == 'answer'
    turn = send(client, sid, 'Sorry, I meant Beacon.').json()
    assert turn['outcome'] == 'answer'
    assert turn['result']['trace']['requested_papers'] == [b]
    payload = json.loads([m for name, m in first.calls if name == 'Draft'][-1][-1]['content'])
    carried = payload['task']['request'].lower()
    assert 'assess' in carried and 'recommend a test' in carried
    assert 'beacon' in (carried + ' ' + payload['task']['resolved_question']).lower()


def assert_closed_required_objects(schema):
    if isinstance(schema, dict):
        if schema.get('type') == 'object':
            assert schema.get('additionalProperties') is False
            assert set(schema.get('required', [])) == set(schema.get('properties', {}))
        for value in schema.values():
            assert_closed_required_objects(value)
    elif isinstance(schema, list):
        for value in schema:
            assert_closed_required_objects(value)


@pytest.mark.parametrize('adapter_type', [Gemini, Groq])
@pytest.mark.parametrize('model', [Decision, Draft, Review])
def test_actual_adapter_payload_has_closed_required_schema(monkeypatch, tmp_path, adapter_type, model):
    adapter = adapter_type()
    adapter.key = 'gsk_synthetic_only' if adapter_type is Groq else 'AQ.synthetic-only'
    monkeypatch.setattr('literaturelab.providers.tempfile.tempdir', str(tmp_path))
    answer = ({'action': 'social', 'query': '', 'paper_ids': [], 'clarification': '', 'source_name': ''}
              if model is Decision else {'claims': [], 'insufficient_evidence': True, 'limitations': []}
              if model is Draft else {'checks': [], 'insufficient_evidence': True})
    payloads = []
    def transport(args, **kwargs):
        body = Path(args[args.index('--data-binary') + 1][1:])
        payload = json.loads(body.read_text(encoding='utf-8'))
        payloads.append(payload)
        if adapter_type is Groq:
            schema = payload['response_format']['json_schema']['schema']
            assert payload['response_format']['json_schema']['strict'] is True
            response = {'choices': [{'finish_reason': 'stop', 'message': {'content': json.dumps(answer)}}]}
        else:
            schema = payload['generationConfig']['responseJsonSchema']
            response = {'candidates': [{'finishReason': 'STOP', 'content': {'parts': [{'text': json.dumps(answer)}]}}]}
        assert_closed_required_objects(schema)
        return SimpleNamespace(returncode=0, stdout=json.dumps(response) + '\n200')
    monkeypatch.setattr('literaturelab.providers.subprocess.run', transport)
    output, _ = adapter.complete([{'role': 'user', 'content': 'Synthetic schema check.'}], model)
    assert output == answer and len(payloads) == 1


def test_false_premise_contract_uses_documented_value_without_numeric_exemption(env):
    corpus, app, client, first, second, a, b = env
    sid = client.post('/api/sessions', json={'paper_ids': [a]}).json()['id']
    send(client, sid, 'Atlas got 99 percent right?')
    generation = next(m for name, m in first.calls if name == 'Draft')
    prompt = generation[0]['content'].lower()
    assert 'unsupported' in prompt and 'documented' in prompt
    assert any(x in prompt for x in ('do not repeat', 'never repeat', 'without repeating')) and 'number' in prompt
    evidence = [{'citation_id': 'E1', 'id': 'source', 'paper_id': a, 'title': 'Atlas',
                 'section': 'Results', 'pages': [1], 'text': 'The study reported 73 percent accuracy.'}]
    refs = [{'id': 'E1', 'quote': evidence[0]['text']}]
    good, _ = validate_claims([{'kind': 'reported', 'text': 'The study reported 73 percent accuracy.', 'evidence': refs}], evidence)
    bad, rejected = validate_claims([{'kind': 'inference', 'text': 'It did not achieve 99 percent; it reported 73 percent.', 'evidence': refs}], evidence)
    assert good and not bad and rejected


PLAN = {'operation': 'measure', 'measurement': 'retrieval_latency', 'components': [],
        'settings': [{'parameter': 'question_count', 'unit': 'questions', 'values': [1000]}]}
BASIS = 'Spruce combines semantic ranking with keyword search.'
SOURCE = {'citation_id': 'E1', 'id': 'spruce-source', 'paper_id': 'spruce', 'title': 'Spruce Study',
          'section': 'Method', 'pages': [1], 'text': BASIS}


def proposal_claim(plan=None, basis=BASIS):
    import copy
    return {'kind': 'proposal', 'text': basis, 'evidence': [{'id': 'E1', 'quote': BASIS}],
            'proposal': copy.deepcopy(PLAN if plan is None else plan)}


def install_proposal_adapter(monkeypatch, adapter, plan, *, classification='proposal', verdict='one'):
    import copy
    original = adapter.complete
    def complete(messages, schema):
        if schema.__name__ == 'Draft':
            adapter.calls.append(('Draft', messages))
            payload = json.loads(messages[-1]['content'])
            source, span = next((s, i) for s in payload['sources'] for i, q in enumerate(s['spans'])
                                if 'Spruce combines' in q['text'])
            return {'claims': [{'kind': 'proposal', 'text': source['spans'][span]['text'],
                                'proposal': copy.deepcopy(plan), 'evidence': [{'id': source['id'], 'span': span}]}],
                    'insufficient_evidence': False, 'limitations': []}, {}
        if schema.__name__ == 'Review':
            adapter.calls.append(('Review', messages))
            check = {'index': 0, 'supported': True, 'classification': classification,
                     'reason': 'Synthetic review: the plan investigates the cited method without asserting a result.'}
            return {'checks': [] if verdict == 'missing' else [check, check] if verdict == 'duplicate' else [check],
                    'insufficient_evidence': False}, {}
        return original(messages, schema)
    monkeypatch.setattr(adapter, 'complete', complete)


@pytest.mark.parametrize('operation,components,settings', [
    ('measure', [], [{'parameter': 'question_count', 'unit': 'questions', 'values': [1000]}]),
    ('compare', [], [{'parameter': 'evidence_words', 'unit': 'words', 'values': [300, 600]}]),
    ('ablate', ['semantic', 'keyword'], [{'parameter': 'question_count', 'unit': 'questions', 'values': [1000]}]),
])
def test_canonical_plans_survive_real_session_restart_and_inspection(env, monkeypatch, operation, components, settings):
    from fastapi.testclient import TestClient
    from literaturelab.api import create_app
    from literaturelab.core import Corpus
    from test_core import FakeEmbedder, pdf_bytes
    corpus, app, client, first, second, a, b = env
    raw = pdf_bytes('Spruce Study', body=(BASIS + ' Retrieval latency was not measured. ') * 12)
    pid = corpus.ingest(raw, 'spruce.pdf', aliases=['Spruce'])['id']
    plan = dict(PLAN, operation=operation, components=components, settings=settings)
    install_proposal_adapter(monkeypatch, first, plan)
    sid = client.post('/api/sessions', json={'paper_ids': [pid]}).json()['id']
    turn = send(client, sid, 'Propose a retrieval experiment for Spruce').json()
    assert turn['outcome'] == 'answer'
    claim = turn['result']['claims'][0]
    assert claim['kind'] == 'inference' and claim['role'] == 'proposal'
    assert claim['proposal'] == plan and 'Spruce combines' in claim['basis']
    assert 'proposed' in claim['text'].lower() and 'untested' in claim['text'].lower()
    assert '1000' in claim['text'] if operation != 'compare' else '300' in claim['text']
    assert {r['paper_id'] for r in claim['evidence']} == {pid}
    reviewed = json.loads([m for name, m in first.calls if name == 'Review'][-1][-1]['content'])['claims'][0]
    assert reviewed['proposal'] == plan and reviewed['basis'] == claim['basis']
    restored = create_app(Corpus(corpus.root, FakeEmbedder()))
    restored.state.engine.provider = app.state.engine.provider
    after = TestClient(restored, base_url='http://localhost')
    loaded = after.get(f'/api/sessions/{sid}').json()['turns'][-1]['result']['claims'][0]
    assert loaded == claim
    before = len(first.calls)
    inspected = send(after, sid, 'show the original source').json()
    assert inspected['outcome'] == 'inspect' and len(first.calls) == before
    assert inspected['result']['claims'][0] == claim
    corpus.delete(pid)
    missing = send(after, sid, 'show the original source').json()
    assert missing['outcome'] == 'clarify' and not missing['result']['claims']
    assert len(first.calls) == before
    assert corpus.ingest(raw, 'restored.pdf', aliases=['Spruce'])['id'] == pid
    inspected_again = send(after, sid, 'show the original source').json()
    assert inspected_again['outcome'] == 'inspect' and len(first.calls) == before
    assert inspected_again['result']['claims'][0]['proposal'] == plan


@pytest.mark.parametrize('bad', [
    {'settings': [{'parameter': 'question_count', 'unit': 'questions', 'values': [0]}]},
    {'settings': [{'parameter': 'question_count', 'unit': 'questions', 'values': [-1]}]},
    {'settings': [{'parameter': 'question_count', 'unit': 'questions', 'values': [float('nan')]}]},
    {'settings': [{'parameter': 'question_count', 'unit': 'questions', 'values': [float('inf')]}]},
    {'settings': [{'parameter': 'question_count', 'unit': 'questions', 'values': [True]}]},
    {'settings': [{'parameter': 'question_count', 'unit': 'questions', 'values': [1.5]}]},
    {'settings': [{'parameter': 'question_count', 'unit': 'questions', 'values': [1000001]}]},
    {'settings': [{'parameter': 'question_count', 'unit': 'words', 'values': [100]}]},
    {'settings': [{'parameter': 'accuracy', 'unit': 'percent', 'values': [99]}]},
    {'settings': [{'parameter': 'question_count', 'unit': 'questions', 'values': []}]},
    {'settings': [{'parameter': 'question_count', 'unit': 'questions', 'values': [1, 1]}]},
    {'settings': [{'parameter': 'question_count', 'unit': 'questions', 'values': [1, 2, 3, 4]}]},
    {'settings': PLAN['settings'] * 2},
    {'settings': PLAN['settings'] * 4},
    {'components': ['semantic']},
    {'operation': 'ablate', 'components': ['semantic']},
    {'operation': 'ablate', 'components': ['semantic', 'semantic']},
    {'operation': 'compare', 'settings': PLAN['settings']},
    {'expected_result': 'The system achieved 99 percent accuracy.'},
    {'guaranteed_improvement': True},
])
def test_invalid_proposal_settings_fail_before_any_semantic_review(bad):
    plan = dict(PLAN, **bad)
    accepted, rejected = validate_claims([proposal_claim(plan)], [SOURCE])
    assert not accepted and rejected


@pytest.mark.parametrize('change', ['text', 'basis', 'proposal', 'role', 'unknown'])
def test_canonical_rendering_and_required_metadata_cannot_be_tampered(change):
    accepted, rejected = validate_claims([proposal_claim()], [SOURCE])
    assert accepted and not rejected
    canonical = accepted[0]
    assert canonical['kind'] == 'inference' and 'basis' in canonical and 'proposal' in canonical
    if change == 'text':
        canonical['text'] += ' The experiment achieved 1000 percent accuracy.'
    elif change == 'basis':
        canonical.pop('basis')
    elif change == 'proposal':
        canonical.pop('proposal')
    elif change == 'role':
        canonical['role'] = 'reported'
    else:
        canonical['proposal']['measured_value'] = 1000
    retained, invalid = validate_claims([canonical], [SOURCE])
    assert not retained and invalid


def test_proposed_inputs_cannot_launder_empirical_numbers_or_mixed_assertions():
    mixed = proposal_claim(basis=BASIS + ' It achieved 1000 percent accuracy.')
    factual = {'kind': 'inference', 'text': 'Spruce was evaluated on 1000 questions.',
               'evidence': [{'id': 'E1', 'quote': BASIS}]}
    valid, _ = validate_claims([proposal_claim()], [SOURCE])
    assert valid
    accepted, rejected = validate_claims([mixed, factual], [SOURCE])
    assert not accepted and len(rejected) == 2
    legacy = dict(factual, text=BASIS)
    good, bad = validate_claims([legacy], [SOURCE])
    assert good and not bad and good[0]['kind'] == 'inference'


@pytest.mark.parametrize('classification,verdict', [('reported', 'one'), ('inference', 'one'),
                                                   ('proposal', 'missing'), ('proposal', 'duplicate')])
def test_proposals_fail_closed_on_reclassification_or_incomplete_review(env, monkeypatch, classification, verdict):
    from test_core import pdf_bytes
    corpus, app, client, first, second, a, b = env
    pid = corpus.ingest(pdf_bytes('Spruce Study', body=(BASIS + ' ') * 15), 'spruce.pdf', aliases=['Spruce'])['id']
    install_proposal_adapter(monkeypatch, first, PLAN, classification=classification, verdict=verdict)
    sid = client.post('/api/sessions', json={'paper_ids': [pid]}).json()['id']
    turn = send(client, sid, 'Propose a retrieval experiment for Spruce').json()
    assert turn['outcome'] == 'abstain' and not turn['result']['claims']
    assert turn['result']['rejected_claims']


@pytest.mark.parametrize('adapter_type', [Gemini, Groq])
@pytest.mark.parametrize('malformation', ['extra', 'missing', 'truncated'])
def test_actual_adapters_reject_malformed_proposal_output(monkeypatch, tmp_path, adapter_type, malformation):
    import copy
    adapter = adapter_type()
    adapter.key = 'gsk_synthetic_only' if adapter_type is Groq else 'AQ.synthetic-only'
    monkeypatch.setattr('literaturelab.providers.tempfile.tempdir', str(tmp_path))
    claim = {'kind': 'proposal', 'text': BASIS, 'evidence': [{'id': 'E1', 'span': 0}],
             'proposal': copy.deepcopy(PLAN)}
    if malformation == 'extra':
        claim['proposal']['expected_result'] = 'A fabricated measurement.'
    elif malformation == 'missing':
        claim.pop('proposal')
    content = json.dumps({'claims': [claim], 'insufficient_evidence': False, 'limitations': []})
    if adapter_type is Groq:
        response = {'choices': [{'finish_reason': 'length' if malformation == 'truncated' else 'stop',
                                 'message': {'content': content}}]}
    else:
        response = {'candidates': [{'finishReason': 'MAX_TOKENS' if malformation == 'truncated' else 'STOP',
                                    'content': {'parts': [{'text': content}]}}]}
    calls = []
    def transport(*args, **kwargs):
        calls.append(1)
        return SimpleNamespace(returncode=0, stdout=json.dumps(response) + '\n200')
    monkeypatch.setattr('literaturelab.providers.subprocess.run', transport)
    with pytest.raises(ProviderError):
        adapter.complete([{'role': 'user', 'content': 'Synthetic proposal schema check.'}], Draft)
    assert len(calls) == 1


@pytest.mark.parametrize('source,bad,kind', [
    ('The study did not report performance on any laptop graphics processor.',
     'The study did not test laptop graphics processors.', 'reported'),
    ('The study did not report performance on any laptop graphics processor.',
     'The study did not evaluate any laptop hardware.', 'reported'),
    ('The method supports English text only.',
     'Every non-English input will be ignored or mishandled.', 'inference'),
    ('The method combines semantic similarity with keyword search.',
     'This is the strongest aspect of the research design.', 'reported'),
])
def test_role_sensitive_review_withholds_unsupported_clauses_and_keeps_source_fact(env, monkeypatch, source, bad, kind):
    from test_core import pdf_bytes
    corpus, app, client, first, second, a, b = env
    pid = corpus.ingest(pdf_bytes('Pine Study', body=(source + ' ') * 20), 'pine.pdf', aliases=['Pine'])['id']
    original = first.complete
    def complete(messages, schema):
        if schema.__name__ == 'Draft':
            first.calls.append(('Draft', messages))
            payload = json.loads(messages[-1]['content'])
            node = next(s for s in payload['sources'] if source in s['spans'][0]['text'])
            refs = [{'id': node['id'], 'span': 0}]
            return {'claims': [{'kind': 'reported', 'proposal': None, 'text': source, 'evidence': refs},
                               {'kind': kind, 'proposal': None, 'text': bad, 'evidence': refs}],
                    'insufficient_evidence': False, 'limitations': []}, {}
        if schema.__name__ == 'Review':
            first.calls.append(('Review', messages))
            for criterion in ['subject', 'predicate', 'scope', 'conditions', 'uncertainty', 'epistemic role']:
                assert criterion in messages[0]['content']
            return {'checks': [{'index': 0, 'supported': True, 'classification': 'reported', 'reason': 'Exact cited fact.'},
                               {'index': 1, 'supported': False, 'classification': 'unsupported',
                                'reason': 'Predicate, scope or epistemic role exceeds the cited fact.'}],
                    'insufficient_evidence': True}, {}
        return original(messages, schema)
    monkeypatch.setattr(first, 'complete', complete)
    sid = client.post('/api/sessions', json={'paper_ids': [pid]}).json()['id']
    turn = send(client, sid, 'Assess the reported method and limitations in Pine').json()
    assert turn['outcome'] == 'partial'
    assert [c['text'] for c in turn['result']['claims']] == [source]
    assert any(c['text'] == bad for c in turn['result']['rejected_claims'])


def test_public_canonical_proposal_cannot_be_reinterpreted_as_an_internal_draft():
    # No new setting number masks this shape attack behind a numeric rejection.
    canonical = validate_claims([proposal_claim(dict(PLAN, settings=[]))], [SOURCE])[0][0]
    canonical['kind'] = 'proposal'
    accepted, rejected = validate_claims([canonical], [SOURCE])
    assert not accepted and rejected
    for key in ('role', 'basis'):
        canonical.pop(key)
    accepted, rejected = validate_claims([canonical], [SOURCE])
    assert not accepted and rejected


def test_expanded_source_correction_clarifies_before_exceeding_task_bounds(env):
    corpus, app, client, first, second, a, b = env
    sid = client.post('/api/sessions', json={'paper_ids': [a, b]}).json()['id']
    request = 'Explain Atlas method. ' + 'Atlas ' * 150
    assert len(request) < 1200
    assert send(client, sid, request).json()['outcome'] == 'answer'
    before = len(first.calls)
    assert send(client, sid, 'Sorry, I meant Beacon.').json()['outcome'] == 'clarify'
    assert len(first.calls) == before


@pytest.mark.parametrize('message,expected', [('Sorry, I meant Atlas.', 'clarify'), ('Atlas', 'clarify'),
                                              ('Assess Atlas method and recommend a test.', 'research')])
def test_legacy_task_recovery_preserves_only_a_known_semantic_request(env, message, expected):
    corpus, app, client, first, second, a, b = env
    sid = client.post('/api/sessions', json={'paper_ids': [a, b]}).json()['id']
    send(client, sid, 'Explain Atlas method')
    session = client.get(f'/api/sessions/{sid}').json()
    prior = session['turns'][-1]
    prior['message'] = message
    prior['resolved_query'] = 'Atlas method'
    prior['result'].pop('task', None)
    session['turns'].append(dict(prior, status='processing', outcome=None, result=None))
    decision = app.state.agent.resolver.resolve('Sorry, I meant Beacon.', session, corpus.papers(), [])
    assert decision['action'] == expected
    if expected == 'research':
        assert 'recommend a test' in decision['task'] and 'Beacon' in decision['task']
