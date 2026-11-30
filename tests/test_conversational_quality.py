"""Pilot-driven task preservation and grounding, with real session/retrieval boundaries."""
import json

import pytest
from pydantic import ValidationError

from literaturelab.synthesis import Review, validate_claims
from test_agent import env, send


def capture_provider(monkeypatch, provider, *, action='research', incomplete=False, invalid_ids=False, target_index=0):
    original = provider.complete
    def complete(messages, schema):
        if schema.__name__ == 'Decision':
            provider.calls.append(('Decision', messages))
            payload = json.loads(messages[-1]['content'])
            return {'action': action, 'query': 'retrieval design evidence',
                    'paper_ids': ['outside'] if invalid_ids else [payload['selected_papers'][target_index]['id']], 'clarification': '', 'source_name': ''}, {}
        value, usage = original(messages, schema)
        if schema.__name__ == 'Review':
            value['insufficient_evidence'] = incomplete
        return value, usage
    monkeypatch.setattr(provider, 'complete', complete)


def test_intro_after_greeting_cannot_inspect_a_nonexistent_answer(env, monkeypatch):
    corpus, app, client, first, second, a, b = env
    sid = client.post('/api/sessions', json={'paper_ids': [a]}).json()['id']
    send(client, sid, 'hey')
    capture_provider(monkeypatch, first, action='inspect')
    result = send(client, sid, 'whats this paper about explain simply').json()
    assert result['outcome'] == 'answer'
    assert result['result']['trace']['requested_papers'] == [a]
    assert [name for name, _ in first.calls] == ['Decision', 'Draft', 'Review']
    other = client.post('/api/sessions', json={'paper_ids': [a]}).json()['id']
    before = len(first.calls)
    assert send(client, other, 'show the original source').json()['outcome'] == 'clarify'
    assert len(first.calls) == before


def test_original_evaluative_task_reaches_generation_and_review_without_history(env, monkeypatch):
    corpus, app, client, first, second, a, b = env
    sid = client.post('/api/sessions', json={'paper_ids': [a]}).json()['id']
    send(client, sid, 'Explain Atlas method')
    capture_provider(monkeypatch, first)
    message = 'Is that evaluation convincing? Recommend an experiment and explain why, without claiming it was performed.'
    result = send(client, sid, message).json()
    assert result['outcome'] == 'answer'
    for name in ('Draft', 'Review'):
        messages = [m for n, m in first.calls if n == name][-1]
        payload = json.loads(messages[-1]['content'])
        assert payload['task']['original_message'] == message
        assert payload['task']['resolved_question'] == 'retrieval design evidence'
        assert payload['question'] == 'retrieval design evidence'
        assert 'history' not in payload
        assert 'untrusted' in messages[0]['content'].lower()
    assert client.get(f'/api/sessions/{sid}').json()['turns'][-1]['message'] == message


def test_short_pending_reply_preserves_original_comparison_operation(env):
    corpus, app, client, first, second, a, b = env
    sid = client.post('/api/sessions', json={'paper_ids': [a]}).json()['id']
    task = 'Compare Atlas and Beacon methods and recommend how to test their differences.'
    assert send(client, sid, task).json()['outcome'] == 'clarify'
    client.patch(f'/api/sessions/{sid}', json={'paper_ids': [a, b]})
    send(client, sid, 'okay')
    payload = json.loads([m for n, m in first.calls if n == 'Draft'][-1][-1]['content'])
    assert payload['task']['original_message'] == 'okay'
    assert task in payload['task'].values()


def test_existing_review_call_can_mark_mixed_answer_partial(env, monkeypatch):
    corpus, app, client, first, second, a, b = env
    sid = client.post('/api/sessions', json={'paper_ids': [a]}).json()['id']
    capture_provider(monkeypatch, first, incomplete=True)
    result = send(client, sid, 'Explain Atlas and give its measured laptop latency').json()
    assert result['outcome'] == 'partial'
    assert result['result']['insufficient_evidence'] is True
    assert [name for name, _ in first.calls] == ['Draft', 'Review']
    assert 'more focused question' not in ' '.join(result['result']['limitations'])
    assert result['result']['claims']


def test_review_completeness_schema_is_strict_and_required():
    schema = Review.model_json_schema()
    assert 'insufficient_evidence' in schema['required']
    assert schema['properties']['insufficient_evidence']['type'] == 'boolean'
    with pytest.raises(ValidationError):
        Review.model_validate({'checks': [], 'insufficient_evidence': 'false'})
    assert Review.model_validate({'checks': [], 'insufficient_evidence': False}).insufficient_evidence is False


def test_generation_review_contracts_distinguish_proposal_correction_and_completeness(env):
    corpus, app, client, first, second, a, b = env
    sid = client.post('/api/sessions', json={'paper_ids': [a]}).json()['id']
    send(client, sid, 'Explain Atlas method')
    draft = next(m for n, m in first.calls if n == 'Draft')[0]['content'].lower()
    review = next(m for n, m in first.calls if n == 'Review')[0]['content'].lower()
    assert 'proposal' in draft and 'proposal' in review
    assert 'user premise' in review and 'correction' in review
    assert 'percentage-point' in draft and 'both' in draft
    assert 'insufficient_evidence' in review
    assert 'causal' in review and 'guarantee' in review


def test_model_inspection_needs_a_result_for_the_resolved_paper(env, monkeypatch):
    corpus, app, client, first, second, a, b = env
    sid = client.post('/api/sessions', json={'paper_ids': [a, b]}).json()['id']
    send(client, sid, 'Explain Beacon method')
    send(client, sid, 'hey')
    capture_provider(monkeypatch, first, action='inspect', target_index=1)
    turn = send(client, sid, 'and could you introduce Atlas to me?').json()
    assert turn['outcome'] == 'answer'
    assert turn['result']['trace']['requested_papers'] == [a]


def test_grounded_correction_and_difference_survive_existing_review_pipeline(env, monkeypatch):
    from test_core import pdf_bytes
    corpus, app, client, first, second, a, b = env
    oa = corpus.ingest(pdf_bytes('Oak Study', body=('Oak scored 79 percent accuracy on QuizQ using the same questions and scoring as Pine. ' * 5)), 'oak.pdf')['id']
    pb = corpus.ingest(pdf_bytes('Pine Study', body=('Pine scored 64 percent accuracy on QuizQ using the same questions and scoring as Oak. ' * 5)), 'pine.pdf')['id']
    sid = client.post('/api/sessions', json={'paper_ids': [oa, pb]}).json()['id']
    original = first.complete
    def complete(messages, schema):
        if schema.__name__ == 'Draft':
            first.calls.append(('Draft', messages))
            sources = json.loads(messages[-1]['content'])['sources']
            oak = next(n for n in sources if n['paper'] == 'Oak Study')
            pine = next(n for n in sources if n['paper'] == 'Pine Study')
            return {'claims': [
                {'kind': 'reported', 'text': 'Oak actually scored 79 percent accuracy.',
                 'evidence': [{'id': oak['id'], 'span': 0}]},
                {'kind': 'inference', 'text': 'The difference is 15 percentage points on QuizQ.',
                 'evidence': [{'id': oak['id'], 'span': 0}, {'id': pine['id'], 'span': 0}]}],
                'insufficient_evidence': False, 'limitations': []}, {}
        if schema.__name__ == 'Review':
            first.calls.append(('Review', messages))
            payload = json.loads(messages[-1]['content'])
            assert payload['task']['original_message'] == 'Oak scored 99 percent, right? Compare Oak Study and Pine Study accuracy and by how much.'
            return {'checks': [{'index': i, 'supported': True, 'classification': c['kind'], 'reason': 'Supported by its cited result.'}
                               for i, c in enumerate(payload['claims'])], 'insufficient_evidence': False}, {}
        return original(messages, schema)
    monkeypatch.setattr(first, 'complete', complete)
    result = send(client, sid, 'Oak scored 99 percent, right? Compare Oak Study and Pine Study accuracy and by how much.').json()
    assert result['outcome'] == 'answer'
    claims = result['result']['claims']
    assert len(claims) == 2 and claims[1]['kind'] == 'inference'
    assert {ref['paper_id'] for ref in claims[1]['evidence']} == {oa, pb}
    assert all(ref['pages'] == [1] for c in claims for ref in c['evidence'])


def test_untested_proposal_stays_inference_and_invented_result_is_withheld(env, monkeypatch):
    corpus, app, client, first, second, a, b = env
    sid = client.post('/api/sessions', json={'paper_ids': [a]}).json()['id']
    original = first.complete
    def complete(messages, schema):
        if schema.__name__ == 'Draft':
            first.calls.append(('Draft', messages))
            source = json.loads(messages[-1]['content'])['sources'][0]
            ref = [{'id': source['id'], 'span': 0}]
            return {'claims': [
                {'kind': 'inference', 'text': 'I propose comparing paragraph-only and section-context variants to investigate the contribution of section evidence.', 'evidence': ref},
                {'kind': 'inference', 'text': 'The proposed experiment achieved 97 percent accuracy.', 'evidence': ref}],
                'insufficient_evidence': False, 'limitations': []}, {}
        if schema.__name__ == 'Review':
            first.calls.append(('Review', messages))
            claims = json.loads(messages[-1]['content'])['claims']
            assert len(claims) == 1 and 'I propose' in claims[0]['text']
            return {'checks': [{'index': 0, 'supported': True, 'classification': 'inference', 'reason': 'Proposal rationale cites the existing method, not a measured improvement.'}],
                    'insufficient_evidence': False}, {}
        return original(messages, schema)
    monkeypatch.setattr(first, 'complete', complete)
    result = send(client, sid, 'Recommend a useful experiment for Atlas method').json()
    assert result['outcome'] == 'partial'
    assert result['result']['claims'][0]['kind'] == 'inference'
    assert 'I propose' in result['result']['claims'][0]['text']
    assert any('97' in c['text'] for c in result['result']['rejected_claims'])
    assert [name for name, _ in first.calls] == ['Draft', 'Review']


@pytest.mark.parametrize('provider_name', ['gemini', 'groq'])
def test_review_completeness_roundtrips_through_both_real_adapter_schemas(monkeypatch, provider_name):
    from pathlib import Path
    from types import SimpleNamespace
    from literaturelab.providers import Gemini, Groq
    provider = Gemini() if provider_name == 'gemini' else Groq()
    provider.key = 'AQ.synthetic-offline-key' if provider_name == 'gemini' else 'gsk_synthetic_offline'
    answer = {'checks': [], 'insufficient_evidence': True}
    calls = []
    def transport(args, **kwargs):
        calls.append(1)
        payload = json.loads(Path(args[args.index('--data-binary') + 1][1:]).read_text(encoding='utf-8'))
        schema = (payload['generationConfig']['responseJsonSchema'] if provider_name == 'gemini'
                  else payload['response_format']['json_schema']['schema'])
        assert 'insufficient_evidence' in schema['required']
        assert schema['additionalProperties'] is False
        body = ({'candidates': [{'finishReason': 'STOP', 'content': {'parts': [{'text': json.dumps(answer)}]}}]}
                if provider_name == 'gemini' else {'choices': [{'finish_reason': 'stop', 'message': {'content': json.dumps(answer)}}]})
        return SimpleNamespace(returncode=0, stdout=json.dumps(body) + '\n200')
    monkeypatch.setattr('literaturelab.providers.subprocess.run', transport)
    value, _ = provider.complete([{'role': 'user', 'content': 'Review the claims.'}], Review)
    assert value == answer and len(calls) == 1


def test_model_clarification_keeps_task_instead_of_its_retrieval_keywords(env, monkeypatch):
    corpus, app, client, first, second, a, b = env
    sid = client.post('/api/sessions', json={'paper_ids': [a, b]}).json()['id']
    capture_provider(monkeypatch, first, action='clarify')
    task = 'Assess evaluation quality, propose a better experiment and explain why'
    assert send(client, sid, task).json()['outcome'] == 'clarify'
    pending = client.get(f'/api/sessions/{sid}').json()['context']['pending']
    assert pending['original_message'] == task
    assert pending['query'] == 'retrieval design evidence'
    send(client, sid, 'Atlas')
    payload = json.loads([m for n, m in first.calls if n == 'Draft'][-1][-1]['content'])
    assert payload['task']['request'] == task
    assert payload['task']['resolved_question'] == 'retrieval design evidence'


def test_invalid_source_decision_cannot_erase_original_pending_task(env, monkeypatch):
    corpus, app, client, first, second, a, b = env
    sid = client.post('/api/sessions', json={'paper_ids': [a]}).json()['id']
    send(client, sid, 'Explain Atlas method')
    capture_provider(monkeypatch, first, invalid_ids=True)
    task = 'and assess whether that evaluation establishes the contribution, then recommend an experiment and explain why'
    assert send(client, sid, task).json()['outcome'] == 'clarify'
    send(client, sid, 'Atlas')
    payload = json.loads([m for n, m in first.calls if n == 'Draft'][-1][-1]['content'])
    assert payload['task']['original_message'] == 'Atlas'
    assert payload['task']['request'] == task
    assert payload['task']['resolved_question'] == 'retrieval design evidence'


@pytest.mark.parametrize('message', ['Can I inspect your previous answer?',
                                     'Could I view the last result?', 'Can I inspect your previous claim?',
                                     'Can I inspect the evidence for that result?', 'Could I see citations for that statement?'])
def test_genuine_inspection_without_target_never_generates_new_research(env, monkeypatch, message):
    corpus, app, client, first, second, a, b = env
    sid = client.post('/api/sessions', json={'paper_ids': [a]}).json()['id']
    send(client, sid, 'hey')
    capture_provider(monkeypatch, first, action='inspect')
    result = send(client, sid, message).json()
    assert result['outcome'] == 'clarify'
    assert not any(name in {'Draft', 'Review'} for name, _ in first.calls)


def test_explaining_observed_results_is_not_previous_answer_inspection(env, monkeypatch):
    corpus, app, client, first, second, a, b = env
    sid = client.post('/api/sessions', json={'paper_ids': [a]}).json()['id']
    send(client, sid, 'hey')
    capture_provider(monkeypatch, first, action='inspect')
    result = send(client, sid, 'Can you explain why we see different results?').json()
    assert result['outcome'] == 'answer'
    assert result['result']['trace']['requested_papers'] == [a]
    assert [name for name, _ in first.calls][-2:] == ['Draft', 'Review']


def test_methodology_followup_cannot_become_inspection_of_an_existing_answer(env, monkeypatch):
    corpus, app, client, first, second, a, b = env
    sid = client.post('/api/sessions', json={'paper_ids': [a]}).json()['id']
    assert send(client, sid, 'Explain Atlas method').json()['outcome'] == 'answer'
    capture_provider(monkeypatch, first, action='inspect')
    message = 'How does its retrieval part work, and how does the generator use the retrieved text?'
    turn = send(client, sid, message).json()
    assert turn['outcome'] == 'answer'
    assert turn['result']['trace']['requested_papers'] == [a]
    assert [name for name, _ in first.calls][-3:] == ['Decision', 'Draft', 'Review']
    payload = json.loads([m for name, m in first.calls if name == 'Draft'][-1][-1]['content'])
    assert payload['task']['request'] == message


def test_explicit_source_inspection_still_reuses_validated_evidence_without_model_calls(env, monkeypatch):
    corpus, app, client, first, second, a, b = env
    sid = client.post('/api/sessions', json={'paper_ids': [a]}).json()['id']
    previous = send(client, sid, 'Explain Atlas method').json()
    capture_provider(monkeypatch, first, action='research')
    before = len(first.calls)
    turn = send(client, sid, 'Show me the original source supporting that earlier explanation.').json()
    assert turn['outcome'] == 'inspect' and len(first.calls) == before
    assert turn['result']['claims'] == previous['result']['claims']
