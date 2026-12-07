from types import SimpleNamespace

import numpy as np
import pytest

from literaturelab.context import ContextResolver
from literaturelab.grounding import expand_references, locate_quote_pages
from literaturelab.providers import Groq, ProviderError
from literaturelab.retrieval import _select_evidence
from literaturelab.synthesis import Draft


def test_benchmark_followup_uses_previous_answer_when_model_clarifies():
    papers = [{'id': 'sbert', 'title': 'Sentence-BERT'}]
    session = {'available_paper_ids': ['sbert'], 'context': {'referent_paper_ids': ['sbert']}}
    history = [{'role': 'user', 'content': 'Why use two encoders for similarity?'},
               {'role': 'assistant', 'content': 'The stated benchmark took 65 hours versus 5 seconds.'}]
    message = ('You said 65 hours versus 5 seconds. What did they actually time, '
               'and would it be fair to say my own dataset will get the same speedup?')
    provider = SimpleNamespace(complete=lambda *_: (
        {'action': 'clarify', 'query': '', 'paper_ids': ['sbert'], 'clarification': '', 'source_name': ''}, {}))
    result = ContextResolver().resolve(message, session, papers, history, provider)
    assert result['action'] == 'research'
    assert result['paper_ids'] == ['sbert']
    assert result['task'] == message


def test_method_question_reserves_evidence_outside_narrowed_experiments():
    nodes = [
        {'id': 'method', 'paper_id': 'p', 'level': 'section', 'section': '2.2 Architecture',
         'text': 'The generator conditions on documents selected by the dense retriever.'},
        {'id': 'result', 'paper_id': 'p', 'level': 'paragraph', 'section': '4.1 Results',
         'text': 'The generated answers were scored for fluency and correctness.'},
    ]
    selected, *_ = _select_evidence(nodes, np.eye(2), np.array([1, 2]), {'p'}, {'p'},
                                    'what actually happens between entering a question and seeing the generated answer',
                                    'adaptive', 'paragraph', [1], [1], [1])
    assert selected == [0, 1]


def test_source_ids_never_quote_across_extracted_blocks():
    a = 'The ranking uses a similarity score:'
    b = 'Although other functions exist, this one conditions the retriever.'
    node = {'citation_id': 'E1', 'text': a + ' ' + b, 'pages': [3],
            'spans': [{'text': a, 'pages': [3]}, {'text': b, 'pages': [3]}]}
    assert not locate_quote_pages(node, a + ' ' + b)
    expanded = expand_references([{'evidence': [{'id': 'E1', 'span': 1}]}], [node])
    assert expanded[0]['evidence'][0]['quote'] == b


@pytest.mark.parametrize('code,category', [
    ('json_validate_failed', 'invalid structured'),
    ('invalid_json_schema', 'rejected the structured schema'),
])
def test_groq_schema_errors_are_distinct_and_sanitized(monkeypatch, tmp_path, code, category):
    import json
    provider = Groq()
    provider.key = 'gsk_fixture'
    monkeypatch.setattr('literaturelab.providers.time.sleep', lambda _: None)
    monkeypatch.setattr('literaturelab.providers.tempfile.tempdir', str(tmp_path))
    calls = []

    def rejected(*args, **kwargs):
        calls.append(1)
        return SimpleNamespace(returncode=0, stdout=json.dumps(
            {'error': {'code': code, 'message': 'private raw response'}}) + '\n400')

    monkeypatch.setattr('literaturelab.providers.subprocess.run', rejected)
    with pytest.raises(ProviderError, match=category) as error:
        provider.complete([], Draft)
    assert 'private raw response' not in str(error.value)
    assert not error.value.fallback_allowed
    assert len(calls) == (3 if code == 'json_validate_failed' else 1)
