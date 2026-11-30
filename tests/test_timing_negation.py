"""Timing caveats must be scoped to the timing assertion they qualify."""
import pytest

from literaturelab.grounding import validate_claims


@pytest.fixture
def unmeasured_timing_sources():
    return [
        dict(citation_id='E1', id='a:1', paper_id='a', title='Method A',
             section='Limitations', pages=[3],
             text='Retrieval latency was not measured during the experiment for Method A.'),
        dict(citation_id='E2', id='b:1', paper_id='b', title='Method B',
             section='Limitations', pages=[7],
             text='Retrieval latency was not measured during the experiment for Method B.'),
    ]


def timing_claim(text, sources):
    return {'text': text, 'kind': 'reported',
            'evidence': [{'id': source['citation_id'], 'quote': source['text']} for source in sources]}


@pytest.mark.parametrize('text', [
    'Neither method measured retrieval latency during the experiment.',
    'The methods did not measure retrieval latency during the experiment.',
    'No measurements of retrieval latency were taken for either method.',
    'Retrieval latency was not measured for either method.',
    'The retrieval latency of both methods remains unknown.',
])
def test_explicit_negative_timing_statements_survive_grounding(text, unmeasured_timing_sources):
    accepted, rejected = validate_claims([timing_claim(text, unmeasured_timing_sources)],
                                         unmeasured_timing_sources)
    assert not rejected
    assert [item['text'] for item in accepted] == [text]
    assert [(ref['paper_id'], ref['pages']) for ref in accepted[0]['evidence']] == [
        ('a', [3]), ('b', [7]),
    ]


@pytest.mark.parametrize('text', [
    'Method A has lower retrieval latency than Method B.',
    'Method A is faster than Method B.',
    'The retrieval latency of both methods is comparable.',
    'Method A has slower runtime than Method B.',
    'Both methods have low inference time.',
])
def test_unmeasured_sources_cannot_establish_positive_timing(text, unmeasured_timing_sources):
    accepted, rejected = validate_claims([timing_claim(text, unmeasured_timing_sources)],
                                         unmeasured_timing_sources)
    assert not accepted
    assert [item['text'] for item in rejected] == [text]


@pytest.mark.parametrize('text', [
    'Neither method measured retrieval latency, but Method A is faster than Method B.',
    'Retrieval latency was not measured, but Method A is faster than Method B.',
    'Retrieval latency was not measured. Method A is faster than Method B.',
    'Method A is faster than Method B; retrieval latency was not measured.',
    'Method A is faster than Method B although retrieval latency remains unknown.',
    'No evidence of retrieval latency was reported, so Method A is faster than Method B.',
    'The dataset size is unknown, but Method A has lower retrieval latency.',
    'Retrieval latency was not measured and Method A has comparable speed to Method B.',
])
def test_negation_or_uncertainty_cannot_bless_positive_timing(text, unmeasured_timing_sources):
    accepted, rejected = validate_claims([timing_claim(text, unmeasured_timing_sources)],
                                         unmeasured_timing_sources)
    assert not accepted
    assert [item['text'] for item in rejected] == [text]


@pytest.mark.parametrize('text', [
    'It is not unknown that Method A is faster than Method B.',
    'Retrieval latency was not measured to be slower for Method A.',
    'Method A is not slower than Method B.',
])
def test_misleading_negation_does_not_imply_supported_speed(text, unmeasured_timing_sources):
    accepted, rejected = validate_claims([timing_claim(text, unmeasured_timing_sources)],
                                         unmeasured_timing_sources)
    assert not accepted
    assert [item['text'] for item in rejected] == [text]


@pytest.mark.parametrize('text', [
    'I recommend measuring retrieval latency to assess runtime.',
    'A useful next experiment would measure retrieval latency under identical conditions.',
    'We propose benchmarking inference time under controlled conditions.',
    'A future experiment could measure runtime.',
    'I suggest measuring execution time to evaluate runtime.',
])
def test_prospective_measurement_can_reach_support_review(text):
    quote = ('The experiment did not measure retrieval latency, and its accuracy result cannot establish '
             'how quickly the retrieval system runs.')
    source = dict(citation_id='E1', id='atlas:1', paper_id='atlas', title='Atlas',
                  section='Results', pages=[3], text=quote)
    item = {'kind': 'inference', 'text': text, 'evidence': [{'id': 'E1', 'quote': quote}]}
    accepted, rejected = validate_claims([item], [source])
    assert not rejected and accepted[0]['kind'] == 'inference'
    assert accepted[0]['evidence'][0]['pages'] == [3]


@pytest.mark.parametrize('text', [
    'I recommend measuring retrieval latency, which is low.',
    'I recommend measuring retrieval latency because the method is faster.',
    'A useful next experiment would measure retrieval latency and the method is faster.',
    'I recommend measuring retrieval latency; the runtime is comparable to the baseline.',
    'I recommend this method because its retrieval latency is lower.',
    'I propose measuring runtime to prove that it guarantees lower latency.',
    'I recommend measuring retrieval latency: it achieved 97 percent accuracy.',
    'I recommend measuring retrieval latency because experiments demonstrate rapid execution.',
    'I propose measuring retrieval latency because experiments found efficient execution.',
    'I suggest measuring retrieval latency to confirm the experimentally demonstrated speedup.',
    'Experiments confirmed efficient execution. I recommend measuring retrieval latency.',
    'I recommend measuring retrieval latency. Experiments confirmed efficient execution.',
    'I recommend measuring retrieval latency, guaranteeing improved execution.',
    'A future experiment could measure runtime, building on demonstrated superior speed.',
])
def test_prospective_wording_cannot_hide_empirical_timing_assertions(text, unmeasured_timing_sources):
    item = timing_claim(text, unmeasured_timing_sources)
    item['kind'] = 'inference'
    accepted, rejected = validate_claims([item], unmeasured_timing_sources)
    assert not accepted and rejected


@pytest.mark.parametrize('supported', [True, False])
def test_measurement_proposal_still_requires_same_provider_review(tmp_path, supported):
    import json
    from types import SimpleNamespace
    from literaturelab.core import Corpus
    from literaturelab.synthesis import Synthesis
    from test_core import FakeEmbedder, pdf_bytes
    quote = ('The experiment did not measure retrieval latency, and its accuracy result cannot establish '
             'how quickly the retrieval system runs. ')
    corpus = Corpus(tmp_path, FakeEmbedder())
    paper = corpus.ingest(pdf_bytes(body=quote * 5), 'study.pdf')
    engine = Synthesis(corpus)
    calls = []
    def complete(messages, schema):
        calls.append(schema.__name__)
        payload = json.loads(messages[-1]['content'])
        if schema.__name__ == 'Draft':
            return {'claims': [{'kind': 'inference',
                                'text': 'I recommend measuring retrieval latency to assess runtime.',
                                'evidence': [{'id': payload['sources'][0]['id'], 'span': 0}]}],
                    'insufficient_evidence': False, 'limitations': []}, {}
        assert payload['claims'][0]['kind'] == 'inference'
        assert 'did not measure retrieval latency' in payload['claims'][0]['citations'][0]['quote']
        return {'checks': [{'index': 0, 'supported': supported,
                            'classification': 'inference' if supported else 'unsupported',
                            'reason': 'Synthetic boundary verdict.'}], 'insufficient_evidence': False}, {}
    engine.provider = SimpleNamespace(name='synthetic', model='offline', complete=complete)
    result = engine.ask('What timing experiment should be proposed?', [paper['id']])
    assert calls == ['Draft', 'Review']
    assert bool(result['claims']) is supported
    assert bool(result['rejected_claims']) is not supported
