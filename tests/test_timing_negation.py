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
