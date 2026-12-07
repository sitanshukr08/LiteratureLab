import json
import pytest

from test_agent import env, send
from test_core import pdf_bytes

@pytest.fixture
def sources(env):
    corpus, _, client, provider, _, rag, other = env
    lora = corpus.ingest(pdf_bytes('LORA: Low-Rank Adaptation of Large Language Models'), 'public-preprint.pdf')['id']
    sid = client.post('/api/sessions', json={'paper_ids': [rag, other, lora]}).json()['id']
    return corpus, client, provider, sid, lora, rag, other

def targets(turn):
    return set(turn['result'].get('trace', {}).get('requested_papers', []))

@pytest.mark.parametrize('message, expected', [
    ('Explain the LoRA paper', ('lora',)),
    ('Compare LoRA and Atlas.', ('lora','rag')),
    ('Compare all the selected papers.', ('lora','rag','other')),
    ('Compare LoRA with full fine-tuning.', ('lora',)),
])
def test_derived_and_explicit_comparison_scopes(sources, message, expected):
    corpus, client, _, sid, lora, rag, other = sources
    paper = next(p for p in corpus.papers() if p['id'] == lora)
    assert paper['aliases'] == ['public-preprint']
    assert targets(send(client,sid,message).json()) == {dict(lora=lora,rag=rag,other=other)[x] for x in expected}
    assert next(p for p in corpus.papers() if p['id'] == lora)['aliases'] == ['public-preprint']

def test_full_title_shadows_overlapping_alias(sources):
    corpus, client, _, sid, lora, _, _ = sources
    duplicate=corpus.ingest(pdf_bytes('A Different Study'), 'other-preprint.pdf', aliases=['LoRA'])['id']
    client.patch(f'/api/sessions/{sid}',json={'paper_ids':[lora,duplicate]})
    assert send(client,sid,'Explain the LoRA paper').json()['outcome']=='clarify'
    full=send(client,sid,'Explain LORA: Low-Rank Adaptation of Large Language Models').json()
    assert targets(full)=={lora}

def test_contextual_comparison_keeps_history_and_switch_does_not(sources):
    corpus, client, provider, sid, lora, rag, other = sources
    assert targets(send(client,sid,'Explain the LoRA paper').json())=={lora}
    assert targets(send(client,sid,'Compare this paper with Atlas.').json())=={lora,rag}
    assert targets(send(client,sid,'Explain the Beacon method.').json())=={other}

@pytest.mark.parametrize('proposal', ['recognised', 'other', 'outside'])
def test_unresolved_comparison_never_silently_drops_second_source(sources, monkeypatch, proposal):
    _, client, provider, sid, lora, rag, other = sources
    original=provider.complete
    seen=[]
    def interpret(messages,schema):
        if schema.__name__!='Decision':
            return original(messages,schema)
        seen.append(json.loads(messages[-1]['content']))
        ids={'recognised':[rag], 'other':[rag,other], 'outside':[rag,'outside']}[proposal]
        return {'action':'research','query':'methods comparison','paper_ids':ids,
                'source_name':'Orion','clarification':''}, {}
    monkeypatch.setattr(provider,'complete',interpret)
    result=send(client,sid,'Compare Atlas with the Orion paper.').json()
    assert result['outcome']=='clarify'
    assert seen and not targets(result)

def test_parenthesised_alias_and_generic_prefix(sources):
    corpus, client, _, sid, lora, _, _ = sources
    key=corpus.ingest(pdf_bytes('Gradient Feature Alignment (GFA)'), 'alignment.pdf')['id']
    common=corpus.ingest(pdf_bytes('METHODS: reporting data quality'), 'quality.pdf')['id']
    client.patch(f'/api/sessions/{sid}',json={'paper_ids':[key,common,lora]})
    assert targets(send(client,sid,'Explain the GFA paper').json())=={key}
    assert targets(send(client,sid,'What are this paper’s methods?').json())=={key}

def test_method_mention_does_not_replace_current_paper(sources):
    _, client, _, sid, _, rag, _ = sources
    assert targets(send(client, sid, 'Explain the Atlas method.').json()) == {rag}
    assert targets(send(client, sid, 'How does this paper use LoRA?').json()) == {rag}

def test_deleted_comparison_participant_is_not_silently_dropped(sources):
    corpus, client, _, sid, lora, rag, other = sources
    assert targets(send(client, sid, 'Explain the LoRA paper.').json()) == {lora}
    corpus.delete(lora)
    comparison = send(client, sid, 'Compare Atlas with LoRA.').json()
    assert comparison['outcome'] == 'clarify'
    assert not targets(comparison)
    assert 'unavailable' in comparison['result']['reply']
    assert targets(send(client, sid, 'Compare all the selected papers.').json()) == {rag, other}
