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
    continued = send(client, sid, 'Beacon').json()
    assert targets(continued) == {rag, other}
    assert continued['result']['task'] == 'Compare Atlas with the Orion paper.'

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

@pytest.mark.parametrize('unknown', ['Orion', 'orion'])
def test_bare_comparison_clarification_retains_task_and_first_paper(sources, monkeypatch, unknown):
    _, client, provider, sid, _, atlas, beacon = sources
    original = provider.complete

    def omit_source(messages, schema):
        decision, usage = original(messages, schema)
        if schema.__name__ == 'Decision':
            decision['source_name'] = ''
        return decision, usage

    monkeypatch.setattr(provider, 'complete', omit_source)
    question = f'Compare Atlas with {unknown}. What differs in their methods?'
    unresolved = send(client, sid, question).json()
    assert unresolved['outcome'] == 'clarify'
    assert [schema for schema, _ in provider.calls] == ['Decision']
    assert send(client, sid, 'Atlas').json()['outcome'] == 'clarify'
    answer = send(client, sid, 'Beacon').json()
    assert targets(answer) == {atlas, beacon}
    assert answer['result']['task'] == question
    assert 'Beacon Paper' in answer['resolved_query']


def test_ambiguous_alias_reply_and_unselected_participant_preserve_comparison(sources):
    corpus, client, _, sid, _, atlas, beacon = sources
    url = f'/api/sessions/{sid}'
    delta = corpus.ingest(pdf_bytes('Delta Paper'), 'delta.pdf', aliases=['Shared'])['id']
    echo = corpus.ingest(pdf_bytes('Echo Paper'), 'echo.pdf', aliases=['Shared'])['id']
    client.patch(url, json={'paper_ids': [atlas, delta, echo]})
    question = 'Compare Atlas and Shared.'
    assert send(client, sid, question).json()['outcome'] == 'clarify'
    assert send(client, sid, 'Shared').json()['outcome'] == 'clarify'
    assert send(client, sid, 'Beacon').json()['outcome'] == 'clarify'
    client.patch(url, json={'paper_ids': [atlas, beacon, delta, echo]})
    answer = send(client, sid, 'Delta Paper').json()
    assert targets(answer) == {atlas, delta}
    assert answer['result']['task'] == question

    client.patch(url, json={'paper_ids': [beacon]})
    question = 'Compare Atlas with Orion.'
    assert send(client, sid, question).json()['outcome'] == 'clarify'
    client.patch(url, json={'paper_ids': [atlas, beacon]})
    assert send(client, sid, 'Okay').json()['outcome'] == 'clarify'
    answer = send(client, sid, 'Beacon').json()
    assert targets(answer) == {atlas, beacon}
    assert answer['result']['task'] == question

    question = 'Compare Atlas with Orion and Beacon.'
    assert send(client, sid, question).json()['outcome'] == 'clarify'


@pytest.mark.parametrize('question', ['Compare Orion with Vega.', 'Compare Orion Models with Vega Systems.'])
def test_two_unknown_participants_require_two_confirmed_papers(sources, question):
    _, client, provider, sid, _, atlas, beacon = sources
    assert send(client, sid, question).json()['outcome'] == 'clarify'
    assert send(client, sid, 'Atlas').json()['outcome'] == 'clarify'
    assert all(schema == 'Decision' for schema, _ in provider.calls)
    answer = send(client, sid, 'Beacon').json()
    assert targets(answer) == {atlas, beacon}
    assert answer['result']['task'] == question
    assert targets(send(client, sid, 'Compare their methods and limitations.').json()) == {atlas, beacon}


def test_model_can_verify_an_explicit_short_identifier_without_expanding_scope(sources, monkeypatch):
    corpus, client, provider, sid, lora, atlas, _ = sources
    key = corpus.ingest(pdf_bytes('Quantified Retrieval'), 'quantified.pdf', aliases=['Q2'])['id']
    client.patch(f'/api/sessions/{sid}', json={'paper_ids': [atlas, lora, key]})
    original = provider.complete

    def interpret(messages, schema):
        if schema.__name__ == 'Decision':
            return {'action': 'research', 'query': 'Compare the methods', 'paper_ids': [atlas, lora],
                    'source_name': 'Q2', 'clarification': ''}, {}
        return original(messages, schema)

    monkeypatch.setattr(provider, 'complete', interpret)
    result = send(client, sid, 'Compare Atlas and Q2.').json()
    assert targets(result) == {atlas, key}


@pytest.mark.parametrize('extra', ['selected', 'outside'])
def test_model_cannot_expand_explicit_comparison_pair(sources, monkeypatch, extra):
    _, client, provider, sid, lora, atlas, beacon = sources
    complete = provider.complete
    decisions = []

    def interpret(messages, schema):
        if schema.__name__ != 'Decision':
            return complete(messages, schema)
        decisions.append(json.loads(messages[-1]['content']))
        return {'action': 'research', 'query': 'Compare their reported results',
                'paper_ids': [atlas, beacon, lora if extra == 'selected' else 'outside'],
                'source_name': '', 'clarification': ''}, {}

    monkeypatch.setattr(provider, 'complete', interpret)
    result = send(client, sid, 'Compare Atlas and Beacon results in retrieval.').json()
    assert decisions
    if extra == 'outside':
        assert result['outcome'] == 'clarify'
        assert send(client, sid, 'Beacon').json()['outcome'] == 'clarify'
        result = send(client, sid, 'Okay').json()
    assert targets(result) == {atlas, beacon}


@pytest.mark.parametrize('corrupt', [None, 'quote', 'pages', 'node_id'])
def test_inspection_preserves_legacy_block_join_and_original_page(env, corrupt):
    import pymupdf
    from literaturelab.grounding import locate_quote_pages
    from literaturelab.sessions import SessionStore

    corpus, _, client, provider, _, _, _ = env
    first = 'The original model uses a margin score to rank the passages returned by retrieval.'
    second = 'The next paragraph discusses retrieval.'
    with pymupdf.open() as doc:
        page = doc.new_page()
        page.insert_text((50, 50), 'Legacy Paper', fontsize=20)
        page.insert_text((50, 95), '1 Introduction', fontsize=15)
        page.insert_text((50, 130), first)
        page.insert_textbox((50, 170, 540, 650), second + ' Additional details explain the experimental design and its assumptions.' * 8)
        pid = corpus.ingest(doc.tobytes(), 'legacy.pdf')['id']
    node = next(n for n in corpus.nodes() if n['paper_id'] == pid and len(n.get('spans', [])) == 2)
    evidence = dict(node, citation_id='E1')
    quote = f'{first} {second}'
    assert not locate_quote_pages(evidence, quote)
    ref = {'id': 'E1', 'node_id': node['id'], 'paper_id': pid, 'quote': quote, 'pages': [1],
           'title': node['title'], 'section': node['section']}
    if corrupt:
        ref[corrupt] = {'quote': 'A fabricated quotation.', 'pages': [2], 'node_id': 'unrelated'}[corrupt]
    claim = {'kind': 'reported', 'text': first, 'evidence': [ref]}
    sid = client.post('/api/sessions', json={'paper_ids': [pid]}).json()['id']
    store = SessionStore(corpus)
    turn = store.begin_turn(sid, 'What does the legacy paper report?')
    store.complete_turn(sid, turn['id'], expected_attempt=turn['attempt'], outcome='answer',
                        result={'guard_version': 'v6-canonical-proposals', 'claims': [claim], 'evidence': [evidence]})
    url = f'/api/sessions/{sid}'
    saved = client.get(url).json()['turns'][0]['result']
    response = send(client, sid, 'Show me the original evidence.').json()
    if corrupt:
        assert response['outcome'] == 'abstain'
        assert not response['result']['claims']
    else:
        assert response['outcome'] == 'inspect'
        assert 'legacy' in response['result']['reply'].lower()
        assert 'not a verified continuous quotation' in response['result']['verification_note']
        original = client.get(f'/api/papers/{pid}/pdf')
        assert original.status_code == 200 and original.content.startswith(b'%PDF')
        assert response['result']['claims'] == saved['claims']
        assert response['result']['evidence'] == saved['evidence']
    assert client.get(url).json()['turns'][0]['result'] == saved
    assert not provider.calls
