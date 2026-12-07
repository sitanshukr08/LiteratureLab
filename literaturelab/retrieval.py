"""Query normalisation, dense/BM25/RRF/adaptive retrieval, and evidence selection."""
import json
import re
import time

import numpy as np

from .common import InputError, normalize


def normalize_question(question):
    """Interpret common chat spelling without rewriting original source passages."""
    value = normalize(question).casefold().translate(str.maketrans({'’': "'", '‘': "'", '‐': '-', '‑': '-', '–': '-', '—': '-'}))
    replacements = {
        "what's": 'what is', 'whats': 'what is', "what're": 'what are',
        "how's": 'how is', 'hows': 'how is', "that's": 'that is', 'thats': 'that is',
        "can't": 'cannot', 'cant': 'cannot', "don't": 'do not', 'dont': 'do not',
        "doesn't": 'does not', 'doesnt': 'does not', "isn't": 'is not', 'isnt': 'is not',
        'retrival': 'retrieval', 'retrive': 'retrieve', 'halluciantion': 'hallucination',
        'halluciantions': 'hallucinations', 'pls': 'please', 'plz': 'please', "i'm": 'i am', 'im': 'i am',
    }
    value = re.sub(r"\b[\w']+\b", lambda match: replacements.get(match[0], match[0]), value)
    # Standalone mathematical u is not a spelling error. Expand it only in a request.
    value = re.sub(r'\b(can|could|would|will) u\b', r'\1 you', value)
    value = re.sub(r'(?<!\d),|,(?!\d)|[;!?]+', ' ', value)
    return normalize(value).rstrip('.')


def question_terms(question):
    stop = {
        'a', 'an', 'the', 'what', 'how', 'and', 'are', 'was', 'for', 'with', 'from', 'that', 'this', 'does', 'which',
        'can', 'could', 'would', 'will', 'use', 'only', 'supplied', 'is', 'it', 'its', 'of', 'to', 'in', 'on', 'do',
        'you', 'your', 'me', 'my', 'tell', 'explain', 'please', 'hey', 'about', 'paper', 'papers', 'study', 'studies',
    }
    return [term for term in dict.fromkeys(re.findall(r'\w+', question)) if term not in stop and (len(term) > 1 or term in {'q', 'k', 'n'})][:45]


def overview_question(question):
    return bool(re.search(
        r'\b(?:overview|summary|summari\w*|summariz\w*|big picture|main (?:idea|point|contribution)s?)\b|'
        r'\b(?:what is|what are) (?:this |the )?(?:paper|study|research|work) (?:about|doing)\b|'
        r'\bexplain (?:this|the) (?:paper|study)\b',
        question,
    ))


def broad_question(question):
    overview = r'\b(?:overview|summary|summari\w*|summariz\w*|synthesi\w*|big picture|main (?:idea|point|contribution)s?)\b'
    conversational = r'\b(?:what is|what are) (?:this |the )?(?:paper|study|research|work) (?:about|doing)\b|\bexplain (?:this|the) (?:paper|study)\b'
    comparison = r'\b(?:compar\w*|difference|different from|differ from|differs from|across|methods|limitations?|weaknesses|drawbacks|pros and cons|good and bad)\b'
    return bool(re.search('|'.join((overview, conversational, comparison)), question))


def rrf(rankings, k=60):
    scores = {}
    for ranking in rankings:
        for rank, item in enumerate(ranking, 1):
            scores[item] = scores.get(item, 0) + 1 / (k + rank)
    return sorted(scores, key=lambda item: (-scores[item], str(item)))


def _narrow_adaptive(nodes, vectors, query, allowed, interpreted, candidates):
    coarse = [i for i, n in enumerate(nodes) if n['paper_id'] in allowed and n['level'] == 'section']
    discuss_prompts = bool(re.search(r'\bprompts?|instructions?|annotation\b', interpreted))
    coarse_rank = sorted(
        coarse,
        key=lambda i: (bool(re.search(r'prompt|annotation instructions', nodes[i]['section'], re.I)) and not discuss_prompts, -float(vectors[i] @ query)),
    )
    best = []
    for pid in allowed:
        best.extend([i for i in coarse_rank if nodes[i]['paper_id'] == pid][:3])
    parents = {nodes[i]['id'] for i in best}
    narrowed = [i for i in candidates if nodes[i].get('parent_id') in parents]
    if len(narrowed) >= 8:
        return narrowed, len(coarse), None
    return candidates, len(coarse), 'Small coarse candidate set; searched all eligible paragraphs.'


def _select_evidence(nodes, vectors, query, allowed, target, interpreted, strategy, resolution, candidates, ranked, dense_all):
    selected, used, excerpts, truncations = [], 0, {}, []

    def add(index, allowance=None):
        nonlocal used
        node = nodes[index]
        words = node['text'].split()
        excerpt = ' '.join(words[:allowance]) if allowance and len(words) > allowance else node['text']
        count = len(excerpt.split())
        if index not in selected and used + count <= 1600:
            selected.append(index)
            used += count
            excerpts[index] = excerpt
            if len(words) > count:
                truncations.append(node['id'])

    # A paper overview needs its own abstract/introduction before generic matches
    # such as appendix annotation instructions. This applies only to adaptive search.
    structural_prior = strategy == 'adaptive' and overview_question(interpreted)
    if structural_prior:
        for pid in sorted(allowed):
            for label in ('abstract', 'introduction', 'conclusion'):
                index = next((i for i in candidates if nodes[i]['paper_id'] == pid and
                              re.sub(r'^\d+(?:\.\d+)*[.\s]+', '', nodes[i]['section']).casefold().strip().rstrip('s') == label), None)
                if index is not None:
                    add(index, max(1, min(320, 1600 // (3 * len(allowed)))))
    # Keep one mechanism passage per paper even if the coarse search favours evaluation.
    methods = strategy == 'adaptive' and re.search(
        r'\b(?:architectur\w*|pipeline|mechanism|method\w*|how .{0,80}work\w*|what .{0,65}happen\w*|why .{0,100}(?:train\w*|optim\w*))\b', interpreted)
    before_methods = len(selected)
    if methods and not structural_prior:
        for pid in sorted(target or allowed):
            early = (i for i, n in enumerate(nodes) if n['paper_id'] == pid and n['level'] == 'section'
                     and re.match(r'^[23](?:\.\d+)*[.\s]+', n['section'])
                     and not re.search(r'related work|experiment|evaluation|dataset|results|discussion', n['section'], re.I))
            anchor = max(early, key=lambda i: (bool(re.search(r'\bmethods?$', nodes[i]['section'], re.I)),
                                              float(vectors[i] @ query)), default=None)
            if anchor is not None:
                add(anchor, min(240, max(1, 800 // len(target or allowed))))
    has_method_anchor = len(selected) > before_methods
    # Explicit table references require the caption, headers and neighboring original
    # table blocks, even when numeric-only rows have poor semantic similarity.
    table_numbers = re.findall(r'\btable\s*(\d+)\b', interpreted)
    table_anchors, table_context_map = [], {}
    if strategy == 'adaptive':
        captions = [i for i, n in enumerate(nodes) if n['level'] == 'paragraph' and n['paper_id'] in allowed
                    and re.match(r'^Table\s*\d+\s*[:.]', n['text'], re.I)]
        if table_numbers:
            table_anchors = [i for i in captions if any(re.match(r'^Table\s*' + re.escape(number) + r'\s*[:.]', nodes[i]['text'], re.I) for number in table_numbers)]
        elif (not methods or re.search(r'\b(?:how much|percent\w*|f1)\b', interpreted)) and re.search(r'\b(?:how much|better|worse|highest|lowest|scores?|percent|percentage|accuracy|f1)\b', interpreted):
            appendix_requested = bool(re.search(r'\bappendix|appendices|ablation|additional models\b', interpreted))
            table_anchors = sorted(captions, key=lambda i: (
                bool(re.match(r'^(?:Appendix\s+)?[A-Z](?:\.\d+)*[.\s]+', nodes[i]['section'])) and not appendix_requested,
                -float(vectors[i] @ query),
            ))[:2]
        for index in table_anchors:
            node = nodes[index]
            add(index, 180)
            for neighbor in range(index + 1, min(index + 4, len(nodes))):
                adjacent = nodes[neighbor]
                if adjacent['level'] == 'paragraph' and adjacent['paper_id'] == node['paper_id'] and set(adjacent['pages']) & set(node['pages']):
                    add(neighbor, 180)
                    table_context_map[neighbor] = [index, index + 1]
    if target:
        for pid in sorted(target):
            match_index = next((i for i in ranked if nodes[i]['paper_id'] == pid), None)
            if match_index is None:
                match_index = next((i for i in dense_all if nodes[i]['paper_id'] == pid), None)
            if match_index is not None:
                add(match_index, max(1, 1600 // len(target)))
    for index in ranked:
        if len(selected) >= (6 if resolution == 'section' else 10):
            break
        add(index)
    prior = 'table' if table_anchors else 'overview' if structural_prior else 'method' if has_method_anchor else None
    return selected, used, excerpts, truncations, table_context_map, prior


def search_corpus(db_ctx, embedder, load_papers, question: str, paper_ids=None, strategy='adaptive'):
    """Execute dense, hybrid, or adaptive retrieval with existing budgets and trace fields."""
    started = time.perf_counter()
    if not isinstance(question, str) or len(question) > 1200:
        raise InputError('Ask a question between 1 and 1200 characters.')
    interpreted = normalize_question(question)
    if not re.search(r'\w', interpreted):
        raise InputError('Ask a question between 1 and 1200 characters.')
    if strategy not in {'dense', 'hybrid', 'adaptive'}:
        raise InputError('Unknown retrieval strategy.')
    papers = load_papers()
    known = {p['id'] for p in papers}
    if paper_ids and not set(paper_ids) <= known:
        raise InputError('One or more selected papers no longer exist.')
    if not papers:
        raise InputError('Upload at least one paper first.')
    target = set(paper_ids or [])
    if not target:
        target = {p['id'] for p in papers if any(re.search(r'(?<!\w)' + re.escape(alias) + r'(?!\w)', interpreted)
                  for alias in (normalize_question(a) for a in p['aliases']) if len(alias) >= 3)}
    allowed = target or known
    broad = broad_question(interpreted)
    resolution = 'section' if strategy == 'adaptive' and broad else 'paragraph'
    with db_ctx() as db:
        rows = db.execute('SELECT metadata,vector FROM nodes ORDER BY rowid').fetchall()
        nodes = [json.loads(row[0]) for row in rows]
        vectors = np.vstack([np.frombuffer(row[1], dtype=np.float32) for row in rows])
        embedding_start = time.perf_counter()
        query = embedder.encode([interpreted], query=True)[0]
        embedding_ms = (time.perf_counter() - embedding_start) * 1000
        candidates = [i for i, n in enumerate(nodes) if n['paper_id'] in allowed and n['level'] == resolution]
        coarse_count, fallback = 0, None
        if strategy == 'adaptive' and not broad:
            candidates, coarse_count, fallback = _narrow_adaptive(nodes, vectors, query, allowed, interpreted, candidates)
        dense_start = time.perf_counter()
        dense_all = sorted(candidates, key=lambda i: -float(vectors[i] @ query))
        dense = dense_all[:60]
        dense_ms = (time.perf_counter() - dense_start) * 1000
        lexical_start = time.perf_counter()
        terms = question_terms(interpreted)
        match = ' OR '.join('"' + t + '"' for t in terms)
        candidate_set = set(candidates)
        indices = {n['id']: i for i, n in enumerate(nodes) if i in candidate_set}
        lexical = []
        if strategy != 'dense' and match and indices:
            eligible = list(indices)
            placeholders = ','.join('?' for _ in eligible)
            lexical = [indices[r[0]] for r in db.execute(
                f'SELECT id FROM search WHERE search MATCH ? AND id IN ({placeholders}) ORDER BY bm25(search,0,1,2,2) LIMIT 60',
                [match, *eligible])]
        lexical_ms = (time.perf_counter() - lexical_start) * 1000 if strategy != 'dense' else 0.0
    ranked = dense if strategy == 'dense' else rrf([dense, lexical])
    if strategy == 'adaptive' and not re.search(r'\bprompts?|instructions?|annotation\b', interpreted):
        ranked.sort(key=lambda i: bool(re.search(r'prompt|annotation instructions', nodes[i]['section'], re.I)))
    selected, used, excerpts, truncations, table_context_map, prior = _select_evidence(
        nodes, vectors, query, allowed, target, interpreted, strategy, resolution, candidates, ranked, dense_all,
    )
    evidence = [dict(nodes[i], text=excerpts[i], citation_id=f'E{j + 1}',
                     dense_rank=dense_all.index(i) + 1 if i in dense_all else None,
                     lexical_rank=lexical.index(i) + 1 if i in lexical else None) for j, i in enumerate(selected)]
    selected_ids = {nodes[index]['id']: evidence[position]['citation_id'] for position, index in enumerate(selected)}
    for position, index in enumerate(selected):
        evidence[position]['context_ids'] = [selected_ids[nodes[context]['id']] for context in table_context_map.get(index, [])
                                              if context != index and nodes[context]['id'] in selected_ids]
    return {
        'evidence': evidence,
        'trace': {
            'strategy': strategy, 'resolution': resolution, 'interpreted_query': interpreted, 'query_terms': terms,
            'structural_prior': prior,
            'routing_reason': 'Overview or comparison phrasing benefits from section context.' if broad else 'Focused question uses paragraph evidence.',
            'reason': 'Broad question: original section windows.' if resolution == 'section' else 'Focused question: original paragraphs.',
            'total_nodes': len(nodes), 'coarse_vectors_scored': coarse_count, 'fine_vectors_scored': len(candidates),
            'requested_papers': sorted(target), 'covered_papers': sorted({n['paper_id'] for n in evidence}),
            'missing_papers': sorted(target - {n['paper_id'] for n in evidence}), 'coverage_truncations': truncations,
            'evidence_words': used, 'fallback': fallback, 'embedding_ms': round(embedding_ms, 2),
            'dense_ms': round(dense_ms, 2), 'lexical_ms': round(lexical_ms, 2),
            'total_ms': round((time.perf_counter() - started) * 1000, 2),
        },
    }
