"""Source-span extraction, page provenance, and claim grounding checks."""
import re

from .common import normalize


def source_spans(text):
    """Stable, original-text spans: models select IDs instead of transcribing quotations."""
    spans = []
    for sentence in re.split(r'(?<=[.!?])\s+(?=[A-Z(])', normalize(text)):
        words = sentence.split()
        spans.extend(' '.join(words[i:i + 35]) for i in range(0, len(words), 35))
    return spans


def expand_references(claims, evidence):
    sources = {n['citation_id']: source_spans(n['text']) for n in evidence}
    expanded = []
    for claim in claims:
        refs = []
        for ref in claim['evidence']:
            if 'span' not in ref:
                refs.append(ref)
                continue
            spans = sources.get(ref['id'], [])
            index = ref['span']
            quote = spans[index] if isinstance(index, int) and 0 <= index < len(spans) else ''
            refs.append({'id': ref['id'], 'quote': quote})
        expanded.append(dict(claim, evidence=refs))
    return expanded


def numeric_values(text):
    canonical = normalize(text).translate(str.maketrans({'−': '-', '‑': '-', '–': '-', '‐': '-'}))
    canonical = re.sub(r'(?<=\d),(?=\d{3}(?:\D|$))', '', canonical)
    return {float(value) for value in re.findall(r'(?<![\w.])[+-]?(?:\d+(?:\.\d+)?|\.\d+)(?:[eE][+-]?\d+)?', canonical)}


def grounding_issue(text, refs, kind='reported'):
    quotes = ' '.join(ref['quote'] for ref in refs)
    purpose = re.search(r'\bto (?:avoid|prevent|eliminate)|\baims? to|\bdesigned to|\bintended to', quotes, re.I)
    guarantee = re.search(r'\b(?:avoids|prevents|eliminates|guarantees|ensures)\b', text, re.I)
    qualified = re.search(r'\b(?:aims?|designed|intended|seeks?|tries?|may|might|can help|could)\b', text, re.I)
    if purpose and guarantee and not qualified:
        return 'The cited passage describes a design goal, not an established guarantee.'
    quoted_numbers = numeric_values(quotes)
    allowed = set(quoted_numbers)
    if kind == 'inference' and re.search(r'\bgain\b|\bdifference\b|percentage points', text, re.I):
        # Only a stated subtraction is supported here; this is not a statistical inference engine.
        values = sorted(quoted_numbers)[:40]
        allowed.update(round(a - b, 10) for a in values for b in values)
    if any(not any(abs(number - value) <= max(1e-9, abs(number) * 1e-7) for value in allowed)
           for number in numeric_values(text)):
        return 'A numerical assertion is absent from the cited spans and is not a supported difference.'
    threshold_pattern = r'(>=|<=|≥|≤|>|<|at least|at most|more than|less than)\s*(\d+(?:\.\d+)?)'

    def thresholds(value):
        names = {'≥': '>=', 'at least': '>=', '≤': '<=', 'at most': '<=', 'more than': '>', 'less than': '<'}
        return {(names.get(op.lower(), op), float(number)) for op, number in re.findall(threshold_pattern, value, re.I)}

    if not thresholds(text) <= thresholds(quotes):
        return 'The cited values do not establish the asserted numerical threshold.'
    if (re.search(r'\bretrieval (performance|quality|accuracy|recall)\b', text, re.I)
            and not re.search(r'\bretrieval (performance|quality|accuracy|recall)\b', quotes, re.I)
            and re.search(r'\baccuracy\b|\bF1\b|exact.match', quotes, re.I)):
        return 'The cited QA metric does not directly establish retrieval quality.'
    timing = r'latency|runtime|\bspeed\b|\bfaster\b|\bslower\b|inference time'
    if re.search(timing, text, re.I) and re.search(
            r'not (?:\w+\s+){0,3}clear|uncertain|unknown|not measur|do not report', quotes, re.I):
        quantity = r'(?:retrieval latency|runtime|inference time|execution time)'
        proposal = kind == 'inference' and re.fullmatch(
            r'(?:(?:i|we) (?:recommend|propose|suggest) (?:measuring|benchmarking) |'
            r'(?:a|the) (?:useful )?(?:next |future )?experiment (?:would|could|should) (?:measure|benchmark) )' + quantity +
            r'(?: to (?:assess|evaluate|characterise|characterize) ' + quantity + r')?'
            r'(?: under (?:identical|controlled) conditions)?[.!]?', normalize(text), re.I)
        if proposal:
            return None
        for clause in re.split(r'[.;!?]|\b(?:but|yet|however|although|whereas|and|so)\b', text, flags=re.I):
            if not re.search(timing, clause, re.I):
                continue
            caution = re.search(r'unclear|unknown|uncertain|cannot|not (?:establish|prove|report|measur)|'
                                r'no (?:evidence|measurements?)|neither\b.{0,60}\bmeasur', clause, re.I)
            positive = re.search(r'\b(?:faster|slower|comparable|lower|higher|low|high)\b', clause, re.I)
            denied = re.search(r'(?:cannot|not) (?:establish|prove|show|demonstrate|imply)|no evidence', clause, re.I)
            if not caution or (positive and not denied) or re.search(r'not (?:unknown|uncertain)', clause, re.I):
                return 'The cited source expresses timing uncertainty; it cannot establish this positive performance claim.'
    return None


def locate_quote_pages(source, quote):
    """Map an exact quote to original blocks, including a quote crossing a block boundary."""
    spans = source.get('spans')
    if not spans:
        return source['pages'] if len(source['pages']) == 1 else []
    parts = [normalize(span['text']).casefold() for span in spans]
    joined = ' '.join(parts)
    needle = normalize(quote).casefold()
    offsets, cursor = [], 0
    for part, span in zip(parts, spans):
        offsets.append((cursor, cursor + len(part), span['pages']))
        cursor += len(part) + 1
    pages, start = set(), 0
    while True:
        position = joined.find(needle, start)
        if position < 0:
            break
        end = position + len(needle)
        pages.update(page for left, right, ids in offsets if left < end and right > position for page in ids)
        start = position + 1
    return sorted(pages)


def validate_claims(claims, evidence):
    by_id = {node['citation_id']: node for node in evidence}
    accepted, rejected = [], []
    for claim in claims[:10]:
        refs, reason = [], None
        if not claim.get('text', '').strip() or len(claim['text']) > 1600 or not claim.get('evidence'):
            reason = 'Claim lacks text or supporting references.'
        requested_refs = list(claim.get('evidence', []))
        included = {(ref.get('id'), ref.get('quote')) for ref in requested_refs}
        for ref in list(requested_refs):
            for context_id in by_id.get(ref.get('id'), {}).get('context_ids', []):
                context = by_id.get(context_id)
                spans = source_spans(context['text']) if context else []
                if spans and (context_id, spans[0]) not in included:
                    requested_refs.append({'id': context_id, 'quote': spans[0]})
                    included.add((context_id, spans[0]))
        for ref in requested_refs:
            source = by_id.get(ref.get('id'))
            quote = normalize(ref.get('quote', ''))
            if source is None:
                reason = 'Unknown evidence identifier.'
            elif len(quote) < 12 or len(quote.split()) > 45 or quote.casefold() not in normalize(source['text']).casefold():
                reason = 'Supporting quote is absent from the source or outside the quote budget.'
            else:
                quote_pages = locate_quote_pages(source, quote)
                if not quote_pages:
                    reason = 'The quoted passage could not be located on its original PDF pages.'
                    continue
                refs.append({'id': ref['id'], 'quote': quote, 'node_id': source['id'], 'paper_id': source['paper_id'],
                             'title': source['title'], 'section': source['section'], 'pages': quote_pages})
        if not reason:
            reason = grounding_issue(claim['text'], refs, claim.get('kind', 'reported'))
        if reason:
            rejected.append({'text': claim.get('text', ''), 'reason': reason, 'evidence': claim.get('evidence', [])})
        else:
            accepted.append({'kind': claim.get('kind', 'reported'), 'text': claim['text'].strip(), 'evidence': refs})
    return accepted, rejected
