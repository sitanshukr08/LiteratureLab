"""Pure validation, availability projection, failure codes, and bounded-history helpers."""
import json

from .common import InputError

MAX_HISTORY_MESSAGES = 8
MAX_HISTORY_WORDS = 2000

FAILURE_MESSAGES = {
    'provider_unavailable': 'The generation provider is currently unavailable. Retry later.',
    'provider_quota': 'Provider free-tier quota reached. Wait and retry.',
    'provider_auth': 'Provider authentication failed. Check local configuration and restart.',
    'provider_timeout': 'Provider request timed out. Check internet access and retry.',
    'provider_refusal': 'The provider declined this request.',
    'provider_schema': 'The provider rejected the structured request schema.',
    'provider_invalid': 'The provider returned an invalid structured response.',
    'source_unavailable': 'A selected source is no longer available.',
    'interrupted': 'Interrupted by application restart. Retry this turn.',
    'internal_error': 'Request could not be completed. Retry this turn.',
}


def project_result(result_json: str | None, available_ids: set[str]) -> dict | None:
    if not result_json:
        return None
    result = json.loads(result_json)
    for claim in result.get('claims', []):
        for ref in claim.get('evidence', []):
            pid = ref.get('paper_id')
            if pid is not None:
                ref['source_available'] = pid in available_ids
    for node in result.get('evidence', []):
        pid = node.get('paper_id')
        if pid is not None:
            node['source_available'] = pid in available_ids
    return result


def validate_context(context: dict, allowed_paper_ids: set[str]) -> dict:
    if not isinstance(context, dict) or not set(context) <= {'referent_paper_ids', 'pending'}:
        raise InputError('Invalid session context structure.')
    referents = context.get('referent_paper_ids', [])
    if not isinstance(referents, list) or not all(isinstance(p, str) and p in allowed_paper_ids for p in referents):
        raise InputError('Retained paper references must stay within the active session scope.')
    pending = context.get('pending')
    if pending is not None and not isinstance(pending, (str, dict)):
        raise InputError('Invalid pending clarification metadata.')
    return {'referent_paper_ids': list(dict.fromkeys(referents)), 'pending': pending}


def safe_error_message(error_code: str) -> str:
    if isinstance(error_code, str) and error_code in FAILURE_MESSAGES:
        return FAILURE_MESSAGES[error_code]
    return FAILURE_MESSAGES['internal_error']


def bounded_history_window(turns: list[dict], max_messages: int = MAX_HISTORY_MESSAGES,
                           max_words: int = MAX_HISTORY_WORDS, turn_filter=None) -> list[dict]:
    msg_cap = min(max(1, int(max_messages)), MAX_HISTORY_MESSAGES)
    word_cap = min(max(1, int(max_words)), MAX_HISTORY_WORDS)
    messages = []
    for turn in turns:
        if turn['status'] != 'completed':
            continue
        messages.append(({'role': 'user', 'content': turn['message']}, turn))
        result = turn.get('result') or {}
        claims = [c.get('text', '') for c in result.get('claims', []) if c.get('text')]
        reply = result.get('reply') or (' '.join(claims) if claims else '')
        if reply.strip():
            messages.append(({'role': 'assistant', 'content': reply.strip()}, turn))
    window, words = [], 0
    for msg, turn in reversed(messages):
        count = len(msg['content'].split())
        if len(window) >= msg_cap or (window and words + count > word_cap) or count > word_cap:
            break
        window.append((msg, turn))
        words += count
    return [msg for msg, turn in reversed(window) if turn_filter is None or turn_filter(turn)]


def _title_list(ids, papers):
    titles = [p['title'] for p in papers if p['id'] in ids]
    return ', '.join(titles[:5])
