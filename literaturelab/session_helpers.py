"""Pure validation, availability projection, and bounded-history helpers for sessions."""
import json
import re

from .common import InputError

MAX_HISTORY_MESSAGES = 8
MAX_HISTORY_WORDS = 2000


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


def safe_error_message(error: str) -> str:
    if not isinstance(error, str) or not error.strip():
        raise InputError('Failure message must be a non-empty string.')
    cleaned = re.sub(r'[\r\n\t]+', ' ', error).strip()
    if re.search(r'Traceback \(most recent call last\)|gsk_[A-Za-z0-9_-]+|AQ\.[A-Za-z0-9._-]+', cleaned):
        raise InputError('Failure message must be user-safe without tracebacks or credentials.')
    return cleaned[:400]


def bounded_history_window(turns: list[dict], max_messages: int = MAX_HISTORY_MESSAGES,
                           max_words: int = MAX_HISTORY_WORDS) -> list[dict]:
    msg_cap = min(max(1, int(max_messages)), MAX_HISTORY_MESSAGES)
    word_cap = min(max(1, int(max_words)), MAX_HISTORY_WORDS)
    messages = []
    for turn in turns:
        if turn['status'] != 'completed':
            continue
        messages.append({'role': 'user', 'content': turn['message']})
        result = turn.get('result') or {}
        claims = [c.get('text', '') for c in result.get('claims', []) if c.get('text')]
        reply = result.get('reply') or (' '.join(claims) if claims else '')
        if reply.strip():
            messages.append({'role': 'assistant', 'content': reply.strip()})
    window, words = [], 0
    for msg in reversed(messages):
        count = len(msg['content'].split())
        if len(window) >= msg_cap or (window and words + count > word_cap) or count > word_cap:
            break
        window.append(msg)
        words += count
    return list(reversed(window))
