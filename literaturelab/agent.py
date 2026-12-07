"""Contextual turn orchestration over the existing session and grounded synthesis pipeline."""
import re
import time

from pydantic import ValidationError

from .common import InputError
from .context import COMPARISON, CONTEXT_PAPER, ContextResolver, _paper_refs
from .grounding import validate_claims
from .providers import ProviderError, ProviderRouter
from .retrieval import normalize_question
from .session_helpers import bounded_history_window
from .synthesis import GUARD_VERSION


class TurnFailure(Exception):
    def __init__(self, turn, status):
        self.turn, self.status = turn, status


def _failure_code(error):
    """Classify only established safe provider statuses and fixed adapter messages."""
    if not isinstance(error, ProviderError):
        return 'internal_error'
    message = str(error)
    if error.status == 429:
        return 'provider_quota'
    if 'declined' in message:
        return 'provider_refusal'
    if 'rejected the structured schema' in message:
        return 'provider_schema'
    if 'invalid structured' in message or 'output limit' in message or 'complete answer' in message:
        return 'provider_invalid'
    if 'timed out' in message:
        return 'provider_timeout'
    if 'API key' in message or 'GEMINI_MODEL' in message or 'configured generation provider' in message:
        return 'provider_auth'
    return 'provider_unavailable'


def _failure_status(error):
    if isinstance(error, ProviderError):
        return error.status if error.status in {422, 429, 502, 503} else 502
    return 502


class ResearchAgent:
    def __init__(self, corpus, sessions, engine):
        self.corpus, self.sessions, self.engine = corpus, sessions, engine
        self.resolver = ContextResolver()

    def submit(self, session_id, message):
        turn = self.sessions.begin_turn(session_id, message)
        return self._process(turn)

    def retry(self, session_id):
        turn = self.sessions.retry_last_turn(session_id)
        return self._process(turn)

    def _available(self):
        with self.corpus.db() as db:
            return self.sessions._available_ids_in_db(db)

    def _valid_evidence(self, result, ids, *, legacy=False):
        evidence = result.get('evidence', [])
        nodes = {n['id']: n for n in self.corpus.nodes()}
        if not evidence or not set(ids) <= self._available():
            return False
        for item in evidence:
            node = nodes.get(item.get('id'))
            if (not node or node['paper_id'] not in ids or
                    item.get('paper_id') != node['paper_id'] or
                    item.get('text', '') not in node['text'] or
                    not set(item.get('pages', [])) <= set(node['pages'])):
                return False
        claims = result.get('claims', [])
        originals = [dict(item, spans=nodes[item['id']].get('spans')) for item in evidence]
        checked, rejected = validate_claims(claims, originals, legacy=legacy)
        return (bool(claims) and all(c.get('kind', 'reported') in {'reported', 'inference'} for c in claims)
                and len(checked) == len(claims) and not rejected)

    def _inspect(self, session, ids):
        prior = [t for t in session['turns'][-5:-1] if t['status'] == 'completed'
                 and t['outcome'] in {'answer', 'partial', 'inspect'} and t.get('result', {}).get('claims')]
        for turn in reversed(prior):
            result = turn['result']
            used = {ref['paper_id'] for claim in result['claims'] for ref in claim['evidence']}
            if ids and not used <= set(ids):
                continue
            if used - set(session['available_paper_ids']):
                reply = ('The original supporting source was removed. Restore it before inspection.'
                         if used - self._available()
                         else 'The earlier source is outside this session selection. Select it again to inspect it.')
                return {'outcome': 'clarify', 'result': {'claims': [], 'reply': reply}}
            cited_ids = {ref['id'] for claim in result['claims'] for ref in claim['evidence']}
            displayed = {'claims': result['claims'],
                         'evidence': [e for e in result['evidence'] if e['citation_id'] in cited_ids],
                         'reply': 'These are the original passages supporting the earlier answer.'}
            if not self._valid_evidence(displayed, used):
                if result.get('guard_version') == GUARD_VERSION or not self._valid_evidence(displayed, used, legacy=True):
                    return {'outcome': 'abstain', 'result': {
                        'claims': [], 'reply': 'The original supporting passage cannot be revalidated.'}}
                displayed.update(legacy_evidence=True, reply='Legacy evidence. Open the original PDF pages.',
                                 verification_note='The saved excerpt may join separate blocks and is not a verified continuous quotation.')
            return {'outcome': 'inspect', 'result': displayed, 'paper_ids': list(used)}
        return {'outcome': 'clarify', 'result': {
            'claims': [], 'reply': 'Which earlier answer would you like to inspect?'}}

    def _finish(self, turn, decision, outcome, result, query=None):
        context = {'referent_paper_ids': decision['paper_ids'], 'pending': decision.get('pending')}
        if (decision['action'] != 'research' and outcome not in {'answer', 'partial', 'inspect'}) or (outcome == 'inspect' and decision.get('preserve_referents')):
            session = self.sessions.get_session(turn['session_id'])
            current = session['context']
            context['referent_paper_ids'] = current.get('referent_paper_ids', [])
            lost = session.get('unavailable_referent_paper_ids', [])
            if not context['pending']:
                context['pending'] = ({'query': '', 'candidate_paper_ids': lost, 'reason': 'unavailable'}
                                      if lost else current.get('pending'))
        with self.corpus.lock:
            if outcome in {'answer', 'partial', 'inspect'} and result.get('claims'):
                if not self._valid_evidence(result, decision['paper_ids'], legacy=outcome == 'inspect' and result.get('legacy_evidence', False)):
                    raise InputError('A selected source is no longer available.')
            return self.sessions.complete_turn(turn['session_id'], turn['id'], expected_attempt=turn['attempt'],
                                               outcome=outcome, result=result, resolved_query=query, context=context)

    def _nonresearch(self, turn, session, decision):
        action = decision['action']
        if action == 'inspect':
            preserve = not decision['paper_ids']
            inspected = self._inspect(session, decision['paper_ids'])
            if inspected.get('paper_ids'):
                decision = dict(decision, paper_ids=inspected['paper_ids'], preserve_referents=preserve)
            return self._finish(turn, decision, inspected['outcome'], inspected['result'])
        return self._finish(turn, decision, action,
                            {'claims': [], 'reply': decision['reply']})

    def _research(self, turn, decision, chosen, attempts, started, papers):
        ids = decision['paper_ids']
        allowed = set(turn['scope']['paper_ids'])
        if not ids or not set(ids) <= allowed:
            raise InputError('Contextual source scope is unavailable.')
        with self.corpus.lock:
            if not set(ids) <= self._available():
                raise InputError('A selected source is no longer available.')
            retrieval = self.corpus.search(decision['query'], ids, turn['scope']['strategy'])
        if any(node['paper_id'] not in ids for node in retrieval['evidence']):
            raise InputError('Contextual source scope is unavailable.')
        draft, accepted, rejected, usage = self.engine._generate_and_review(
            chosen, decision['query'], retrieval['evidence'],
            task={'original_message': turn['message'], 'resolved_question': decision['query'],
                  'request': decision.get('task', decision['query'])})
        attempts.append({'provider': chosen.name, 'model': chosen.model, 'outcome': 'completed'})
        result = self.engine._assemble_result(decision['query'], retrieval, chosen, draft, accepted,
                                               rejected, usage, attempts, turn['scope']['provider'],
                                               started, papers)
        result['task'] = decision.get('task', decision['query'])
        if len(ids) > 1 and re.search(r'\b(?:compar\w*|difference|which (?:\w+\s+){0,3}did better|better than|worse than)\b', (turn['message'] + ' ' + decision['query']), re.I):
            cited = {ref['paper_id'] for claim in accepted for ref in claim['evidence']}
            missing = set(ids) - cited
            if missing:
                titles = [p['title'] for p in papers if p['id'] in missing]
                result['limitations'].append('No supported claim was established for: ' + '; '.join(titles))
                result['insufficient_evidence'] = True
        outcome = 'partial' if accepted and result['insufficient_evidence'] else 'answer' if accepted else 'abstain'
        return self._finish(turn, decision, outcome, result, decision['query'])

    def _relevant_history(self, session, message, papers):
        scope = set(session['available_paper_ids'])
        normal = normalize_question(message)
        refs = _paper_refs(normal, papers)
        named = set().union(*refs.values()) & scope
        retained = set(session['context'].get('referent_paper_ids', [])) & scope
        pending = session['context'].get('pending')
        if isinstance(pending, dict) and pending.get('reason') == 'unavailable':
            retained |= set(pending.get('candidate_paper_ids', [])) & scope
        if len(named) == 1 and re.search(COMPARISON, normal) and re.search(CONTEXT_PAPER, normal):
            named |= retained
        target = named or retained or scope

        def relevant(prior):
            if prior['outcome'] in {'answer', 'partial', 'inspect'}:
                claims = (prior.get('result') or {}).get('claims', [])
                cited = {ref.get('paper_id') for claim in claims for ref in claim.get('evidence', [])}
                historical_scope = set(prior['scope'].get('paper_ids', []))
                return bool(cited and cited <= historical_scope and cited <= target)
            return prior['outcome'] in {'social', 'redirect'}

        return bounded_history_window(session['turns'], turn_filter=relevant)

    def _process(self, turn):
        started, attempts = time.perf_counter(), []
        try:
            with self.engine.lock:
                session = self.sessions.get_session(turn['session_id'])
                papers = self.corpus.papers()
                history = self._relevant_history(session, turn['message'], papers)
                direct = self.resolver.resolve(turn['message'], session, papers, history)
                if direct and direct['action'] not in {'research'}:
                    return self._nonresearch(turn, session, direct)
                router = self.engine.provider
                candidates = router.candidates(turn['scope']['provider']) if isinstance(router, ProviderRouter) else [router]
                for index, chosen in enumerate(candidates):
                    try:
                        decision = direct or self.resolver.resolve(
                            turn['message'], session, papers, history, chosen)
                        if decision['action'] != 'research':
                            return self._nonresearch(turn, session, decision)
                        return self._research(turn, decision, chosen, attempts, started, papers)
                    except ValidationError as exc:
                        raise ProviderError('Provider returned an invalid structured decision.', 502) from exc
                    except ProviderError as exc:
                        attempts.append({'provider': chosen.name, 'model': chosen.model,
                                         'outcome': 'failed', 'status': exc.status,
                                         'provider_http_status': getattr(chosen, 'last_http_status', None)})
                        if not exc.fallback_allowed or index == len(candidates) - 1:
                            raise
        except Exception as exc:
            code = 'source_unavailable' if isinstance(exc, InputError) else _failure_code(exc)
            failed = self.sessions.fail_turn(turn['session_id'], turn['id'], code,
                                             expected_attempt=turn['attempt'])
            raise TurnFailure(failed, 503 if code == 'source_unavailable' else _failure_status(exc)) from exc
