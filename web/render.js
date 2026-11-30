import {$, state, el, available, scrollToNode, downloadNote} from './core.js';

export function clearEvidence() {
  $('evidence').replaceChildren(el('p', 'A citation is a starting point. Open one to read its original passage.', 'evidence-empty'));
  $('evidence-count').textContent = '0';
  $('evidence-context').textContent = 'Select a citation or inspect local retrieval.';
  $('trace-panel').hidden = true;
}
export function renderTrace(trace) {
  $('trace-content').replaceChildren();
  $('trace-panel').hidden = !trace;
  if (!trace) return;
  const grid = el('dl', undefined, 'trace-grid');
  const pairs = [
    ['Strategy', trace.strategy], ['Resolution', trace.resolution],
    ['Evidence words', trace.evidence_words], ['Sources covered', trace.covered_papers?.length],
    ['Embedding ms', trace.embedding_ms], ['Dense / lexical ms', `${trace.dense_ms ?? '—'} / ${trace.lexical_ms ?? '—'}`],
    ['Total retrieval ms', trace.total_ms], ['Interpreted query', trace.normalized_question]
  ];
  for (const [name, value] of pairs) {
    if (value !== undefined) grid.append(el('dt', name), el('dd', String(value)));
  }
  $('trace-content').append(grid, el('p', trace.reason || '', 'small muted'));
  if (trace.fallback) $('trace-content').append(el('p', trace.fallback, 'small muted'));
}
export function renderEvidence(result, label, reference = null) {
  const sources = result.evidence || [];
  $('evidence').replaceChildren();
  $('evidence-count').textContent = sources.length;
  $('evidence-context').textContent = label;
  let selected;
  for (const source of sources) {
    const card = el('article', undefined, 'evidence-card');
    card.tabIndex = -1;
    const refs = (result.claims || []).flatMap(c => c.evidence || []).filter(r => r.id === source.citation_id && r.paper_id === source.paper_id);
    const live = available(source.paper_id, source.source_available);
    card.append(el('span', `${source.citation_id || 'SOURCE'} / ${source.level || 'original passage'}`, 'eyebrow'));
    card.append(el('h3', source.title), el('p', `${source.section || 'Original source'} · PDF p. ${(source.pages || []).join(', ')}`, 'small muted'));
    for (const quote of new Set(refs.map(r => r.quote))) card.append(el('blockquote', quote));
    const details = el('details');
    details.append(el('summary', 'Read original passage'), el('p', source.text));
    card.append(details);
    const selectedRef = reference && reference.id === source.citation_id && reference.paper_id === source.paper_id;
    if (live && (!selectedRef || available(reference.paper_id, reference.source_available))) {
      const link = el('a', 'Open original PDF page ↗');
      const pages = selectedRef ? reference.pages : source.pages;
      link.href = `/api/papers/${encodeURIComponent(source.paper_id)}/pdf#page=${pages?.[0] || 1}`;
      link.target = '_blank';
      link.rel = 'noopener';
      card.append(link);
    } else card.append(el('p', 'Original source unavailable. Historical text is preserved.', 'unavailable small'));
    if (selectedRef) {
      details.open = true;
      card.classList.add('highlight');
      selected = card;
    }
    $('evidence').append(card);
  }
  if (!sources.length) $('evidence').append(el('p', 'No retrieved passages accompany this response.', 'evidence-empty'));
  renderTrace(result.trace);
  if (selected) {
    selected.focus({preventScroll: true});
    scrollToNode(selected);
    setTimeout(() => selected.classList.remove('highlight'), 2500);
  }
}
export function renderResult(result, target, label) {
  if (result.reply) target.append(el('p', result.reply, 'reply'));
  for (const claim of result.claims || []) {
    const section = el('div', undefined, 'claim');
    const role = claim.role === 'proposal' ? 'PROPOSED · UNTESTED' : claim.kind === 'inference' ? 'GROUNDED ANALYSIS' : 'REPORTED FINDING';
    section.append(el('span', role, 'claim-role'), el('p', claim.text));
    for (const ref of claim.evidence || []) {
      const live = available(ref.paper_id, ref.source_available);
      const button = el('button', `${ref.id} · p. ${(ref.pages || []).join(', ')}${live ? '' : ' · unavailable'}`, 'citation');
      button.title = `${ref.title}: ${ref.quote}`;
      button.type = 'button';
      button.addEventListener('click', () => renderEvidence(result, label, ref));
      section.append(button);
    }
    target.append(section);
  }
  const limits = result.limitations || [];
  if (limits.length || result.insufficient_evidence) {
    const box = el('div', undefined, 'limitations');
    box.append(el('strong', 'Evidence limits'));
    for (const text of limits) box.append(el('p', text));
    if (!limits.length) box.append(el('p', 'A complete answer is not established by the retrieved evidence.'));
    target.append(box);
  }
  const rejected = result.rejected_claims || [];
  if (rejected.length) {
    const details = el('details', undefined, 'withheld');
    details.append(el('summary', `${rejected.length} draft claim(s) withheld`));
    for (const item of rejected) details.append(el('p', `${item.text} — ${item.reason}`));
    target.append(details);
  }
  if (result.claims?.length) {
    target.append(el('p', result.verification_note || 'Original quotes establish provenance. AI support review can still make scientific mistakes.', 'verification-note'));
  }
  const actions = el('div', undefined, 'message-actions');
  if (result.evidence?.length) {
    const inspect = el('button', 'View evidence', 'text-button');
    inspect.addEventListener('click', () => renderEvidence(result, label));
    actions.append(inspect);
  }
  const exportButton = el('button', 'Export note ↓', 'text-button');
  exportButton.addEventListener('click', () => downloadNote(result, label));
  actions.append(exportButton);
  target.append(actions);
}
export function renderMessages(session) {
  $('messages').replaceChildren();
  $('legacy-note').hidden = true;
  $('welcome').hidden = session.turns.length > 0;
  session.turns.forEach((turn, index) => {
    const user = el('article', undefined, 'message user-message');
    user.append(el('h2', `YOU / ${String(turn.seq).padStart(2, '0')}`, 'message-label'), el('p', turn.message));
    const response = el('article', undefined, `message assistant-message outcome-${turn.outcome || turn.status}`);
    response.dataset.turnId = turn.id;
    const heading = el('div', undefined, 'message-heading');
    const titles = {answer: 'Research answer', partial: 'Partial answer', abstain: 'Evidence insufficient', clarify: 'A clarification', inspect: 'Original source inspection', social: 'LiteratureLab', redirect: 'Research workspace', failed: 'Request failed', processing: 'Request in progress'};
    heading.append(el('h2', titles[turn.outcome] || titles[turn.status] || 'Response', 'message-label'));
    heading.append(el('span', `TURN ${turn.seq} · ATTEMPT ${turn.attempt}`, 'small muted'));
    response.append(heading);
    if (turn.status === 'failed') {
      response.append(el('p', turn.error || 'This request failed.'));
      if (index === session.turns.length - 1) {
        const retry = el('button', 'Retry this turn', 'secondary');
        retry.dataset.mutate = '';
        retry.addEventListener('click', () => document.dispatchEvent(new Event('retry-turn')));
        response.append(retry);
      }
    } else if (turn.status === 'processing') {
      response.append(el('p', 'The server is processing this saved turn. Status will refresh; it will not be submitted again.'));
    } else {
      const result = turn.result || {};
      renderResult(result, response, `Turn ${turn.seq}: ${turn.message}`);
      if (result.model) response.append(el('p', `${result.provider || ''} · ${result.model}${result.duration_seconds !== undefined ? ` · ${result.duration_seconds}s` : ''}`, 'small muted'));
    }
    $('messages').append(user, response);
  });
}
