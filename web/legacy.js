import {$, state, el, api, showError, showView, setBusy} from './core.js';
import {clearEvidence, renderResult} from './render.js';

export async function loadHistory() {
  const notes = await api('/api/history');
  $('history').replaceChildren();
  if (!notes.length) $('history').append(el('p', 'No standalone research notes saved.', 'small muted'));
  for (const note of notes) {
    const button = el('button', note.question);
    button.title = note.question;
    button.dataset.mutate = '';
    button.addEventListener('click', async () => {
      if (state.busy || state.processing || state.uncertain) return;
      setBusy(true, 'Opening the legacy note…');
      try {
        const result = await api(`/api/history/${encodeURIComponent(note.id)}`);
        showView('research');
        clearEvidence();
        $('messages').hidden = true;
        $('welcome').hidden = true;
        const target = $('legacy-note');
        target.replaceChildren(el('p', 'LEGACY STANDALONE NOTE', 'eyebrow'), el('h2', result.question));
        renderResult(result, target, result.question);
        target.hidden = false;
        $('research-status').textContent = 'Viewing a legacy note. Refresh or select a conversation to return.';
      } catch (error) { showError(error); }
      finally { setBusy(false, 'Legacy note opened or request finished. Select a conversation to return.'); }
    });
    $('history').append(button);
  }
}
export async function loadEvaluation() {
  showView('evaluation');
  const target = $('evaluation-content');
  target.replaceChildren(el('p', 'Loading historical recorded evidence…', 'muted'));
  try {
    const report = await api('/api/evaluation');
    target.replaceChildren();
    if (report.status === 'not-run') {
      target.append(el('p', 'No historical evaluation has been recorded. No evaluation was run by opening this view.', 'eval-note'));
      return;
    }
    target.append(el('p', report.scope || 'Historical recorded evidence', 'eval-note'));
    if (report.corpus) target.append(el('p', `${report.corpus.papers} papers · ${report.corpus.paragraphs} paragraphs · ${report.retrieval_cases} queries`, 'small muted'));
    const table = el('table', undefined, 'eval-table');
    const caption = el('caption', 'Recorded retrieval results');
    table.append(caption);
    const head = el('tr');
    for (const name of ['Retriever', 'Median ms', 'p95 ms', 'Paper coverage']) {
      const th = el('th', name);
      th.scope = 'col';
      head.append(th);
    }
    table.append(head);
    for (const [strategy, metrics] of Object.entries(report.strategies || {})) {
      const row = el('tr');
      for (const text of [strategy, metrics.median_ms, metrics.p95_ms, `${metrics.paper_coverage_percent}%`]) row.append(el('td', String(text)));
      table.append(row);
    }
    target.append(table, el('p', report.retrieval_note || '', 'eval-note'));
    for (const item of report.live_cases || []) {
      const row = el('article', undefined, 'eval-live');
      row.append(el('h3', item.question), el('p', item.error || `${item.claims} retained · ${item.rejected} withheld · ${item.seconds}s`));
      target.append(row);
    }
  } catch (error) { target.replaceChildren(el('p', error.message, 'error')); }
}
