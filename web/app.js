import {$, state, el, api, jsonRequest, setBusy, showError, controls, showView} from './core.js';
import {renderEvidence, clearEvidence} from './render.js';
import {loadSessions, reloadSession, selectSession, newSession, changeSession, submitTurn} from './sessions.js';
import {loadHistory, loadEvaluation} from './legacy.js';

async function loadPapers() {
  state.papers = await api('/api/papers');
  $('paper-count').textContent = state.papers.length;
  $('papers').replaceChildren();
  if (!state.papers.length) $('papers').append(el('p', 'Your library begins with a paper.', 'small muted'));
  for (const paper of state.papers) {
    const row = el('div', undefined, 'paper');
    const checkbox = el('input');
    checkbox.type = 'checkbox';
    checkbox.value = paper.id;
    checkbox.id = `paper-${paper.id}`;
    checkbox.dataset.mutate = '';
    checkbox.checked = state.session?.paper_ids.includes(paper.id) || false;
    checkbox.addEventListener('change', () => {
      const ids = [...document.querySelectorAll('.paper input:checked')].map(n => n.value);
      if (ids.length > 30) {
        checkbox.checked = false;
        showError(new Error('Select at most 30 papers per conversation.'));
        return;
      }
      changeSession({paper_ids: ids});
    });
    const body = el('div', undefined, 'paper-body');
    const label = el('label');
    label.htmlFor = checkbox.id;
    label.append(el('span', paper.title, 'paper-title'), el('span', `${paper.pages} pages · ${paper.sections} sections`, 'paper-info'));
    const actions = el('div', undefined, 'paper-actions');
    const link = el('a', 'PDF ↗');
    link.href = `/api/papers/${encodeURIComponent(paper.id)}/pdf`;
    link.target = '_blank';
    link.rel = 'noopener';
    const remove = el('button', 'Remove', 'text-button');
    remove.dataset.mutate = '';
    remove.setAttribute('aria-label', `Remove ${paper.title}`);
    remove.addEventListener('click', () => removePaper(paper));
    actions.append(link, remove);
    body.append(label, actions);
    row.append(checkbox, body);
    $('papers').append(row);
  }
  controls();
}
async function removePaper(paper) {
  if (state.busy || state.processing || state.uncertain || !confirm(`Remove “${paper.title}” and its indexed evidence? Historical messages will be kept.`)) return;
  setBusy(true, 'Removing the original source…');
  try {
    await api(`/api/papers/${paper.id}`, {method: 'DELETE'});
    await loadPapers();
    await reloadSession();
    clearEvidence();
  } catch (error) {
    if (!error.status) state.uncertain = true;
    showError(error);
  }
  finally { setBusy(false, state.uncertain ? 'Removal state is unknown. Refresh before making changes.' : 'Library updated. Unavailable historical sources stay clearly marked.'); }
}
async function uploadPapers(event) {
  const files = [...event.target.files];
  if (!files.length || state.busy || state.processing) return;
  setBusy(true, 'Processing PDFs locally…');
  $('error').hidden = true;
  try {
    for (const file of files) {
      if (file.size > 20 * 1024 * 1024) throw new Error(`${file.name} exceeds the 20 MB limit.`);
      $('upload-status').textContent = `Indexing ${file.name}…`;
      const form = new FormData();
      form.append('file', file);
      const result = await api('/api/papers', {method: 'POST', body: form});
      $('upload-status').textContent = result.duplicate ? `${file.name} is already indexed.` : `Added ${file.name}. Select it to use it in this conversation.`;
    }
  } catch (error) {
    $('upload-status').textContent = 'Upload stopped. Previously indexed papers are preserved.';
    showError(error);
  } finally {
    try {
      await loadPapers();
      await reloadSession();
    } catch (error) {
      state.uncertain = true;
      showError(error);
    }
    event.target.value = '';
    setBusy(false, 'Library updated. Select sources for your conversation.');
  }
}
async function inspectRetrieval() {
  if (state.busy || state.processing || state.uncertain || !$('ask-form').reportValidity()) return;
  const ids = state.session?.available_paper_ids || [];
  if (!ids.length) {
    showError(new Error('Select at least one available paper to inspect retrieval.'));
    return;
  }
  setBusy(true, 'Searching the selected local originals…');
  $('error').hidden = true;
  try {
    const result = await api('/api/search', jsonRequest('POST', {
      question: $('question').value, paper_ids: ids, strategy: state.session.strategy
    }));
    renderEvidence(result, 'Local retrieval · not a conversation turn');
    $('trace-panel').open = true;
  } catch (error) { showError(error); }
  finally { setBusy(false, 'Local retrieval finished. No model was called.'); }
}
$('ask-form').addEventListener('submit', event => {
  event.preventDefault();
  submitTurn();
});
$('question').addEventListener('keydown', event => {
  if (event.key === 'Enter' && (event.ctrlKey || event.metaKey)) {
    event.preventDefault();
    $('ask-form').requestSubmit();
  }
});
$('retrieve').addEventListener('click', inspectRetrieval);
$('new-session').addEventListener('click', newSession);
$('clear-selection').addEventListener('click', () => changeSession({paper_ids: []}));
$('provider').addEventListener('change', () => changeSession({provider: $('provider').value}));
$('strategy').addEventListener('change', () => changeSession({strategy: $('strategy').value}));
$('upload').addEventListener('change', uploadPapers);
document.addEventListener('retry-turn', () => submitTurn(true));
$('research-tab').addEventListener('click', () => showView('research'));
$('evaluation-tab').addEventListener('click', loadEvaluation);
$('refresh').addEventListener('click', async () => {
  if (state.busy) return;
  setBusy(true, 'Refreshing saved state…');
  try {
    await loadPapers();
    await reloadSession();
    await loadHistory();
  } catch (error) { showError(error); }
  finally { setBusy(false, state.processing ? 'Saved request still processing…' : 'Saved state refreshed.'); }
});
async function initialize() {
  setBusy(true, 'Opening your local workspace…');
  try {
    const status = await api('/api/status');
    $('connection').textContent = status.key_configured ? 'Local workspace · Remote AI configured' : 'Local workspace · Provider not configured';
    await loadPapers();
    await loadSessions();
    await loadHistory();
    let active;
    try { active = localStorage.getItem('literaturelab.activeSession'); } catch { /* Optional preference. */ }
    state.busy = false;
    const existing = state.sessions.find(s => s.id === active) || state.sessions[0];
    if (existing) await selectSession(existing.id);
    else await newSession();
  } catch (error) {
    $('connection').textContent = 'Workspace could not be loaded';
    showError(error);
  } finally { setBusy(false, state.processing ? 'Saved request in progress…' : 'Choose your sources. Keep the conversation going.'); }
}
clearEvidence();
initialize();
