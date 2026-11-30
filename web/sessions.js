import {$, state, el, api, jsonRequest, showError, setBusy, controls, showView, scrollToNode} from './core.js';
import {clearEvidence, renderMessages} from './render.js';

let refreshTimer;
export function sessionLabel(session) {
  const first = session.turns?.[0]?.message;
  return first ? first.slice(0, 65) : `Conversation · ${new Date(session.created).toLocaleDateString(undefined, {month: 'short', day: 'numeric'})} · ${session.id.slice(0, 4)}`;
}
export async function loadSessions() {
  state.sessions = await api('/api/sessions');
  $('session-count').textContent = state.sessions.length;
  $('sessions').replaceChildren();
  if (!state.sessions.length) $('sessions').append(el('p', 'No conversations yet.', 'small muted'));
  for (const session of state.sessions) {
    const selected = session.id === state.session?.id;
    const button = el('button', undefined, 'session-button');
    const label = selected ? sessionLabel(state.session) : sessionLabel(session);
    button.append(el('span', label), el('small', `${session.turn_count} turns · ${session.paper_ids.length} sources`));
    button.title = label;
    button.setAttribute('aria-current', String(selected));
    button.dataset.mutate = '';
    button.addEventListener('click', () => selectSession(session.id));
    $('sessions').append(button);
  }
  controls();
}
function syncSession() {
  const session = state.session;
  state.processing = session.turns.some(t => t.status === 'processing');
  $('conversation-title').textContent = sessionLabel(session);
  $('session-meta').textContent = `${session.turns.length} saved turns · ${session.available_paper_ids.length} available sources · Saved locally`;
  if (session.unavailable_paper_ids.length) $('session-meta').textContent += ` · ${session.unavailable_paper_ids.length} unavailable`;
  $('provider').value = session.provider;
  $('strategy').value = session.strategy;
  for (const input of document.querySelectorAll('.paper input')) input.checked = session.paper_ids.includes(input.value);
  $('selection-count').textContent = `${session.paper_ids.length} / 30 SELECTED`;
  $('messages').hidden = false;
  renderMessages(session);
  clearEvidence();
  controls();
  if (state.processing) {
    $('research-status').textContent = 'A saved request is in progress. Waiting for the server…';
    $('research-status').classList.add('busy');
    clearTimeout(refreshTimer);
    refreshTimer = setTimeout(refreshProcessing, 2000);
  }
}
async function refreshProcessing() {
  if (!state.processing) return;
  if (state.busy) {
    refreshTimer = setTimeout(refreshProcessing, 2000);
    return;
  }
  try {
    await reloadSession();
    if (!state.processing) setBusy(false, 'Saved request updated. Inspect the response below.');
  } catch (error) {
    state.processing = false;
    state.uncertain = true;
    setBusy(false, 'Status could not be refreshed. Use Refresh before submitting again.');
    showError(error);
  }
}
export async function reloadSession() {
  if (!state.session) return;
  state.session = await api(`/api/sessions/${state.session.id}`);
  state.uncertain = false;
  syncSession();
  await loadSessions();
}
export async function selectSession(id) {
  if (state.busy || state.processing || state.uncertain) return;
  setBusy(true, 'Opening saved conversation…');
  $('error').hidden = true;
  try {
    const session = await api(`/api/sessions/${encodeURIComponent(id)}`);
    state.session = session;
    clearTimeout(refreshTimer);
    try { localStorage.setItem('literaturelab.activeSession', id); } catch { /* Navigation preference only. */ }
    $('question').value = '';
    syncSession();
    await loadSessions();
    showView('research');
  } catch (error) { showError(error); }
  finally { setBusy(false, state.processing ? 'A saved request is in progress. Waiting for the server…' : 'Conversation opened. Continue where you left off.'); }
}
export async function newSession() {
  if (state.busy || state.processing || state.uncertain) return;
  setBusy(true, 'Creating conversation…');
  $('error').hidden = true;
  try {
    const session = await api('/api/sessions', jsonRequest('POST', {paper_ids: [], provider: 'auto', strategy: 'adaptive'}));
    state.busy = false;
    await selectSession(session.id);
    $('question').focus();
  } catch (error) {
    showError(error);
    setBusy(false, 'Conversation could not be created.');
  }
}
export async function changeSession(patch) {
  if (state.busy || state.processing || state.uncertain || !state.session) return;
  setBusy(true, 'Saving conversation preferences…');
  $('error').hidden = true;
  try {
    state.session = await api(`/api/sessions/${state.session.id}`, jsonRequest('PATCH', patch));
    syncSession();
    await loadSessions();
  } catch (error) {
    showError(error);
    try { await reloadSession(); } catch { state.uncertain = true; }
  } finally { setBusy(false, state.uncertain ? 'Saved state is unknown. Refresh before making changes.' : 'Conversation preferences saved or restored.'); }
}
export async function submitTurn(retry = false) {
  if (state.busy || state.processing || state.uncertain || !state.session) return;
  const message = $('question').value.trim();
  if (!retry && (!$('ask-form').reportValidity() || !message)) return;
  setBusy(true, retry ? 'Retrying the same saved turn…' : 'Waiting for the research response…');
  $('error').hidden = true;
  clearEvidence();
  const sessionId = state.session.id;
  const priorIds = new Set(state.session.turns.map(t => t.id));
  let saved = false;
  try {
    await api(`/api/sessions/${sessionId}/${retry ? 'retry' : 'messages'}`, jsonRequest('POST', retry ? {} : {message}));
    saved = true;
  } catch (error) {
    saved = Boolean(error.turn);
    showError(error);
  } finally {
    try {
      await reloadSession();
      const recovered = state.session.turns.some(t => !priorIds.has(t.id) && t.message === message);
      if (saved || recovered) $('question').value = '';
      const latest = $('messages').lastElementChild;
      if (latest) scrollToNode(latest);
    } catch (error) {
      state.processing = false;
      state.uncertain = true;
      showError(error);
    }
    setBusy(false, state.uncertain ? 'Saved state is unknown. Refresh before submitting again.' : state.processing ? 'The saved turn is still in progress. Waiting for the server…' : 'Conversation updated. Check the response and its evidence.');
  }
}
