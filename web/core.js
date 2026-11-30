export const $ = id => document.getElementById(id);
export const state = {papers: [], sessions: [], session: null, busy: false, processing: false, uncertain: false};
export function el(tag, text, cls) {
  const node = document.createElement(tag);
  if (text !== undefined) node.textContent = text;
  if (cls) node.className = cls;
  return node;
}
export async function api(path, options = {}) {
  const response = await fetch(path, options);
  let data;
  try {
    data = await response.json();
  } catch {
    throw new Error('The server returned an unreadable response. Refresh to check saved progress.');
  }
  if (!response.ok) {
    const error = new Error(data.error || data.detail || 'Request failed. Refresh to check saved progress.');
    if (data.status === 'failed' && data.session_id) {
      error.message = data.error || 'This turn failed. Retry it explicitly.';
      error.turn = data;
    }
    error.status = response.status;
    throw error;
  }
  return data;
}
export function jsonRequest(method, body) {
  return {method, headers: {'Content-Type': 'application/json'}, body: JSON.stringify(body)};
}
export function showError(error) {
  $('error').textContent = error.message;
  $('error').hidden = false;
}
export function controls() {
  for (const node of document.querySelectorAll('[data-mutate]')) {
    node.disabled = state.busy || state.processing || state.uncertain;
  }
  $('ask-form').setAttribute('aria-busy', String(state.busy || state.processing));
}
export function setBusy(value, message) {
  state.busy = value;
  controls();
  if (message) $('research-status').textContent = message;
  $('research-status').classList.toggle('busy', value || state.processing);
}
export function scrollToNode(node) {
  const reduced = matchMedia('(prefers-reduced-motion: reduce)').matches;
  node.scrollIntoView({behavior: reduced ? 'instant' : 'smooth', block: 'nearest'});
}
export function available(paperId, flag) {
  return flag !== false && state.papers.some(p => p.id === paperId);
}
export function showView(name) {
  for (const view of ['research', 'evaluation']) {
    $(`${view}-view`).hidden = view !== name;
    $(`${view}-tab`).classList.toggle('active', view === name);
    $(`${view}-tab`).setAttribute('aria-pressed', String(view === name));
  }
}
export function downloadNote(result, title) {
  const lines = [`# ${title || result.question || 'Research note'}`, ''];
  if (result.reply) lines.push(result.reply, '');
  for (const claim of result.claims || []) {
    const role = claim.role === 'proposal' ? 'Proposed, untested experiment' : claim.kind === 'inference' ? 'Analysis' : 'Reported finding';
    lines.push(`**${role}:** ${claim.text}`, '');
    for (const ref of claim.evidence || []) {
      lines.push(`- [${ref.id}] ${ref.title}, PDF p. ${(ref.pages || []).join(', ')}: “${ref.quote}”`);
    }
    lines.push('');
  }
  lines.push('## Evidence limits', ...(result.limitations || []).map(t => `- ${t}`));
  lines.push('', result.verification_note || 'AI support review is fallible. Inspect the original sources.');
  const url = URL.createObjectURL(new Blob([lines.join('\n')], {type: 'text/markdown'}));
  const link = el('a');
  link.href = url;
  link.download = `literaturelab-${(result.id || 'note').slice(0, 8)}.md`;
  link.click();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}
