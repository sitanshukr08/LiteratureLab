# LiteratureLab — conversational agent behaviour
Revision 0.1 | Proposed design and evaluation contract | 28 November 2026

## Authority and scope
This is an engineering-lead planning artifact, not current repository behaviour or permission to implement. It supplements the internal SRS (FR-02–FR-08, NFR-01–02) and SDLC. Baseline: remote main `59cb409a26459815ba5616b6e449b1dea7eb4307`, current local checkout and Stage 0 results still unverified. Read actual `SPEC.md`, `CONSTRAINTS.md`, existing tests and applicable agent instructions before implementation. Existing one-shot API behaviour, SQLite data, citation guards and provider rules remain unchanged. Single-user local English text-based PDFs; no model training, external search, extra provider or agent framework. ColPali is outside this core evaluation.

## Conversation contract
- Sound like a helpful research assistant, not a search engine. Answer the actual question first, in ordinary English. Adapt detail to the user. Explain technical terms briefly; do not criticise typos or demand perfect grammar.
- Scientific statements require original-paper evidence; conversation history can resolve intent but cannot establish a fact. A user's correction of a *referent* changes context; a user's correction of a *scientific fact* must be checked against the source. Never cite an assistant's own earlier answer as the paper.
- Do not ask for information already clear from the session. When the paper or topic really is ambiguous, ask one specific question. Preserve the pending question so a short reply (e.g. “Beacon”) resolves it.
- Keep explicit session paper selection authoritative. An empty selection means no sources for the contextual agent; ask for upload/selection on a research request. Existing one-shot /api/search and /api/ask behaviour is unaffected. A paper name in chat cannot automatically add a paper outside the selection. Explicit validated source selection changes may update scope, invalidate incompatible referents and preserve the user's task when meaningful.
- Preserve original input and distinguish it from the resolved standalone retrieval query. Persist full history locally; only pass a bounded window to the model (proposed max 8 recent messages and 2,000 history words, whichever limit is reached first). Store minimal deterministic referents, pending clarification and selected-paper IDs. A known referent may survive the window; if truly lost, clarify. Retain previous notes after deletion as historical, mark citations to deleted PDFs unavailable and never retrieve from them. Stored selected IDs may become unavailable until selection is explicitly updated; effective retrieval scope excludes unavailable IDs.
- Prefer a small deterministic route for obvious greetings, explicit scope and direct questions. Use model-assisted contextual interpretation only where necessary; structured output and server-side validation of paper IDs. No unrestricted tools or autonomous loops. Do not require a particular rewritten sentence; meaning and scope matter.
- Re-explanations and requests for source evidence may reuse previously cited original passages only after source availability and provenance are checked again; otherwise retrieve again. No additional generation required for straightforward exact citation display.
- For missing evidence, answer supported portions when possible; otherwise abstain. Say “I couldn't establish that from the retrieved evidence” rather than asserting an entire paper lacks the fact. Text-only system cannot reliably interpret visual plots, diagrams or scanned pages.
- For quota, connection, invalid output or refusal, show a safe explicit failure; don't show previous results as new answers. Auto fallback only for existing eligible provider errors, Gemini then Groq when configured. Successful draft/review stay with one provider; if review fails with an eligible error restart the complete workflow on fallback. Strict manual selection. No fallback for safety refusal, unsupported claims or invalid schema. Context model calls, if used, obey the same policy. No private documents sent without permission.

## Flow (proposed)
```mermaid
flowchart TD
  M[User message and active session] --> V[Validate input, session and current sources]
  V --> H[Load bounded history and retained referents]
  H --> I{Interpret intent}
  I -->|Greeting or out of scope| S[Brief reply or redirect]
  I -->|Missing paper or ambiguous reference| C[Ask focused clarification and save pending intent]
  I -->|Inspect or explain previous evidence| P[Revalidate original evidence]
  P -->|Available| Q[Show source or explain with verified citations]
  P -->|Needs fresh evidence| R[Resolve standalone question and enforce source scope]
  I -->|Research question| R
  R --> T[Existing dense / hybrid / adaptive retrieval]
  T --> G[Existing provider-routed structured generation]
  G --> K[Existing local citation and numeric checks]
  K --> A[Same-provider cited-span support review]
  A --> O{Supported claims?}
  O -->|All supported| X[Return cited answer]
  O -->|Some supported| Y[Return partial answer and limits]
  O -->|None| Z[Abstain]
  G -->|Provider failure after allowed attempts| E[Safe error, no unverified draft]
  A -->|Provider failure after allowed attempts| E
  S --> W[Persist turn and outcome]
  C --> W
  Q --> W
  X --> W
  Y --> W
  Z --> W
  E --> W
```
The diagram is a conceptual flow, not an instruction to create a class or module for every box. Failure handling and persistence need an approved API/storage contract before coding. In an error, retain the user turn and mark failed; explicit retry should complete the same turn once without duplication. No extra provider calls for trivial interactions, no whole-library context transfer.

## Logical outcomes for evaluation
`answer`: factual response with original citations; `partial`: some supported answer plus missing-information explanation; `clarify`: focused question, no invented fact; `inspect`: show previously cited original evidence or fresh verified source; `social`: greeting/acknowledgement; `redirect`: non-research request redirected; `abstain`: no unsupported claim, explain lack of evidence; `error`: explicit workflow failure, no successful result. These are test vocabulary, not a commitment to eight API enums; map existing/new response and trace to these outcomes. Keep the implementation minimal.

## Acceptance
Use YAML as a frozen development contract, not as a prompt sent to the model. Review results against facts, exact source spans, real page mappings, session isolation, correct scope and conversational usefulness. Passing software checks is separate from semantic correctness; no claim that every paper question works. A genuine failed eval becomes a focused regression when appropriate; inspect routing, retrieval, generation or support checks before modifying code. No per-question hard-coded production answers. No widening scope or weakening checks to force a passing score.
