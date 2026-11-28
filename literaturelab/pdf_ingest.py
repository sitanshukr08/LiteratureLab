"""PDF validation, text/heading extraction, and section-window chunking."""
from collections import Counter
import hashlib
from pathlib import Path
import re

import pymupdf

from .common import INDEX_POLICY_VERSION, InputError, normalize


def _detect_body_size(doc) -> float:
    sizes = []
    for page in doc:
        for block in page.get_text('dict')['blocks']:
            for line in block.get('lines', []):
                for span in line['spans']:
                    if len(span['text'].strip()) > 5:
                        sizes.extend([round(span['size'], 1)] * min(40, len(span['text'])))
    if not sizes:
        raise InputError('No searchable text found. Scanned PDFs require OCR, which is not enabled.')
    return Counter(sizes).most_common(1)[0][0]


def _classify_heading(text: str, font: float, body_size: float, bold: bool, page_index: int):
    heading_label = re.sub(r'^\d+(?:\.\d+)*[.\s]+', '', text).strip()
    heading_name = heading_label.lower()
    appendix_label = bool(re.match(
        r'^(?:Appendix(?:\s+[A-Z](?:\.\d+)*)?(?:\s|$)|[A-Z]\.\d+(?:\.\d+)*[.\s]+[A-Z]|[A-Z]\s+[A-Z]|[A-Z]\.\s+[A-Z]{2})',
        text,
    ))
    appendix_heading = (
        appendix_label and len(text.split()) <= 18 and len(text) < 180
        and not text.endswith(('.', ';', ':'))
        and (font > body_size + 0.2 or bold or text.isupper())
    )
    is_heading = (
        len(text.split()) <= 18 and len(text) < 180 and (
            heading_name in {'abstract', 'introduction', 'conclusion', 'conclusions', 'references', 'limitations', 'discussion'}
            or appendix_heading
            or (bool(re.match(r'^\d+(?:\.\d+)*[.\s]+[A-Z]', text)) and not text.endswith(('.', ';', ':'))
                and (font > body_size + 0.2 or bold or heading_label.isupper()))
            or (font > body_size + 1.5 and page_index > 0)
        )
    )
    return is_heading, appendix_heading, heading_name


def _make_parent(paper: dict, section: str, children: list[dict], index: int) -> dict:
    parent_id = f"{paper['id']}:s:{index}"
    for child in children:
        child['parent_id'] = parent_id
    return {
        'id': parent_id, 'paper_id': paper['id'], 'title': paper['title'], 'level': 'section',
        'section': section, 'pages': sorted({p for c in children for p in c['pages']}),
        'text': ' '.join(c['text'] for c in children), 'children': [c['id'] for c in children],
        'spans': [{'text': c['text'], 'pages': c['pages'], 'node_id': c['id']} for c in children],
    }


def _extract_records(doc, paper_id: str, body_size: float):
    records, heading, title_lines, references = [], 'Front matter', [], False
    for page_index, page in enumerate(doc):
        for block in page.get_text('dict')['blocks']:
            lines = block.get('lines', [])
            text = '\n'.join(''.join(s['text'] for s in line['spans']) for line in lines)
            text = normalize(re.sub(r'(?<=\w)-\s*\n(?=\w)', '', text))
            if not text:
                continue
            font = max((s['size'] for line in lines for s in line['spans']), default=0)
            if page_index == 0 and font >= body_size + 2 and 8 < len(text) < 230 and not text.lower().startswith('arxiv:'):
                title_lines.append((font, text))
            # Numbering alone also matches algorithm steps. Require heading typography
            # for numbered titles so original procedural evidence is not discarded.
            bold = any(s.get('flags', 0) & 16 for line in lines for s in line['spans'])
            is_heading, appendix_heading, heading_name = _classify_heading(text, font, body_size, bold, page_index)
            if is_heading:
                if heading_name == 'references':
                    references = True
                elif references and appendix_heading:
                    references = False
                heading = text
                continue
            if references or len(text.split()) < 12:
                continue
            words = text.split()
            for offset in range(0, len(words), 140):
                part = ' '.join(words[offset:offset + 160])
                if len(part.split()) >= 12:
                    records.append({'paper_id': paper_id, 'level': 'paragraph', 'section': heading,
                                    'pages': [page_index + 1], 'text': part, 'bbox': list(block['bbox'])})
    return records, title_lines


def extract_paper_records(raw: bytes, filename: str, digest: str, title=None, aliases=None):
    """Parse PDF bytes into paper metadata and paragraph/section hierarchy nodes."""
    paper_id = digest[:16]
    try:
        doc = pymupdf.open(stream=raw, filetype='pdf')
    except Exception as exc:
        raise InputError('This PDF could not be opened.') from exc
    try:
        if doc.needs_pass or len(doc) > 200:
            raise InputError('Use an unencrypted PDF with at most 200 pages.')
        body_size = _detect_body_size(doc)
        records, title_lines = _extract_records(doc, paper_id, body_size)
        if sum(len(r['text'].split()) for r in records) < 70:
            raise InputError('Too little readable text. This system needs text-based academic PDFs.')
        clean_name = Path(filename.replace('\\', '/')).name[:180] or 'paper.pdf'
        extracted_title = max(title_lines, default=(0, clean_name), key=lambda item: item[0])[1]
        paper = {
            'id': paper_id, 'title': title or extracted_title, 'filename': clean_name, 'pages': len(doc),
            'sha256': digest, 'aliases': aliases or [Path(clean_name).stem.lower()],
            'index_policy_version': INDEX_POLICY_VERSION,
            'paragraphs': len(records), 'sections': len({r['section'] for r in records}),
        }
        section_groups = {}
        for i, record in enumerate(records):
            record.update(id=f'{paper_id}:p:{i}', title=paper['title'])
            section_groups.setdefault(record['section'], []).append(record)
        parents = []
        for section, children in section_groups.items():
            batch, words = [], 0
            for child in children:
                if batch and words + len(child['text'].split()) > 420:
                    parents.append(_make_parent(paper, section, batch, len(parents)))
                    batch, words = [], 0
                batch.append(child)
                words += len(child['text'].split())
            if batch:
                parents.append(_make_parent(paper, section, batch, len(parents)))
        return paper, records + parents
    finally:
        doc.close()
