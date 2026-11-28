"""Stdlib-only physical and AST LOC checker for LiteratureLab."""
import ast
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
PROD_PYTHON_TOTAL_LIMIT = 2200
FUNCTION_LOC_LIMIT = 80

BASELINE_FILE_EXCEPTIONS = {
    'literaturelab/core.py': 390,
    'literaturelab/synthesis.py': 308,
}

BASELINE_FUNC_EXCEPTIONS = {
    ('literaturelab/api.py', 'create_app'): 99,
    ('literaturelab/core.py', 'Corpus.ingest'): 101,
    ('literaturelab/core.py', 'Corpus.search'): 142,
    ('scripts/browser_check.py', 'main'): 165,
    ('scripts/browser_provider_check.py', 'main'): 171,
}

PACKED_WEB_BASELINE = ('web/app.js', 'web/index.html', 'web/style.css')


def physical_loc(text: str) -> int:
    normalized = text.replace('\r\n', '\n').replace('\r', '\n')
    return len(normalized.splitlines())


def iter_targets(root: Path):
    groups = [
        ('prod_py', root / 'literaturelab', {'.py'}, 300),
        ('web_js', root / 'web', {'.js'}, 300),
        ('web_markup', root / 'web', {'.html', '.css'}, 400),
        ('tests', root / 'tests', {'.py'}, 400),
        ('scripts', root / 'scripts', {'.py'}, 400),
    ]
    for group, base, suffixes, limit in groups:
        if not base.exists():
            continue
        for path in sorted(base.rglob('*')):
            if not path.is_file() or path.suffix not in suffixes:
                continue
            if '__pycache__' in path.parts:
                continue
            yield group, path, limit


def collect_functions(node: ast.AST, prefix: tuple[str, ...] = ()):
    for child in ast.iter_child_nodes(node):
        if isinstance(child, ast.ClassDef):
            yield from collect_functions(child, (*prefix, child.name))
        elif isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef)):
            qual = '.'.join((*prefix, child.name))
            start = min([child.lineno] + [d.lineno for d in child.decorator_list])
            end = child.end_lineno or child.lineno
            yield qual, end - start + 1
            yield from collect_functions(child, (*prefix, child.name))
        else:
            yield from collect_functions(child, prefix)


def check_python_ast(rel: str, text: str, func_exceptions: dict, violations: list, inherited: list):
    try:
        tree = ast.parse(text, filename=rel)
    except SyntaxError as exc:
        violations.append(f'Syntax error in {rel}:{exc.lineno}: {exc.msg}')
        return
    for qual, loc in collect_functions(tree):
        cap = func_exceptions.get((rel, qual), FUNCTION_LOC_LIMIT)
        if loc > cap:
            violations.append(f'Function {rel}::{qual} is {loc} AST lines (limit {cap})')
        elif (rel, qual) in func_exceptions and loc > FUNCTION_LOC_LIMIT:
            inherited.append(f'Function {rel}::{qual}: {loc}/{cap} AST lines (baseline exception)')


def check_repo(
    root: Path = ROOT,
    file_exceptions: dict | None = None,
    func_exceptions: dict | None = None,
) -> dict:
    file_caps = BASELINE_FILE_EXCEPTIONS if file_exceptions is None else file_exceptions
    func_caps = BASELINE_FUNC_EXCEPTIONS if func_exceptions is None else func_exceptions
    violations, inherited, packed_notes = [], [], []
    prod_python_total = 0
    checked_files = 0

    for group, path, limit in iter_targets(root):
        rel = path.relative_to(root).as_posix()
        text = path.read_text(encoding='utf-8', errors='replace')
        loc = physical_loc(text)
        checked_files += 1
        if group == 'prod_py':
            prod_python_total += loc
        cap = file_caps.get(rel, limit)
        if loc > cap:
            violations.append(f'File {rel} is {loc} lines (limit {cap})')
        elif rel in file_caps and loc > limit:
            inherited.append(f'File {rel}: {loc}/{cap} lines (baseline exception)')
        if rel in PACKED_WEB_BASELINE:
            max_len = max((len(line) for line in text.splitlines()), default=0)
            packed_notes.append(f'{rel} ({loc} lines, max line {max_len} chars; grandfathered packed web)')
        if path.suffix == '.py':
            check_python_ast(rel, text, func_caps, violations, inherited)

    if prod_python_total > PROD_PYTHON_TOTAL_LIMIT:
        violations.append(
            f'Total production Python LOC is {prod_python_total} (limit {PROD_PYTHON_TOTAL_LIMIT})'
        )
    return {
        'checked_files': checked_files,
        'prod_python_total': prod_python_total,
        'inherited': inherited,
        'packed_notes': packed_notes,
        'violations': violations,
    }


def main() -> int:
    report = check_repo(ROOT)
    print(
        f"LOC check: {report['checked_files']} files, "
        f"production Python total {report['prod_python_total']}/{PROD_PYTHON_TOTAL_LIMIT} lines."
    )
    if report['inherited']:
        print('Inherited baseline exceptions (no growth permitted):')
        for item in report['inherited']:
            print(f'  - {item}')
    if report['packed_notes']:
        print('Grandfathered packed web files (manual readability/JS-function review required):')
        for item in report['packed_notes']:
            print(f'  - {item}')
    if report['violations']:
        print('LOC violations:')
        for item in report['violations']:
            print(f'  FAIL: {item}')
        return 1
    print('LOC check PASSED (0 new or grown violations).')
    return 0


if __name__ == '__main__':
    sys.exit(main())
