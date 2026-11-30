from pathlib import Path
import pytest

from scripts import check_loc


def write_lines(path: Path, count: int, line: str = 'x = 1') -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text('\n'.join([line] * count) + '\n', encoding='utf-8')
    return path


def test_file_limits_boundary_pass_and_fail(tmp_path):
    write_lines(tmp_path / 'literaturelab/ok.py', 300)
    write_lines(tmp_path / 'web/ok.js', 300, 'const x = 1;')
    write_lines(tmp_path / 'web/ok.html', 400, '<p>ok</p>')
    write_lines(tmp_path / 'tests/test_ok.py', 400)
    write_lines(tmp_path / 'scripts/ok.py', 400)
    assert check_loc.check_repo(tmp_path, file_exceptions={}, func_exceptions={})['violations'] == []

    write_lines(tmp_path / 'literaturelab/too_long.py', 301)
    result = check_loc.check_repo(tmp_path, file_exceptions={}, func_exceptions={})
    assert any('literaturelab/too_long.py' in v for v in result['violations'])


def test_function_ast_limit_includes_decorators_and_nested_async(tmp_path):
    body = '\n'.join(['    x = 1'] * 78)
    code = f'@dec\nasync def outer():\n{body}\n    return x\n'
    # 1 decorator + 1 def + 78 body + 1 return = 81 lines -> fails (>80)
    (tmp_path / 'literaturelab').mkdir(parents=True, exist_ok=True)
    (tmp_path / 'literaturelab/mod.py').write_text(code, encoding='utf-8')
    result = check_loc.check_repo(tmp_path, file_exceptions={}, func_exceptions={})
    assert any('outer' in v and '81' in v for v in result['violations'])

    # Nested function > 80 inside small outer function
    inner_body = '\n'.join(['        y = 1'] * 79)
    nested = f'def wrapper():\n    async def inner():\n{inner_body}\n        return y\n    return inner\n'
    (tmp_path / 'literaturelab/mod.py').write_text(nested, encoding='utf-8')
    result2 = check_loc.check_repo(tmp_path, file_exceptions={}, func_exceptions={})
    assert any('wrapper.inner' in v for v in result2['violations'])


def test_grandfathering_allows_exact_baseline_and_blocks_growth(tmp_path):
    write_lines(tmp_path / 'literaturelab/core.py', 390)
    ok = check_loc.check_repo(
        tmp_path, file_exceptions={'literaturelab/core.py': 390}, func_exceptions={}
    )
    assert ok['violations'] == []
    assert ok['inherited']

    write_lines(tmp_path / 'literaturelab/core.py', 391)
    bad = check_loc.check_repo(
        tmp_path, file_exceptions={'literaturelab/core.py': 390}, func_exceptions={}
    )
    assert any('literaturelab/core.py' in v for v in bad['violations'])


def test_total_production_python_budget_and_syntax_error(tmp_path):
    for i in range(8):
        write_lines(tmp_path / f'literaturelab/m{i}.py', 290)
    # Eight files of 290 lines meet the approved 2320-line total exactly.
    assert check_loc.check_repo(tmp_path, file_exceptions={}, func_exceptions={})['violations'] == []
    write_lines(tmp_path / 'literaturelab/m0.py', 291)
    over = check_loc.check_repo(tmp_path, file_exceptions={}, func_exceptions={})
    assert any('2320' in v for v in over['violations'])

    (tmp_path / 'literaturelab').mkdir(parents=True, exist_ok=True)
    for f in (tmp_path / 'literaturelab').glob('*.py'):
        f.unlink()
    (tmp_path / 'literaturelab/broken.py').write_text('def broken(:\n', encoding='utf-8')
    syn = check_loc.check_repo(tmp_path, file_exceptions={}, func_exceptions={})
    assert any('syntax' in v.lower() for v in syn['violations'])


def test_control_flow_nested_function_and_async_detected(tmp_path):
    body_if = '\n'.join(['        x = 1'] * 80)
    body_try = '\n'.join(['            x = 1'] * 80)
    code = (
        'if True:\n'
        '    def in_if():\n'
        f'{body_if}\n'
        '        return x\n'
        'class Box:\n'
        '    try:\n'
        '        async def in_try(self):\n'
        f'{body_try}\n'
        '            return x\n'
        '    except Exception:\n'
        '        pass\n'
    )
    (tmp_path / 'literaturelab').mkdir(parents=True, exist_ok=True)
    (tmp_path / 'literaturelab/flow.py').write_text(code, encoding='utf-8')
    result = check_loc.check_repo(tmp_path, file_exceptions={}, func_exceptions={})
    assert any('flow.py::in_if' in v for v in result['violations'])
    assert any('flow.py::Box.in_try' in v for v in result['violations'])
