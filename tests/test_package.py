"""scripts/package.py — deterministic zips from dummy source; no install, no network (ticket 3a)."""

from __future__ import annotations

import importlib.util
import os
import zipfile
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
_spec = importlib.util.spec_from_file_location("package", ROOT / "scripts" / "package.py")
package = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(package)


def _tree(root: Path, files: dict[str, str]) -> Path:
    for rel, text in files.items():
        p = root / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(text, encoding="utf-8")
    return root


@pytest.fixture
def src(tmp_path: Path) -> Path:
    return _tree(tmp_path / "src" / "gym_coach", {
        "__init__.py": "",
        "api.py": "def handler(event, context=None):\n    return {}\n",
        "ingest.py": "def handler(event, context=None):\n    return {}\n",
        "__pycache__/api.cpython-313.pyc": "junk",
    })


@pytest.fixture
def deps(tmp_path: Path) -> Path:
    return _tree(tmp_path / "vendor", {
        "boto3/__init__.py": "__version__ = '0'\n",
        "botocore/__init__.py": "",
        "boto3-0.dist-info/METADATA": "Name: boto3\n",
        "bin/jp.py": "#!/build/machine/python\n",
        ".lock": "",
    })


def _build(out: Path, src: Path, deps: Path) -> list[Path]:
    return package.build(out, src=src, deps=False, deps_dirs=[deps])


def _touch_all(root: Path, when: float) -> None:
    for p in root.rglob("*"):
        os.utime(p, (when, when))


def test_three_zips_named_per_function(tmp_path, src, deps):
    paths = _build(tmp_path / "build", src, deps)
    assert [p.name for p in paths] == ["ingest.zip", "retrieve.zip", "answer.zip"]
    assert all(p.is_file() for p in paths)


def test_zip_holds_gym_coach_and_boto3(tmp_path, src, deps):
    for path in _build(tmp_path / "build", src, deps):
        names = zipfile.ZipFile(path).namelist()
        assert "gym_coach/__init__.py" in names
        assert "gym_coach/api.py" in names
        assert "boto3/__init__.py" in names
        assert any(n.startswith("botocore/") for n in names)


def test_two_runs_byte_identical_when_source_mtimes_change(tmp_path, src, deps):
    first = [p.read_bytes() for p in _build(tmp_path / "a", src, deps)]
    _touch_all(src, 1_700_000_000)
    _touch_all(deps, 1_800_000_000)
    second = [p.read_bytes() for p in _build(tmp_path / "b", src, deps)]
    assert first == second


def test_entries_sorted_with_fixed_mtime_and_mode(tmp_path, src, deps):
    path = _build(tmp_path / "build", src, deps)[0]
    infos = zipfile.ZipFile(path).infolist()
    names = [i.filename for i in infos]
    assert names == sorted(names)
    assert {i.date_time for i in infos} == {package.FIXED_MTIME}
    assert {i.external_attr >> 16 for i in infos} == {package.FILE_MODE}


def test_bytecode_bin_and_uv_lock_left_out(tmp_path, src, deps):
    names = zipfile.ZipFile(_build(tmp_path / "build", src, deps)[0]).namelist()
    assert not any("__pycache__" in n or n.endswith(".pyc") for n in names)
    assert not any(n.startswith("bin/") for n in names)
    assert ".lock" not in names


def test_all_three_zips_hold_the_same_bytes(tmp_path, src, deps):
    first, *rest = (p.read_bytes() for p in _build(tmp_path / "build", src, deps))
    assert all(b == first for b in rest)


def test_changed_source_changes_bytes(tmp_path, src, deps):
    before = _build(tmp_path / "a", src, deps)[0].read_bytes()
    (src / "api.py").write_text("def handler(event, context=None):\n    return {'x': 1}\n")
    after = _build(tmp_path / "b", src, deps)[0].read_bytes()
    assert before != after


def test_no_deps_holds_gym_coach_only(tmp_path, src):
    path = package.build(tmp_path / "build", src=src, deps=False)[0]
    names = zipfile.ZipFile(path).namelist()
    assert names and all(n.startswith("gym_coach/") for n in names)


def test_missing_boto3_in_deps_dir_is_refused(tmp_path, src):
    empty = _tree(tmp_path / "vendor", {"six.py": ""})
    with pytest.raises(package.PackageError, match="boto3/"):
        package.build(tmp_path / "build", src=src, deps=False, deps_dirs=[empty])


def test_not_the_package_is_refused(tmp_path):
    with pytest.raises(package.PackageError, match="not the gym_coach package"):
        package.build(tmp_path / "build", src=tmp_path / "nowhere", deps=False)


def test_cli_no_deps_with_deps_dir(tmp_path, src, deps, capsys):
    out = tmp_path / "build"
    code = package.main(["--out", str(out), "--src", str(src), "--no-deps",
                         "--deps-dir", str(deps)])
    assert code == 0
    assert sorted(p.name for p in out.iterdir()) == ["answer.zip", "ingest.zip", "retrieve.zip"]
    assert "bytes" in capsys.readouterr().out


def test_vendor_is_never_called_with_no_deps(tmp_path, src, deps, monkeypatch):
    def boom(*a, **k):
        raise AssertionError("vendor must not run with deps=False")
    monkeypatch.setattr(package, "vendor", boom)
    _build(tmp_path / "build", src, deps)
