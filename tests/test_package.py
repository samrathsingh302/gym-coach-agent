"""scripts/package.py — deterministic zips from dummy source; no install, no network (ticket 3a)."""

from __future__ import annotations

import hashlib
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


def test_four_zips_named_per_function(tmp_path, src, deps):
    paths = _build(tmp_path / "build", src, deps)
    assert [p.name for p in paths] == ["ingest.zip", "retrieve.zip", "answer.zip", "public.zip"]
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


def _vendored_at(root: Path, build_path: str) -> Path:
    """A deps tree as ``uv pip install --target`` leaves it from a venv at ``build_path``."""
    shebang = f"#!{build_path}/.venv/Scripts/python.exe\n"
    return _tree(root, {
        "boto3/__init__.py": "__version__ = '0'\n",
        "jmespath-1.1.0.dist-info/METADATA": "Name: jmespath\n",
        "jmespath-1.1.0.dist-info/RECORD": (
            f"bin/jp.py,sha256={hashlib.sha256(shebang.encode()).hexdigest()},{len(shebang)}\n"
            "jmespath/__init__.py,,\n"
        ),
        "bin/jp.py": shebang,
    })


def test_two_checkouts_differing_only_in_record_give_identical_zips(tmp_path, src):
    here = _vendored_at(tmp_path / "main", "C:/repos/gym-coach-agent")
    there = _vendored_at(tmp_path / "wt", "C:/state/worktrees/gym-coach-agent-wt-3a")
    a = package.build(tmp_path / "a", src=src, deps=False, deps_dirs=[here])[0].read_bytes()
    b = package.build(tmp_path / "b", src=src, deps=False, deps_dirs=[there])[0].read_bytes()
    assert a == b


def test_dist_info_record_left_out_metadata_kept(tmp_path, src):
    deps = _vendored_at(tmp_path / "vendor", "C:/repos/gym-coach-agent")
    path = package.build(tmp_path / "build", src=src, deps=False, deps_dirs=[deps])[0]
    names = zipfile.ZipFile(path).namelist()
    assert "jmespath-1.1.0.dist-info/METADATA" in names
    assert not any(n.endswith("/RECORD") for n in names)


def test_installer_bookkeeping_left_out_runtime_metadata_kept(tmp_path, src):
    di = "six-1.17.0.dist-info/"
    keep = ["METADATA", "WHEEL", "top_level.txt", "entry_points.txt", "LICENSE",
            "licenses/LICENSE.txt"]
    drop = ["RECORD", "INSTALLER", "REQUESTED", "direct_url.json", "uv_cache.json"]
    deps = _tree(tmp_path / "vendor", {"boto3/__init__.py": "", "six.py": "",
                                       **{di + n: "x\n" for n in keep + drop}})
    names = zipfile.ZipFile(
        package.build(tmp_path / "build", src=src, deps=False, deps_dirs=[deps])[0]).namelist()
    assert all(di + n in names for n in keep)
    assert not any(di + n in names for n in drop)


def test_a_record_outside_dist_info_still_ships(tmp_path, src):
    deps = _tree(tmp_path / "vendor", {"boto3/__init__.py": "", "boto3/data/RECORD": "x\n"})
    names = zipfile.ZipFile(
        package.build(tmp_path / "build", src=src, deps=False, deps_dirs=[deps])[0]).namelist()
    assert "boto3/data/RECORD" in names


def test_crlf_and_lf_source_give_identical_zips_with_lf_inside(tmp_path, deps):
    files = {"__init__.py": "", "api.py": "def handler(event, context=None):\n    return {}\n"}
    trees = []
    for name, eol in (("crlf", "\r\n"), ("lf", "\n")):
        root = tmp_path / name / "gym_coach"
        root.mkdir(parents=True)
        for rel, text in files.items():
            (root / rel).write_bytes(text.replace("\n", eol).encode())
        trees.append(root)
    crlf, lf = (package.build(tmp_path / f"out-{i}", src=t, deps=False, deps_dirs=[deps])[0]
                for i, t in enumerate(trees))
    assert crlf.read_bytes() == lf.read_bytes()
    assert b"\r\n" not in zipfile.ZipFile(crlf).read("gym_coach/api.py")


def test_vendored_crlf_ships_as_installed(tmp_path, src):
    deps = _tree(tmp_path / "vendor", {"boto3/__init__.py": ""})
    (deps / "boto3" / "x.py").write_bytes(b"a = 1\r\n")
    path = package.build(tmp_path / "build", src=src, deps=False, deps_dirs=[deps])[0]
    assert zipfile.ZipFile(path).read("boto3/x.py") == b"a = 1\r\n"


def test_first_difference_names_the_entry_or_none(tmp_path, src):
    a = _tree(tmp_path / "va", {"boto3/__init__.py": "", "boto3/a.py": "1\n", "boto3/b.py": "1\n"})
    b = _tree(tmp_path / "vb", {"boto3/__init__.py": "", "boto3/a.py": "1\n", "boto3/b.py": "2\n"})
    za, za2, zb = (package.build(tmp_path / o, src=src, deps=False, deps_dirs=[d])[0]
                   for o, d in (("a", a), ("a2", a), ("b", b)))
    assert package.first_difference(za, za2) is None
    assert package.first_difference(za, zb) == "boto3/b.py"


def _fake_vendor(leak: bool):
    """A stand-in for ``uv pip install``: writes the interpreter path where uv does
    (bin/ shebang, RECORD) and, when ``leak``, into a file that ships."""
    def vendor(target: Path, root: Path = ROOT, python: str | None = None) -> None:
        shebang = f"#!{python}\n"
        _tree(target, {
            "boto3/__init__.py": shebang if leak else "",
            "bin/jp.py": shebang,
            "jmespath-1.1.0.dist-info/RECORD": f"bin/jp.py,,{len(shebang)}\n",
            "jmespath-1.1.0.dist-info/METADATA": "Name: jmespath\n",
        })
    return vendor


def test_check_reproducible_passes_when_only_bookkeeping_holds_the_path(src, monkeypatch, capsys):
    monkeypatch.setattr(package, "_make_venv", lambda where: str(where / "python.exe"))
    monkeypatch.setattr(package, "vendor", _fake_vendor(leak=False))
    assert package.main(["--check-reproducible", "--src", str(src)]) == 0
    assert "reproducible" in capsys.readouterr().out


def test_check_reproducible_fails_naming_the_entry_that_holds_the_path(src, monkeypatch, capsys):
    monkeypatch.setattr(package, "_make_venv", lambda where: str(where / "python.exe"))
    monkeypatch.setattr(package, "vendor", _fake_vendor(leak=True))
    assert package.main(["--check-reproducible", "--src", str(src)]) == 1
    assert "first differing entry: boto3/__init__.py" in capsys.readouterr().err


def test_last_line_names_the_four_paths(tmp_path, src, deps, capsys):
    out = tmp_path / "build"
    assert package.main(["--out", str(out), "--src", str(src), "--no-deps",
                         "--deps-dir", str(deps)]) == 0
    last = capsys.readouterr().out.strip().splitlines()[-1]
    assert all(str(out / f"{fn}.zip") in last for fn in ("ingest", "retrieve", "answer", "public"))


def test_all_four_zips_hold_the_same_bytes(tmp_path, src, deps):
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
    assert sorted(p.name for p in out.iterdir()) == ["answer.zip", "ingest.zip", "public.zip",
                                                     "retrieve.zip"]
    assert "bytes" in capsys.readouterr().out


def test_vendor_is_never_called_with_no_deps(tmp_path, src, deps, monkeypatch):
    def boom(*a, **k):
        raise AssertionError("vendor must not run with deps=False")
    monkeypatch.setattr(package, "vendor", boom)
    _build(tmp_path / "build", src, deps)
