"""Build the four Lambda zips, deterministically (plan ticket 3 (b); built and proved by ticket 3a).

``build/<fn>.zip`` for ``ingest``, ``retrieve``, ``answer`` and ``public``: each holds ``gym_coach/`` from
``src/gym_coach`` plus the runtime dependencies vendored for the Lambda platform (arm64, Python
3.13) with ``uv pip install --target``. The versions come from ``uv.lock`` (``uv export --frozen``),
so a rebuild on another day vendors the same wheels.

Deterministic: entries sorted, every entry stamped with one fixed mtime and fixed permissions,
``__pycache__``/``*.pyc`` and ``bin/`` left out — so ``infra/lambda.tf``'s ``source_code_hash``
(``filebase64sha256``) only changes when the bytes that ship change. Two things would otherwise
tie the bytes to the machine or the folder that built them:

- installer bookkeeping in each ``*.dist-info`` (``RECORD``, ``INSTALLER``, ``REQUESTED``,
  ``direct_url.json``, ``uv_cache.json``) is not shipped. ``RECORD`` hashes the ``bin/`` scripts,
  whose shebang is the build interpreter's path. Lambda never reads these files;
  ``importlib.metadata`` reads ``METADATA`` and friends, which stay.
- text from ``src/`` ships with LF line endings, so a CRLF checkout (``core.autocrlf=true``) and
  an LF one (Linux CI) give one zip. Vendored files ship as installed.

``--check-reproducible`` proves it on the real dependency tree: it builds the zip twice, in two
temp folders of different path lengths, each vendored by its own fresh interpreter, and exits 1
naming the first entry that differs.

Usage::

    uv run python scripts/package.py                  # vendor from uv.lock (network to PyPI)
    uv run python scripts/package.py --no-deps        # gym_coach only, no install
    uv run python scripts/package.py --no-deps --deps-dir DIR   # add an already-vendored tree
    uv run python scripts/package.py --check-reproducible       # two real builds, compared
"""

from __future__ import annotations

import argparse
import hashlib
import os
import shutil
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
FUNCTIONS: tuple[str, ...] = ("ingest", "retrieve", "answer", "public")
PLATFORM = "aarch64-manylinux2014"
PYTHON_VERSION = "3.13"
FIXED_MTIME = (1980, 1, 1, 0, 0, 0)  # the earliest a zip can record
FILE_MODE = 0o100644  # regular file, rw-r--r--
SKIP_DIRS = frozenset({"__pycache__", "bin"})
SKIP_SUFFIXES = (".pyc", ".pyo")
SKIP_NAMES = frozenset({".lock"})  # uv's lock file in a --target tree
# installer bookkeeping inside a *.dist-info: tied to the build, never read on Lambda
SKIP_DIST_INFO = frozenset({"RECORD", "INSTALLER", "REQUESTED", "direct_url.json", "uv_cache.json"})
SRC_PREFIX = "gym_coach/"
TEXT_SUFFIXES = frozenset({".py", ".pyi", ".txt", ".json", ".md", ".toml", ".cfg", ".ini",
                           ".yaml", ".yml", ".csv"})
REQUIRED_TOP = ("gym_coach/", "boto3/")


class PackageError(RuntimeError):
    """A one-line reason the build cannot proceed."""


def _files(root: Path, prefix: str) -> dict[str, Path]:
    """``{archive name: path}`` for every shippable file under ``root``, names under ``prefix``."""
    out: dict[str, Path] = {}
    for path in root.rglob("*"):
        rel = path.relative_to(root)
        if not path.is_file() or SKIP_DIRS.intersection(rel.parts[:-1]):
            continue
        if path.suffix in SKIP_SUFFIXES or path.name in SKIP_NAMES:
            continue
        if path.name in SKIP_DIST_INFO and rel.parent.name.endswith(".dist-info"):
            continue
        out[prefix + rel.as_posix()] = path
    return out


def entries(src: Path, deps_dirs: list[Path]) -> dict[str, Path]:
    """Every file the zip holds: the vendored trees first, ``gym_coach/`` over them."""
    found: dict[str, Path] = {}
    for d in deps_dirs:
        found.update(_files(d, ""))
    found.update(_files(src, SRC_PREFIX))
    return found


def _payload(name: str, path: Path) -> bytes:
    """The bytes that ship for ``name``: source text with LF endings, everything else as is."""
    data = path.read_bytes()
    if name.startswith(SRC_PREFIX) and path.suffix in TEXT_SUFFIXES:
        return data.replace(b"\r\n", b"\n")
    return data


def write_zip(dest: Path, files: dict[str, Path]) -> None:
    """Write ``files`` to ``dest``: sorted names, one fixed mtime, fixed permissions."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(dest, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=9) as zf:
        for name in sorted(files):
            info = zipfile.ZipInfo(name, date_time=FIXED_MTIME)
            info.compress_type = zipfile.ZIP_DEFLATED
            info.external_attr = FILE_MODE << 16
            info.create_system = 3  # unix, so the mode above is honoured on Lambda
            zf.writestr(info, _payload(name, files[name]), compresslevel=9)


def vendor(target: Path, root: Path = ROOT, python: str | None = None) -> None:
    """Install the locked runtime dependencies for the Lambda platform into ``target``.

    ``python`` is the interpreter uv installs with (default: the project's); the check passes
    a fresh one per build so a path that leaks from it shows up as a difference.
    """
    reqs = target.parent / "requirements.txt"
    export = subprocess.run(
        ["uv", "export", "--frozen", "--no-dev", "--no-emit-project", "--format",
         "requirements.txt", "--output-file", str(reqs)],
        cwd=root, capture_output=True, text=True, check=False,
    )
    if export.returncode != 0:
        raise PackageError(f"uv export failed: {export.stderr.strip()[-500:]}")
    install = subprocess.run(
        ["uv", "pip", "install", "--target", str(target), "--python-platform", PLATFORM,
         "--python-version", PYTHON_VERSION, "--only-binary", ":all:", "--no-deps",
         *(["--python", python] if python else []),
         "--requirement", str(reqs)],
        cwd=root, capture_output=True, text=True, check=False,
    )
    if install.returncode != 0:
        raise PackageError(f"uv pip install failed: {install.stderr.strip()[-500:]}")


def check_zip(path: Path, required: tuple[str, ...]) -> None:
    """Refuse a zip that lacks a required top-level package."""
    with zipfile.ZipFile(path) as zf:
        names = zf.namelist()
    missing = [r for r in required if not any(n.startswith(r) for n in names)]
    if missing:
        raise PackageError(f"{path.name} lacks {', '.join(missing)}")


def build(
    out: Path,
    src: Path = ROOT / "src" / "gym_coach",
    deps: bool = True,
    deps_dirs: list[Path] | None = None,
    functions: tuple[str, ...] = FUNCTIONS,
    python: str | None = None,
) -> list[Path]:
    """Build ``out/<fn>.zip`` for each function; return their paths."""
    if not (src / "__init__.py").is_file():
        raise PackageError(f"{src} is not the gym_coach package")
    trees = list(deps_dirs or [])
    with tempfile.TemporaryDirectory(prefix="gym-coach-package-") as tmp:
        if deps:
            vendored = Path(tmp) / "vendor"
            vendor(vendored, python=python)
            trees.append(vendored)
        paths = [out / f"{fn}.zip" for fn in functions]
        write_zip(paths[0], entries(src, trees))
        for dest in paths[1:]:  # every function ships the same bytes; compress once
            shutil.copyfile(paths[0], dest)
    required = REQUIRED_TOP if (deps or trees) else ("gym_coach/",)
    for p in paths:
        check_zip(p, required)
    return paths


def first_difference(a: Path, b: Path) -> str | None:
    """``None`` when the two zips are byte-identical, else the first entry name that differs."""
    if a.read_bytes() == b.read_bytes():
        return None
    with zipfile.ZipFile(a) as za, zipfile.ZipFile(b) as zb:
        ia = {i.filename: i for i in za.infolist()}
        ib = {i.filename: i for i in zb.infolist()}
        for name in sorted(ia.keys() | ib.keys()):
            if name not in ia or name not in ib:
                return name
            if (za.read(name) != zb.read(name)
                    or (ia[name].date_time, ia[name].external_attr)
                    != (ib[name].date_time, ib[name].external_attr)):
                return name
    return "(zip headers; every entry's content is equal)"


def _make_venv(where: Path) -> str:
    """A fresh virtual environment at ``where``; return its interpreter's path."""
    run = subprocess.run(["uv", "venv", "--quiet", str(where)], cwd=ROOT,
                         capture_output=True, text=True, check=False)
    if run.returncode != 0:
        raise PackageError(f"uv venv failed: {run.stderr.strip()[-500:]}")
    return str(where / ("Scripts/python.exe" if os.name == "nt" else "bin/python"))


def check_reproducible(src: Path = ROOT / "src" / "gym_coach") -> tuple[str | None, list[str]]:
    """Build the real zip in two folders of different path lengths, each vendored by its own
    interpreter; return (the first differing entry or ``None``, the two zips' sha256)."""
    with tempfile.TemporaryDirectory(prefix="gc-a-") as a, \
            tempfile.TemporaryDirectory(prefix="gym-coach-reproducible-check-b-") as b:
        zips = []
        for tmp in (Path(a), Path(b)):
            python = _make_venv(tmp / "venv")
            zips.append(build(tmp / "out", src, functions=FUNCTIONS[:1], python=python)[0])
        digests = [hashlib.sha256(z.read_bytes()).hexdigest() for z in zips]
        return first_difference(*zips), digests


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--out", type=Path, default=ROOT / "build")
    p.add_argument("--src", type=Path, default=ROOT / "src" / "gym_coach")
    p.add_argument("--no-deps", action="store_true", help="vendor nothing (no network)")
    p.add_argument("--deps-dir", type=Path, action="append", default=[],
                   help="an already-vendored tree to include (repeatable)")
    p.add_argument("--check-reproducible", action="store_true",
                   help="build the real zip twice in two folders and compare (network to PyPI)")
    args = p.parse_args(argv)
    try:
        if args.check_reproducible:
            diff, digests = check_reproducible(args.src)
            if diff is not None:
                print(f"package: NOT reproducible — first differing entry: {diff} "
                      f"({digests[0]} vs {digests[1]})", file=sys.stderr)
                return 1
            print(f"package: reproducible — two folders, two interpreters, one sha256 {digests[0]}")
            return 0
        paths = build(args.out, args.src, deps=not args.no_deps, deps_dirs=args.deps_dir)
    except PackageError as exc:
        print(f"package: {exc}", file=sys.stderr)
        return 1
    for path in paths:
        print(f"{path}  {path.stat().st_size} bytes")
    print("package: wrote " + ", ".join(str(p) for p in paths)
          + " — terraform -chdir=infra validate/plan reads them")
    return 0


if __name__ == "__main__":
    sys.exit(main())
