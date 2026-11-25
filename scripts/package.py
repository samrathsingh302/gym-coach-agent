"""Build the three Lambda zips, deterministically (plan ticket 3 (b); built and proved by ticket 3a).

``build/<fn>.zip`` for ``ingest``, ``retrieve`` and ``answer``: each holds ``gym_coach/`` from
``src/gym_coach`` plus the runtime dependencies vendored for the Lambda platform (arm64, Python
3.13) with ``uv pip install --target``. The versions come from ``uv.lock`` (``uv export --frozen``),
so a rebuild on another day vendors the same wheels.

Deterministic: entries sorted, every entry stamped with one fixed mtime and fixed permissions,
``__pycache__``/``*.pyc`` and ``bin/`` left out — so ``infra/lambda.tf``'s ``source_code_hash``
(``filebase64sha256``) only changes when the bytes that ship change.

Usage::

    uv run python scripts/package.py                  # vendor from uv.lock (network to PyPI)
    uv run python scripts/package.py --no-deps        # gym_coach only, no install
    uv run python scripts/package.py --no-deps --deps-dir DIR   # add an already-vendored tree
"""

from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
FUNCTIONS: tuple[str, ...] = ("ingest", "retrieve", "answer")
PLATFORM = "aarch64-manylinux2014"
PYTHON_VERSION = "3.13"
FIXED_MTIME = (1980, 1, 1, 0, 0, 0)  # the earliest a zip can record
FILE_MODE = 0o100644  # regular file, rw-r--r--
SKIP_DIRS = frozenset({"__pycache__", "bin"})
SKIP_SUFFIXES = (".pyc", ".pyo")
SKIP_NAMES = frozenset({".lock"})  # uv's lock file in a --target tree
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
        out[prefix + rel.as_posix()] = path
    return out


def entries(src: Path, deps_dirs: list[Path]) -> dict[str, Path]:
    """Every file the zip holds: the vendored trees first, ``gym_coach/`` over them."""
    found: dict[str, Path] = {}
    for d in deps_dirs:
        found.update(_files(d, ""))
    found.update(_files(src, "gym_coach/"))
    return found


def write_zip(dest: Path, files: dict[str, Path]) -> None:
    """Write ``files`` to ``dest``: sorted names, one fixed mtime, fixed permissions."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(dest, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=9) as zf:
        for name in sorted(files):
            info = zipfile.ZipInfo(name, date_time=FIXED_MTIME)
            info.compress_type = zipfile.ZIP_DEFLATED
            info.external_attr = FILE_MODE << 16
            info.create_system = 3  # unix, so the mode above is honoured on Lambda
            zf.writestr(info, files[name].read_bytes(), compresslevel=9)


def vendor(target: Path, root: Path = ROOT) -> None:
    """Install the locked runtime dependencies for the Lambda platform into ``target``."""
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
) -> list[Path]:
    """Build ``out/<fn>.zip`` for each function; return their paths."""
    if not (src / "__init__.py").is_file():
        raise PackageError(f"{src} is not the gym_coach package")
    trees = list(deps_dirs or [])
    with tempfile.TemporaryDirectory(prefix="gym-coach-package-") as tmp:
        if deps:
            vendored = Path(tmp) / "vendor"
            vendor(vendored)
            trees.append(vendored)
        paths = [out / f"{fn}.zip" for fn in functions]
        write_zip(paths[0], entries(src, trees))
        for dest in paths[1:]:  # every function ships the same bytes; compress once
            shutil.copyfile(paths[0], dest)
    required = REQUIRED_TOP if (deps or trees) else ("gym_coach/",)
    for p in paths:
        check_zip(p, required)
    return paths


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--out", type=Path, default=ROOT / "build")
    p.add_argument("--src", type=Path, default=ROOT / "src" / "gym_coach")
    p.add_argument("--no-deps", action="store_true", help="vendor nothing (no network)")
    p.add_argument("--deps-dir", type=Path, action="append", default=[],
                   help="an already-vendored tree to include (repeatable)")
    args = p.parse_args(argv)
    try:
        paths = build(args.out, args.src, deps=not args.no_deps, deps_dirs=args.deps_dir)
    except PackageError as exc:
        print(f"package: {exc}", file=sys.stderr)
        return 1
    for path in paths:
        print(f"{path}  {path.stat().st_size} bytes")
    return 0


if __name__ == "__main__":
    sys.exit(main())
