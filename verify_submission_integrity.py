"""
Static Integrity, Security & Anti-Cheat Self-Audit Runner.
Checks:
  1. AST syntax check across all .py files (ml_model/, web/backend/, root)
  2. Secret leak scan across source files (.py, .ts, .tsx, .json, .md)
  3. .gitignore hygiene check
  4. Full offline + API test suite execution
  5. Frontend TypeScript/Vite build check (npm run build)
"""

from __future__ import annotations

import ast
import os
import re
import subprocess
import sys
from pathlib import Path
from typing import List


ROOT_DIR = Path(__file__).resolve().parent

SKIP_DIRS = {
    ".git",
    ".venv",
    "node_modules",
    "dist",
    "__pycache__",
    "uploads",
    "exports",
    "model_bundle_backups",
    "cleaned",
}

SECRET_PATTERNS = [
    ("Google API key", re.compile(r"AIza[0-9A-Za-z\-_]{20,}")),
    ("OpenAI/Stripe style sk- key", re.compile(r"\bsk-[A-Za-z0-9]{20,}")),
    ("GitHub PAT", re.compile(r"\bghp_[A-Za-z0-9]{20,}")),
    ("Kaggle/Adaption key prefix", re.compile(r"\bKGAT_[A-Za-z0-9\-_]{10,}")),
    (
        "Postgres credential URI",
        re.compile(r"postgres(?:ql)?(?:\+psycopg)?://(?!USER:PASSWORD@HOST)[A-Za-z0-9_\-]+:[^@\s\"']+@"),
    ),
]


def _iter_project_files(exts: set[str]) -> List[Path]:
    found: List[Path] = []
    for dirpath, dirnames, filenames in os.walk(ROOT_DIR):
        dirnames[:] = [d for d in dirnames if d not in SKIP_DIRS]
        for fname in filenames:
            p = Path(dirpath) / fname
            if p.name == ".env":
                continue
            if p.suffix.lower() in exts:
                found.append(p)
    return found


def check_ast_syntax() -> None:
    print("[1/5] Running ast.parse syntax check across all Python files...", flush=True)
    py_files = _iter_project_files({".py"})
    assert len(py_files) > 0
    for p in py_files:
        src = p.read_text(encoding="utf-8")
        ast.parse(src, filename=str(p))
    print(f"[1/5] Syntax check PASSED ({len(py_files)} Python files, 0 errors).", flush=True)


def check_secret_leaks() -> None:
    print("[2/5] Scanning project source files for accidental secret leaks...", flush=True)
    scan_files = _iter_project_files({".py", ".ts", ".tsx", ".json", ".md"})
    leaks: List[str] = []
    for p in scan_files:
        if p.name == "verify_submission_integrity.py":
            continue
        text = p.read_text(encoding="utf-8", errors="ignore")
        for label, pat in SECRET_PATTERNS:
            if pat.search(text):
                leaks.append(f"{label} found in {p.relative_to(ROOT_DIR)}")
    if leaks:
        raise RuntimeError("SECRET LEAK DETECTED:\n" + "\n".join(leaks))
    print(f"[2/5] Secret scan PASSED ({len(scan_files)} files scanned, 0 leaks).", flush=True)


def check_gitignore() -> None:
    print("[3/5] Checking .gitignore hygiene rules...", flush=True)
    gi_path = ROOT_DIR / ".gitignore"
    assert gi_path.exists(), ".gitignore is missing!"
    gi_text = gi_path.read_text(encoding="utf-8")
    required_patterns = [".env", "node_modules/", ".venv/", "__pycache__/", "uploads/", "*.zip"]
    missing = [pat for pat in required_patterns if pat not in gi_text]
    assert not missing, f"Missing .gitignore patterns: {missing}"
    print("[3/5] .gitignore hygiene PASSED.", flush=True)


def run_test_suite() -> None:
    print("[4/5] Running full offline & API test suite...", flush=True)
    tests = [
        "ml_model/smoke_test.py",
        "ml_model/test_continual.py",
        "ml_model/ghost_population/test_part1_hygiene.py",
        "ml_model/ghost_population/test_part2_occupancy.py",
        "ml_model/ghost_population/test_part3_trends.py",
        "ml_model/ghost_population/test_part4_optimizer.py",
        "ml_model/ghost_population/test_part5_api.py",
    ]
    env = os.environ.copy()
    env["OPENBLAS_NUM_THREADS"] = "1"
    env["OMP_NUM_THREADS"] = "1"
    for rel in tests:
        print(f"  -> Running {rel}...", flush=True)
        res = subprocess.run([sys.executable, "-u", str(ROOT_DIR / rel)], cwd=ROOT_DIR, env=env, check=False)
        if res.returncode != 0:
            raise RuntimeError(f"Test failed ({res.returncode}): {rel}")
    print(f"[4/5] All {len(tests)} verification suites PASSED.", flush=True)


def check_frontend_build() -> None:
    print("[5/5] Verifying frontend TypeScript & Vite build (npm run build)...", flush=True)
    fe_dir = ROOT_DIR / "web" / "frontend"
    npm_cmd = "npm.cmd" if os.name == "nt" else "npm"
    res = subprocess.run([npm_cmd, "run", "build"], cwd=fe_dir, check=False)
    if res.returncode != 0:
        raise RuntimeError(f"Frontend build failed with exit code {res.returncode}")
    print("[5/5] Frontend build PASSED (0 errors).", flush=True)


def main() -> None:
    check_ast_syntax()
    check_secret_leaks()
    check_gitignore()
    run_test_suite()
    check_frontend_build()
    print("\nALL INTEGRITY, SECURITY, TEST, AND BUILD CHECKS PASSED!", flush=True)


if __name__ == "__main__":
    main()
