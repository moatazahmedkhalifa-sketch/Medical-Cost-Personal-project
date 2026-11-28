"""Diagnose common setup/import issues in the Medical Cost Prediction project.

Run from the project root:
    python check_project.py
"""
from pathlib import Path
import importlib
import sys

ROOT = Path(__file__).resolve().parent
REQUIRED = [
    ROOT / "src" / "__init__.py",
    ROOT / "src" / "data_loader.py",
    ROOT / "src" / "preprocessing.py",
    ROOT / "src" / "evaluate.py",
    ROOT / "src" / "predict.py",
    ROOT / "tests" / "test_prediction.py",
    ROOT / "tests" / "test_preprocessing.py",
]
DEPENDENCIES = ["numpy", "pandas", "sklearn", "joblib", "pytest"]

def report(ok, message):
    print(f"[{'OK' if ok else 'ERROR'}] {message}")
    return ok

def main():
    print("\\nMedical Cost Prediction - Project Diagnostic")
    print("=" * 48)
    all_ok = True

    cwd_ok = Path.cwd().resolve() == ROOT
    all_ok &= report(
        cwd_ok,
        f"Working directory: {Path.cwd()} "
        + ("" if cwd_ok else f"(expected project root: {ROOT})")
    )

    for path in REQUIRED:
        exists = path.exists()
        all_ok &= report(exists, f"Found {path.relative_to(ROOT)}")

    for package in DEPENDENCIES:
        try:
            importlib.import_module(package)
            all_ok &= report(True, f"Dependency available: {package}")
        except Exception as exc:
            all_ok = False
            report(False, f"Dependency {package} failed: {type(exc).__name__}: {exc}")

    # Import package modules from the project root, which is the supported usage.
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))

    for module in [
        "src.data_loader",
        "src.preprocessing",
        "src.evaluate",
        "src.predict",
    ]:
        try:
            importlib.import_module(module)
            all_ok &= report(True, f"Import works: {module}")
        except Exception as exc:
            all_ok = False
            report(False, f"Import failed: {module}: {type(exc).__name__}: {exc}")

    print("=" * 48)
    if all_ok:
        print("All basic checks passed. Run tests with: python -m pytest tests -v")
        return 0
    print("Some checks failed. Fix the ERROR lines above, then run this file again.")
    return 1

if __name__ == "__main__":
    raise SystemExit(main())
