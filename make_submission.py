"""Build the submission archive SuedaEren_EH_Arasinav.zip next to the project folder.

Usage (from the project root):  python make_submission.py
Refuses to run unless the compiled Rapor.pdf exists (use --check-only to test the rest).
"""
import argparse
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent
ARCHIVE = ROOT.parent / "SuedaEren_EH_Arasinav.zip"
INCLUDE = ["Rapor.pdf", "README.md", "requirements.txt", "report_draft.tex", "pytest.ini",
           "make_submission.py", "src", "tests", "data", "configs", "docs", "results"]
EXCLUDE_PARTS = {"__pycache__", ".pytest_cache", ".git", ".venv", "venv"}
EXCLUDE_SUFFIX = {".pyc", ".pyo", ".aux", ".log", ".out", ".synctex.gz"}


def files():
    for name in INCLUDE:
        p = ROOT / name
        if p.is_file():
            yield p
        elif p.is_dir():
            for f in sorted(p.rglob("*")):
                if f.is_file() and not (set(f.relative_to(ROOT).parts) & EXCLUDE_PARTS) \
                        and f.suffix not in EXCLUDE_SUFFIX:
                    yield f


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--check-only", action="store_true", help="list files without requiring Rapor.pdf")
    ap.add_argument("--out", default=str(ARCHIVE))
    a = ap.parse_args()
    pdf = ROOT / "Rapor.pdf"
    if not a.check_only and (not pdf.exists() or pdf.stat().st_size == 0):
        sys.exit("Rapor.pdf bulunamadı: önce report_draft.tex derlenip Rapor.pdf olarak kaydedilmelidir.")
    fl = list(files())
    if a.check_only:
        print("\n".join(str(f.relative_to(ROOT)) for f in fl))
        print(f"{len(fl)} dosya")
        return
    with zipfile.ZipFile(a.out, "w", zipfile.ZIP_DEFLATED) as z:
        for f in fl:
            z.write(f, Path("SuedaEren_EH_Arasinav") / f.relative_to(ROOT))
    print(f"Arşiv oluşturuldu: {a.out} ({len(fl)} dosya)")


if __name__ == "__main__":
    main()
