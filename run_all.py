"""One command to rebuild everything: data -> features -> models -> reasons -> validation -> tests.

Usage:
    python run_all.py            # full run (~2 minutes)
    python run_all.py --quick    # skip the 5-population validation suite
"""
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).parent
STEPS = [
    ("Generate synthetic applicants", ["generate_data.py"]),
    ("Build 12 features", ["features.py"]),
    ("Train models + headline result", ["train.py"]),
    ("Build decision reasons", ["reasons.py"]),
    ("Real-data check on Berka (skipped if berka_raw/ is missing)", ["berka_check.py"]),
    ("Validation suite (5 populations)", ["validate.py"]),
    ("Tests", ["-m", "pytest", "-q"]),
]


def main():
    quick = "--quick" in sys.argv
    t0 = time.time()
    for name, args in STEPS:
        if quick and args == ["validate.py"]:
            continue
        if args == ["berka_check.py"] and not (ROOT / "berka_raw" / "trans.asc").exists():
            print(f"\n=== {name} === skipped: download loan.asc, account.asc, trans.asc from "
                  "https://github.com/jlacko/berka-dataset into berka_raw/")
            continue
        print(f"\n=== {name} ===", flush=True)
        r = subprocess.run([sys.executable, *args], cwd=ROOT, check=False)
        if r.returncode != 0:
            sys.exit(f"FAILED at step: {name}")
    print(f"\nAll steps passed in {time.time() - t0:.0f}s. Start the app with:  {Path(sys.executable).name} -m streamlit run app.py")


if __name__ == "__main__":
    main()
