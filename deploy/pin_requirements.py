"""
Write requirements.txt with the EXACT versions installed on this computer.

Why? The saved models (models/*.joblib) only load reliably with the same
scikit-learn / numpy versions that trained them. The cloud server installs
whatever versions requirements.txt asks for, so we pin them.

Run from the project folder, with your .venv activated:
    python deploy/pin_requirements.py

Run it again whenever you retrain the models after upgrading a library.
"""
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

PACKAGES = ["pandas", "numpy", "matplotlib", "seaborn", "scikit-learn",
            "requests", "streamlit", "plotly", "joblib"]

lines = []
for name in PACKAGES:
    try:
        lines.append(f"{name}=={version(name)}")
    except PackageNotFoundError:
        raise SystemExit(f"'{name}' is not installed. Run: pip install -r requirements.txt")

out = Path(__file__).resolve().parents[1] / "requirements.txt"
out.write_text("\n".join(lines) + "\n")
print(f"Wrote {out}:")
print("\n".join(lines))
