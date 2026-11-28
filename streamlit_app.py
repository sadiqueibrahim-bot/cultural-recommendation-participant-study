# Purpose: Streamlit Cloud entry point for the participant app.
import runpy
from pathlib import Path

app_path = Path(__file__).resolve().parent / "app.py"

if not app_path.is_file():
    raise FileNotFoundError(f"Application file not found: {app_path}")

runpy.run_path(str(app_path), run_name="__main__")
