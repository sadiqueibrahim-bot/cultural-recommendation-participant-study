from pathlib import Path
import runpy

APP_DIR = Path(__file__).resolve().parent
APP_FILE = APP_DIR / "app.py"

if not APP_FILE.is_file():
    raise FileNotFoundError(f"Application file not found: {APP_FILE}")

runpy.run_path(str(APP_FILE), run_name="__main__")
