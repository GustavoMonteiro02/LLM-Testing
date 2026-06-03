import os
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))
os.chdir(PROJECT_ROOT)

TEST_DB_PATH = Path("/tmp/llm_eval_lab_test.db")
if TEST_DB_PATH.exists():
    TEST_DB_PATH.unlink()
TEST_REPORTS_DIR = Path("/tmp/llm_eval_lab_reports")
TEST_REPORTS_DIR.mkdir(parents=True, exist_ok=True)

os.environ["DATABASE_URL"] = f"sqlite:///{TEST_DB_PATH}"
os.environ["REPORTS_DIR"] = str(TEST_REPORTS_DIR)
