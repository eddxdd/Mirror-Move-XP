import logging
import os
import sys
import tempfile
from pathlib import Path

# ── Windows / Tauri subprocess stderr fix ────────────────────────────────────
# When Tauri spawns Python without a terminal, sys.stderr may be an invalid
# Windows HANDLE. tqdm (used by transformers) calls stderr.flush() which raises
# OSError [Errno 22] Invalid argument.  Redirect to devnull before any import
# that might trigger tqdm, and tell tqdm to stay silent via env var.
os.environ.setdefault("TQDM_DISABLE", "1")
os.environ.setdefault("TRANSFORMERS_NO_ADVISORY_WARNINGS", "1")
try:
    if sys.stderr is not None:
        sys.stderr.flush()
except OSError:
    sys.stderr = open(os.devnull, "w")  # noqa: WPS515

# Configure logging so every module's logger writes to the same file
# that the Tauri frontend tails for the Debug console.
_log_path = Path(tempfile.gettempdir()) / "mirror_move_xp_runtime.log"
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    handlers=[
        logging.FileHandler(str(_log_path), encoding="utf-8"),
        logging.StreamHandler(sys.stdout),
    ],
)

from mirror_move_xp_engine.api import app  # noqa: E402

if __name__ == "__main__":
    # Local entry point used by the desktop app.
    # Tauri starts this script so the UI can call the API on localhost.
    import uvicorn

    logging.getLogger(__name__).info("Engine starting on port 8765. Log: %s", _log_path)
    uvicorn.run(app, host="127.0.0.1", port=8765)

