"""Startup hook of the coverage run (README.md). A .pth file in the venv's site-packages runs it in every
Python process when COVERAGE_PROCESS_START is set:

    import os; exec(open(os.environ["LAL_COV_HOOK"]).read(), {"__name__": "lal_coverage_hook"}) if os.environ.get("COVERAGE_PROCESS_START") and os.environ.get("LAL_COV_HOOK") else None

It starts coverage (coverage.process_startup) and saves the data every SAVE_SECONDS from a daemon thread,
because the tests stop their child processes with Popen.terminate(), which on Windows ends a process
without running atexit (coverage would otherwise save nothing for the API server and the workers).
The last save also happens at a normal exit. Nothing in the application or the tests is changed.
"""
import threading
import time

import coverage

SAVE_SECONDS = 2.0
_cov = coverage.process_startup()
if _cov is not None:
    def _saver(cov=_cov):
        while True:
            time.sleep(SAVE_SECONDS)
            try:
                cov.save()
            except Exception:  # noqa: BLE001, S110  -- a failed intermediate save is repeated at the next tick / at exit
                pass

    threading.Thread(target=_saver, name="coverage-saver", daemon=True).start()
