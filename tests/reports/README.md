# Test Suite Reports (`tests/reports/`)

This directory stores **lightweight, git-tracked** Markdown (`.md`) and JSON (`.json`) test reports generated via:

```powershell
C:\carla\.venv\Scripts\python.exe -m pytest --save-report --report-name <name>
```

- **Here (`tests/reports/`):** compact pass/fail tables, failure summaries, and empirical diagnostic properties recorded via pytest's `record_property` fixture (small text files safe to commit and diff across commits and test runs).
- **Heavy artifacts (`extra_stats/test_runs/<timestamp>/`, gitignored):** live-CARLA videos, `.npz` telemetry, and plots produced by tests requesting the `test_run_dir` fixture. Never written into `experiments/`.
