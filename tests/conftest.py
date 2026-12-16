"""
Shared pytest configuration, fixtures, CARLA readiness guard, and lightweight
git-tracked report generator (`tests/reports/<name>.md` & `.json`).

Heavy live-CARLA artifacts (videos, .npz telemetry, plots) go into the lazy
`test_run_dir` fixture under gitignored `extra_stats/test_runs/<timestamp>/`
and NEVER touch `experiments/`.
"""

import datetime
import json
import platform
import random
import socket
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pytest
import torch

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from tests.factories import make_bc_cfg, make_reward_cfg, make_sample_norm_stats


# ---------------------------------------------------------------------------
# CLI options
# ---------------------------------------------------------------------------

def pytest_addoption(parser: pytest.Parser) -> None:
    group = parser.getgroup("carla_tests", "Carla-Integration-Modules test suite options")
    group.addoption(
        "--save-report",
        action="store_true",
        default=False,
        help="Write lightweight Markdown + JSON test reports to tests/reports/<report-name>.{md,json}.",
    )
    group.addoption(
        "--report-name",
        action="store",
        default="latest",
        help="Base filename (without extension) for reports written under tests/reports/ (default: latest).",
    )
    group.addoption(
        "--carla-host",
        action="store",
        default="127.0.0.1",
        help="CARLA RPC host for @pytest.mark.carla tests (default: 127.0.0.1).",
    )
    group.addoption(
        "--carla-port",
        action="store",
        type=int,
        default=2000,
        help="CARLA RPC port for @pytest.mark.carla tests (default: 2000).",
    )
    group.addoption(
        "--allow-sync-carla",
        action="store_true",
        default=False,
        help="Allow @pytest.mark.carla tests to run even if server is already in synchronous_mode=True.",
    )


# ---------------------------------------------------------------------------
# Two-stage CARLA readiness probe (TCP -> RPC + sync-mode guard)
# ---------------------------------------------------------------------------

def probe_carla_readiness(
    host: str = "127.0.0.1",
    port: int = 2000,
    allow_sync: bool = False,
    tcp_timeout: float = 1.0,
    rpc_timeout: float = 5.0,
) -> Tuple[bool, str]:
    """
    Two-stage CARLA server readiness check:
      1. Fast TCP connect (avoids multi-second RPC timeout when CARLA is off).
      2. CARLA RPC handshake verifying server version, world access, and
         synchronous_mode == False (prevents hanging on a wedged server or
         colliding with an active training run).
    """
    try:
        with socket.create_connection((host, port), timeout=tcp_timeout):
            pass
    except OSError as exc:
        return False, f"CARLA TCP port {host}:{port} not listening ({exc})"

    try:
        import carla  # noqa: WPS433
    except Exception as exc:
        return False, f"carla Python package not importable ({exc})"

    try:
        client = carla.Client(host, port)
        client.set_timeout(rpc_timeout)
        srv_ver = client.get_server_version()
        cli_ver = client.get_client_version()
        settings = client.get_world().get_settings()
    except Exception as exc:
        return False, f"CARLA TCP open on {host}:{port} but RPC failed ({exc})"

    if getattr(settings, "synchronous_mode", False) and not allow_sync:
        return (
            False,
            f"CARLA server on {host}:{port} is already in synchronous_mode=True "
            "(wedged or running training; restart CarlaUE4.exe or pass --allow-sync-carla)",
        )

    return True, f"ready (server={srv_ver}, client={cli_ver}, sync={settings.synchronous_mode})"


_CARLA_READY_CACHE: Dict[Tuple[str, int, bool], Tuple[bool, str]] = {}


def _get_cached_carla_readiness(config: pytest.Config) -> Tuple[bool, str]:
    key = (
        str(config.getoption("--carla-host")),
        int(config.getoption("--carla-port")),
        bool(config.getoption("--allow-sync-carla")),
    )
    if key not in _CARLA_READY_CACHE:
        _CARLA_READY_CACHE[key] = probe_carla_readiness(*key)
    return _CARLA_READY_CACHE[key]


def pytest_runtest_setup(item: pytest.Item) -> None:
    if item.get_closest_marker("carla") is not None:
        ok, reason = _get_cached_carla_readiness(item.config)
        if not ok:
            pytest.skip(f"CARLA not ready: {reason}")


# ---------------------------------------------------------------------------
# Lightweight git-tracked report collector
# ---------------------------------------------------------------------------

def _git_short_commit() -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=str(REPO_ROOT),
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=3,
        ).strip()
    except Exception:
        return "unknown"


class _ReportCollector:
    def __init__(self) -> None:
        self.started_at = datetime.datetime.now()
        self.records: Dict[str, Dict[str, Any]] = {}

    def record(self, report: pytest.TestReport, item: pytest.Item) -> None:
        nodeid = report.nodeid
        entry = self.records.setdefault(
            nodeid,
            {
                "nodeid": nodeid,
                "file": nodeid.split("::")[0],
                "outcome": "passed",
                "duration_s": 0.0,
                "markers": sorted(m.name for m in item.iter_markers()),
                "properties": {},
                "failure_message": None,
                "skip_reason": None,
            },
        )
        entry["duration_s"] += float(getattr(report, "duration", 0.0))

        for k, v in getattr(report, "user_properties", []):
            entry["properties"][str(k)] = v

        if report.when == "setup":
            if report.skipped:
                entry["outcome"] = "skipped"
                entry["skip_reason"] = _extract_short_reason(report)
            elif report.failed:
                entry["outcome"] = "error"
                entry["failure_message"] = _extract_failure_line(report)
        elif report.when == "call":
            if report.failed:
                entry["outcome"] = "failed"
                entry["failure_message"] = _extract_failure_line(report)
            elif report.skipped:
                if hasattr(report, "wasxfail"):
                    entry["outcome"] = "xfailed"
                else:
                    entry["outcome"] = "skipped"
                entry["skip_reason"] = _extract_short_reason(report)
            else:
                if hasattr(report, "wasxfail"):
                    entry["outcome"] = "xpassed"
                elif entry["outcome"] not in ("failed", "error"):
                    entry["outcome"] = "passed"
        elif report.when == "teardown" and report.failed:
            entry["outcome"] = "error"
            entry["failure_message"] = _extract_failure_line(report)


def _extract_short_reason(report: pytest.TestReport) -> str:
    lr = getattr(report, "longrepr", None)
    if isinstance(lr, tuple) and len(lr) >= 3:
        return str(lr[2]).strip()
    return str(lr).strip()[:300] if lr else ""


def _extract_failure_line(report: pytest.TestReport) -> str:
    txt = getattr(report, "longreprtext", "") or str(getattr(report, "longrepr", ""))
    lines = [ln.strip() for ln in txt.splitlines() if ln.strip()]
    for ln in lines:
        if ln.startswith("E "):
            return ln[2:].strip()[:400]
    return lines[-1][:400] if lines else "failed"


def _json_safe(obj: Any) -> Any:
    if isinstance(obj, (str, int, float, bool)) or obj is None:
        return obj
    if isinstance(obj, np.generic):
        return obj.item()
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, dict):
        return {str(k): _json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_json_safe(x) for x in obj]
    return str(obj)


def pytest_configure(config: pytest.Config) -> None:
    config._carla_report_collector = _ReportCollector()


@pytest.hookimpl(hookwrapper=True)
def pytest_runtest_makereport(item: pytest.Item, call: pytest.CallInfo):
    outcome = yield
    rep = outcome.get_result()
    collector: Optional[_ReportCollector] = getattr(item.config, "_carla_report_collector", None)
    if collector is not None:
        collector.record(rep, item)


def pytest_sessionfinish(session: pytest.Session, exitstatus: int) -> None:
    if not session.config.getoption("--save-report"):
        return
    collector: Optional[_ReportCollector] = getattr(session.config, "_carla_report_collector", None)
    if collector is None:
        return

    reports_dir = REPO_ROOT / "tests" / "reports"
    reports_dir.mkdir(parents=True, exist_ok=True)
    name = str(session.config.getoption("--report-name")).strip() or "latest"

    records = list(collector.records.values())
    counts: Dict[str, int] = {}
    for rec in records:
        counts[rec["outcome"]] = counts.get(rec["outcome"], 0) + 1

    payload = {
        "generated_at": datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "git_commit": _git_short_commit(),
        "exit_status": int(exitstatus),
        "environment": {
            "python": platform.python_version(),
            "pytest": pytest.__version__,
            "numpy": np.__version__,
            "torch": torch.__version__,
            "cuda_available": bool(torch.cuda.is_available()),
        },
        "cli_args": list(session.config.invocation_params.args),
        "totals": {
            "collected": len(records),
            "passed": counts.get("passed", 0),
            "failed": counts.get("failed", 0),
            "error": counts.get("error", 0),
            "skipped": counts.get("skipped", 0),
            "xfailed": counts.get("xfailed", 0),
            "xpassed": counts.get("xpassed", 0),
            "duration_s": round(sum(r["duration_s"] for r in records), 3),
        },
        "tests": _json_safe(records),
    }

    json_path = reports_dir / f"{name}.json"
    json_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    md_path = reports_dir / f"{name}.md"
    md_path.write_text(_render_markdown_report(name, payload), encoding="utf-8")


def _render_markdown_report(name: str, payload: Dict[str, Any]) -> str:
    t = payload["totals"]
    env = payload["environment"]
    lines: List[str] = [
        f"# Test Suite Report — `{name}`",
        "",
        f"- **Generated:** `{payload['generated_at']}` | **Git commit:** `{payload['git_commit']}` | **Exit status:** `{payload['exit_status']}`",
        f"- **Runtime:** Python `{env['python']}`, pytest `{env['pytest']}`, NumPy `{env['numpy']}`, PyTorch `{env['torch']}` (CUDA={env['cuda_available']})",
        f"- **Command args:** `{' '.join(payload['cli_args']) or '(default)'}`",
        "",
        "## Summary",
        "",
        "| Total | Passed | Failed | Errors | Skipped | Duration |",
        "|---:|---:|---:|---:|---:|---:|",
        f"| {t['collected']} | {t['passed']} | {t['failed']} | {t['error']} | {t['skipped']} | {t['duration_s']:.2f}s |",
        "",
        "## Per-File Breakdown",
        "",
        "| File | Passed | Failed/Err | Skipped |",
        "|---|---:|---:|---:|",
    ]

    by_file: Dict[str, Dict[str, int]] = {}
    for rec in payload["tests"]:
        fstats = by_file.setdefault(rec["file"], {"passed": 0, "bad": 0, "skipped": 0})
        if rec["outcome"] == "passed":
            fstats["passed"] += 1
        elif rec["outcome"] in ("failed", "error"):
            fstats["bad"] += 1
        else:
            fstats["skipped"] += 1

    for fname, st in sorted(by_file.items()):
        lines.append(f"| `{fname}` | {st['passed']} | {st['bad']} | {st['skipped']} |")

    failures = [r for r in payload["tests"] if r["outcome"] in ("failed", "error")]
    lines.append("")
    lines.append(f"## Failed / Error Tests ({len(failures)})")
    lines.append("")
    if not failures:
        lines.append("_None — all executed tests passed._")
    else:
        lines.append("| Test | Outcome | Failure Summary |")
        lines.append("|---|---|---|")
        for r in failures:
            msg = (r["failure_message"] or "").replace("|", "\\|")
            lines.append(f"| `{r['nodeid']}` | `{r['outcome']}` | {msg} |")

    with_props = [r for r in payload["tests"] if r["properties"]]
    if with_props:
        lines.append("")
        lines.append("## Recorded Diagnostic Properties")
        lines.append("")
        for r in with_props:
            lines.append(f"### `{r['nodeid']}` (`{r['outcome']}`)")
            lines.append("")
            lines.append("| Metric | Value |")
            lines.append("|---|---|")
            for k, v in r["properties"].items():
                val_str = json.dumps(v) if isinstance(v, (dict, list)) else str(v)
                val_str = val_str.replace("|", "\\|")
                lines.append(f"| `{k}` | `{val_str}` |")
            lines.append("")

    return "\n".join(lines).rstrip() + "\n"


# ---------------------------------------------------------------------------
# Shared fixtures
# ---------------------------------------------------------------------------

@pytest.fixture(scope="session")
def repo_root() -> Path:
    return REPO_ROOT


@pytest.fixture(scope="session")
def carla_readiness(request: pytest.FixtureRequest) -> Tuple[bool, str]:
    return _get_cached_carla_readiness(request.config)


@pytest.fixture(scope="session")
def test_run_dir() -> Path:
    """
    Lazily created directory under gitignored `extra_stats/test_runs/<timestamp>/`
    for heavy live-CARLA or empirical artifacts. Never pollutes `experiments/`.
    """
    stamp = datetime.datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    run_dir = REPO_ROOT / "extra_stats" / "test_runs" / stamp
    run_dir.mkdir(parents=True, exist_ok=True)
    return run_dir


@pytest.fixture
def seed_test_rng():
    def _seed(seed: int = 42) -> None:
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
    _seed(42)
    return _seed


@pytest.fixture
def default_reward_cfg():
    return make_reward_cfg()


@pytest.fixture
def default_bc_cfg():
    return make_bc_cfg()


@pytest.fixture
def sample_norm_stats():
    return make_sample_norm_stats()
