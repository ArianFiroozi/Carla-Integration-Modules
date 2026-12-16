"""
Shared pytest configuration, fixtures, CARLA readiness guard, and lightweight
git-tracked report generator (`tests/reports/<name>.md` & `.json`).

Heavy live-CARLA artifacts (videos, .npz telemetry, plots) go into the lazy
`test_run_dir` fixture under gitignored `extra_stats/test_runs/<timestamp>/`
and NEVER touch `experiments/`.
"""

import datetime
import json
import os
import platform
import random
import socket
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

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
        "--carla-tm-port",
        action="store",
        type=int,
        default=8000,
        help="CARLA Traffic Manager port for @pytest.mark.carla tests (default: 8000).",
    )
    group.addoption(
        "--allow-sync-carla",
        action="store_true",
        default=False,
        help="Allow @pytest.mark.carla tests to run even if server is already in synchronous_mode=True.",
    )
    group.addoption(
        "--allow-existing-carla-actors",
        action="store_true",
        default=False,
        help="Allow @pytest.mark.carla tests to run even if vehicles/walkers/sensors already exist on the server.",
    )


# ---------------------------------------------------------------------------
# Two-stage CARLA readiness & isolation guard + ownership cleanup
# ---------------------------------------------------------------------------

_DYNAMIC_ACTOR_PREFIXES = ("sensor.", "vehicle.", "walker.")


def _list_dynamic_actors(world) -> List[Any]:
    return [
        a for a in world.get_actors()
        if a.type_id.startswith(_DYNAMIC_ACTOR_PREFIXES)
    ]


def snapshot_world_settings(settings) -> Dict[str, Any]:
    return {
        "synchronous_mode": bool(settings.synchronous_mode),
        "fixed_delta_seconds": settings.fixed_delta_seconds,
        "no_rendering_mode": bool(settings.no_rendering_mode),
        "substepping": bool(settings.substepping),
        "max_substep_delta_time": float(settings.max_substep_delta_time),
        "max_substeps": int(settings.max_substeps),
    }


def restore_world_settings(world, snap: Dict[str, Any]) -> None:
    settings = world.get_settings()
    settings.synchronous_mode = bool(snap["synchronous_mode"])
    settings.fixed_delta_seconds = snap["fixed_delta_seconds"]
    settings.no_rendering_mode = bool(snap["no_rendering_mode"])
    settings.substepping = bool(snap["substepping"])
    settings.max_substep_delta_time = float(snap["max_substep_delta_time"])
    settings.max_substeps = int(snap["max_substeps"])
    world.apply_settings(settings)


class _CarlaEndpointLock:
    """Non-blocking exclusive OS file lock preventing concurrent CARLA test runs on one endpoint."""

    def __init__(self, host: str, port: int) -> None:
        safe_host = host.replace(":", "_").replace("/", "_")
        lock_dir = REPO_ROOT / "extra_stats" / "test_runs"
        lock_dir.mkdir(parents=True, exist_ok=True)
        self.path = lock_dir / f".carla_lock_{safe_host}_{port}.lock"
        self._fp = None

    def acquire(self) -> Tuple[bool, str]:
        fp = open(self.path, "a+b")
        try:
            fp.seek(0)
            if fp.tell() == 0 and self.path.stat().st_size == 0:
                fp.write(b"0")
                fp.flush()
            fp.seek(0)
            if sys.platform == "win32":
                import msvcrt
                msvcrt.locking(fp.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(fp.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            fp.seek(0)
            fp.truncate()
            fp.write(f"pid={os.getpid()}\n".encode("ascii"))
            fp.flush()
            self._fp = fp
            return True, f"locked {self.path.name}"
        except OSError as exc:
            fp.close()
            return False, (
                f"Another live CARLA test process holds endpoint lock {self.path} ({exc}). "
                "Do not run live CARLA tests concurrently against the same server."
            )

    def release(self) -> None:
        if self._fp is None:
            return
        try:
            self._fp.seek(0)
            if sys.platform == "win32":
                import msvcrt
                msvcrt.locking(self._fp.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                import fcntl
                fcntl.flock(self._fp.fileno(), fcntl.LOCK_UN)
        except OSError:
            pass
        finally:
            try:
                self._fp.close()
            except OSError:
                pass
            self._fp = None


class CarlaOwnershipGuard:
    """
    Context manager tracking actors created during a live CARLA test and preserving
    the server's original WorldSettings and Traffic Manager sync mode on exit.
    Only destroys actors owned by the guarded test — never pre-existing foreign actors.

    Reuses a single persistent `carla.Client` opened in `__enter__()` because a newly
    connected `carla.Client` in synchronous mode receives an empty actor list until
    a subsequent `world.tick()`.
    """

    def __init__(self, host: str, port: int, tm_port: int = 8000, rpc_timeout: float = 10.0) -> None:
        self.host = host
        self.port = int(port)
        self.tm_port = int(tm_port)
        self.rpc_timeout = float(rpc_timeout)
        self._client = None
        self._world = None
        self.orig_settings: Optional[Dict[str, Any]] = None
        self.pre_world_id: Optional[int] = None
        self.pre_existing_dynamic_ids: Set[int] = set()
        self.extra_owned_ids: Set[int] = set()

    def _ensure_client_and_world(self):
        import carla  # noqa: WPS433
        if self._client is None:
            self._client = carla.Client(self.host, self.port)
            self._client.set_timeout(self.rpc_timeout)
        self._world = self._client.get_world()
        return self._client, self._world

    def __enter__(self) -> "CarlaOwnershipGuard":
        _, world = self._ensure_client_and_world()
        self.orig_settings = snapshot_world_settings(world.get_settings())
        self.pre_world_id = int(world.id)
        self.pre_existing_dynamic_ids = {a.id for a in _list_dynamic_actors(world)}
        self.extra_owned_ids = set()
        return self

    def register_actor(self, actor: Any) -> None:
        if actor is not None:
            self.extra_owned_ids.add(int(actor.id))

    def list_owned_actors(self, world: Any = None) -> List[Any]:
        if world is None:
            _, world = self._ensure_client_and_world()
        world_reloaded = self.pre_world_id is not None and int(world.id) != self.pre_world_id
        owned = []
        for a in _list_dynamic_actors(world):
            if world_reloaded or a.id in self.extra_owned_ids or a.id not in self.pre_existing_dynamic_ids:
                owned.append(a)
        return owned

    def _destroy_owned_batch(self, client, world, sync_mode: bool) -> int:
        import carla  # noqa: WPS433
        owned = self.list_owned_actors(world=world)
        if not owned:
            return 0

        sensors = [a for a in owned if a.type_id.startswith("sensor.")]
        walkers = [a for a in owned if a.type_id.startswith("walker.")]
        vehicles = [a for a in owned if a.type_id.startswith("vehicle.")]

        for s in sensors:
            try:
                if s.is_listening:
                    s.stop()
            except Exception:
                pass

        victims = sensors + walkers + vehicles
        client.apply_batch_sync(
            [carla.command.DestroyActor(a.id) for a in victims],
            bool(sync_mode),
        )
        return len(victims)

    def cleanup(self) -> None:
        client, world = self._ensure_client_and_world()
        cur_settings = world.get_settings()

        # Pass 1: destroy owned actors in the world's current sync/async mode
        if not cur_settings.synchronous_mode:
            try:
                world.wait_for_tick(5.0)
            except Exception:
                pass
        self._destroy_owned_batch(client, world, bool(cur_settings.synchronous_mode))

        # Restore original WorldSettings and Traffic Manager sync mode
        if self.orig_settings is not None:
            restore_world_settings(world, self.orig_settings)
            try:
                tm = client.get_trafficmanager(self.tm_port)
                tm.set_synchronous_mode(bool(self.orig_settings["synchronous_mode"]))
            except Exception:
                pass

        # Pass 2 (async verification sweep): in async mode CARLA applies DestroyActor
        # on the following frame, so wait up to 5 ticks and sweep any remaining owned actors.
        target_sync = bool(self.orig_settings["synchronous_mode"]) if self.orig_settings is not None else False
        if not target_sync:
            for _ in range(5):
                try:
                    world.wait_for_tick(5.0)
                except Exception:
                    break
                rem = self.list_owned_actors(world=world)
                if not rem:
                    break
                self._destroy_owned_batch(client, world, False)

    def __exit__(self, exc_type, exc, tb) -> None:
        self.cleanup()


def probe_carla_readiness(
    host: str = "127.0.0.1",
    port: int = 2000,
    allow_sync: bool = False,
    allow_existing_actors: bool = False,
    tcp_timeout: float = 1.0,
    rpc_timeout: float = 5.0,
) -> Tuple[bool, str]:
    """
    Two-stage CARLA server readiness + isolation check:
      1. Fast TCP connect (avoids multi-second RPC timeout when CARLA is off).
      2. CARLA RPC handshake verifying server version, world access,
         synchronous_mode == False, and 0 pre-existing dynamic actors
         (prevents disturbing an active simulation or training run).
    """
    ok, _, reason = _probe_carla_detailed(
        host=host,
        port=port,
        allow_sync=allow_sync,
        allow_existing_actors=allow_existing_actors,
        tcp_timeout=tcp_timeout,
        rpc_timeout=rpc_timeout,
    )
    return ok, reason


def _probe_carla_detailed(
    host: str = "127.0.0.1",
    port: int = 2000,
    allow_sync: bool = False,
    allow_existing_actors: bool = False,
    tcp_timeout: float = 1.0,
    rpc_timeout: float = 5.0,
) -> Tuple[bool, str, str]:
    """Returns (ok, status in {'ready','unreachable','busy'}, message)."""
    try:
        with socket.create_connection((host, port), timeout=tcp_timeout):
            pass
    except OSError as exc:
        return False, "unreachable", f"CARLA TCP port {host}:{port} not listening ({exc})"

    try:
        import carla  # noqa: WPS433
    except Exception as exc:
        return False, "unreachable", f"carla Python package not importable ({exc})"

    try:
        client = carla.Client(host, port)
        client.set_timeout(rpc_timeout)
        srv_ver = client.get_server_version()
        cli_ver = client.get_client_version()
        world = client.get_world()
        settings = world.get_settings()
        dynamic_actors = _list_dynamic_actors(world)
    except Exception as exc:
        return False, "unreachable", f"CARLA TCP open on {host}:{port} but RPC failed ({exc})"

    if getattr(settings, "synchronous_mode", False) and not allow_sync:
        return (
            False,
            "busy",
            f"CARLA server on {host}:{port} is already in synchronous_mode=True "
            "(wedged or active simulation; restart CarlaUE4.exe or pass --allow-sync-carla)",
        )

    if dynamic_actors and not allow_existing_actors:
        n_veh = sum(1 for a in dynamic_actors if a.type_id.startswith("vehicle."))
        n_wlk = sum(1 for a in dynamic_actors if a.type_id.startswith("walker."))
        n_sns = sum(1 for a in dynamic_actors if a.type_id.startswith("sensor."))
        return (
            False,
            "busy",
            f"CARLA server on {host}:{port} already has active dynamic actors "
            f"(vehicles={n_veh}, walkers={n_wlk}, sensors={n_sns}). Refusing to disturb "
            "another simulation; restart CARLA or pass --allow-existing-carla-actors.",
        )

    return (
        True,
        "ready",
        f"ready (server={srv_ver}, client={cli_ver}, sync={settings.synchronous_mode}, dynamic_actors={len(dynamic_actors)})",
    )


_CARLA_READY_CACHE: Dict[Tuple[str, int, bool, bool], Tuple[bool, str, str]] = {}


def _get_cached_carla_readiness(config: pytest.Config) -> Tuple[bool, str]:
    ok, _, reason = _get_cached_carla_detailed(config)
    return ok, reason


def _get_cached_carla_detailed(config: pytest.Config) -> Tuple[bool, str, str]:
    key = (
        str(config.getoption("--carla-host")),
        int(config.getoption("--carla-port")),
        bool(config.getoption("--allow-sync-carla")),
        bool(config.getoption("--allow-existing-carla-actors")),
    )
    if key not in _CARLA_READY_CACHE:
        _CARLA_READY_CACHE[key] = _probe_carla_detailed(*key)
    return _CARLA_READY_CACHE[key]


def pytest_runtest_setup(item: pytest.Item) -> None:
    if item.get_closest_marker("carla") is not None:
        if os.environ.get("PYTEST_XDIST_WORKER"):
            pytest.fail(
                "Parallel pytest-xdist execution of @pytest.mark.carla tests against a single "
                "CARLA server is not supported. Re-run with -n 0 (serial)."
            )

        host = str(item.config.getoption("--carla-host"))
        port = int(item.config.getoption("--carla-port"))
        lock: Optional[_CarlaEndpointLock] = getattr(item.config, "_carla_endpoint_lock", None)
        if lock is None:
            lock = _CarlaEndpointLock(host, port)
            locked, lock_msg = lock.acquire()
            if not locked:
                pytest.fail(lock_msg)
            item.config._carla_endpoint_lock = lock

        ok, status, reason = _get_cached_carla_detailed(item.config)
        if not ok:
            if status == "busy":
                pytest.fail(f"CARLA server isolation check failed: {reason}")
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
    config._carla_endpoint_lock = None
    os.environ["CARLA_TEST_HOST"] = str(config.getoption("--carla-host"))
    os.environ["CARLA_TEST_PORT"] = str(config.getoption("--carla-port"))
    os.environ["CARLA_TEST_TM_PORT"] = str(config.getoption("--carla-tm-port"))


@pytest.hookimpl(hookwrapper=True)
def pytest_runtest_makereport(item: pytest.Item, call: pytest.CallInfo):
    outcome = yield
    rep = outcome.get_result()
    collector: Optional[_ReportCollector] = getattr(item.config, "_carla_report_collector", None)
    if collector is not None:
        collector.record(rep, item)


def pytest_sessionfinish(session: pytest.Session, exitstatus: int) -> None:
    lock: Optional[_CarlaEndpointLock] = getattr(session.config, "_carla_endpoint_lock", None)
    if lock is not None:
        lock.release()
        session.config._carla_endpoint_lock = None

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
def carla_endpoint(request: pytest.FixtureRequest) -> Tuple[str, int, int]:
    return (
        str(request.config.getoption("--carla-host")),
        int(request.config.getoption("--carla-port")),
        int(request.config.getoption("--carla-tm-port")),
    )


@pytest.fixture
def carla_ownership_guard(carla_endpoint: Tuple[str, int, int]):
    host, port, tm_port = carla_endpoint
    with CarlaOwnershipGuard(host=host, port=port, tm_port=tm_port) as guard:
        yield guard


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
