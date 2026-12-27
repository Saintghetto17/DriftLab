"""Run Terminal-Bench 2.1 tasks serially through Harbor and publish per-attempt progress."""

from __future__ import annotations

import argparse
import fcntl
import json
import os
import re
import subprocess
import time
import tomllib
from datetime import UTC, datetime
from pathlib import Path

from monitor_benchmarks import ACTIVE, RUNS, UsageLog
from run_cowork_series import API_BLOCK, write_json

PAPER = Path(__file__).resolve().parent
PROJECT = PAPER.parents[1]
LAUNCHER = PROJECT / "experiments/configs/benchmarks/terminal-bench-openrouter.sh"
COLIMA_ROSETTA = PROJECT / "experiments/configs/colima-rosetta.sh"
POOL = PROJECT / "external/terminal-bench-2-1"
NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]*")
POLL_SECONDS = 30
TIMEOUT_MULTIPLIER = "2"
MAX_EMULATION_SLOWDOWN = 4.0
CALIBRATION_IMAGE = "python:3.13-slim"
CALIBRATION_CODE = (
    "import time\nt = time.perf_counter()\ns = 0\n"
    "for i in range(3_000_000):\n    s += i * i % 7\nprint(time.perf_counter() - t)"
)


def prepare(manifest: dict, series: Path) -> list[Path]:
    task_ids = [entry["task_id"] for entry in manifest["tasks"]]
    models = manifest["models"]
    identifiers = [*task_ids, *(model["profile"] for model in models)]
    if not task_ids or not models or any(not NAME.fullmatch(value) for value in identifiers):
        raise ValueError("Invalid tasks or profiles in manifest")
    if len(set(task_ids)) != len(task_ids):
        raise ValueError("Duplicate task IDs")
    if len({model["profile"] for model in models}) != len(models):
        raise ValueError("Duplicate model profiles")
    missing = [task for task in task_ids if not (POOL / task / "task.toml").is_file()]
    if missing:
        raise ValueError(f"Tasks missing from {POOL}: {missing}")
    frozen = series / "manifest.json"
    if frozen.is_file() and json.loads(frozen.read_text()) != manifest:
        raise ValueError("This series already has a different manifest")
    write_json(frozen, manifest)
    progress_dir = series / "progress"
    progress_dir.mkdir(exist_ok=True)
    (series / "logs").mkdir(exist_ok=True)
    queue = []
    for index, task in enumerate(task_ids, 1):
        for model in models:
            path = progress_dir / f"{index:03d}-{model['profile']}.json"
            if not path.exists():
                write_json(
                    path,
                    {
                        "benchmark": manifest["benchmark"],
                        "backend": "OpenRouter",
                        "model": model["profile"],
                        "model_id": model["id"],
                        "task_id": task,
                        "state": "queued",
                    },
                )
            queue.append(path)
    return queue


def trial_result(job: Path) -> dict | None:
    results = sorted(job.glob("*/result.json"))
    return json.loads(results[0].read_text()) if results else None


def finish(path: Path, record: dict, job: Path, log: Path) -> str:
    result = trial_result(job)
    texts = [log.read_text(errors="replace")]
    texts += [trial.read_text(errors="replace") for trial in job.glob("*/trial.log")]
    blocked = any(API_BLOCK.search(text) for text in texts)
    reward = None
    if result:
        rewards = (result.get("verifier_result") or {}).get("rewards") or {}
        reward = rewards.get("reward")
        agent = result.get("agent_result") or {}
        exception = result.get("exception_info") or {}
        record.update(
            reward=reward,
            exception=exception.get("exception_type"),
            prompt_tokens=agent.get("n_input_tokens"),
            cost_usd=agent.get("cost_usd"),
            stop_reason=(agent.get("metadata") or {}).get("stop_reason"),
            trial=str(next(job.glob("*/result.json")).parent.relative_to(path.parents[1])),
        )
    # A timed-out agent still gets the verifier verdict, as in the official harness.
    if reward is None:
        record["state"] = "error"
    else:
        record["state"] = "pass" if reward == 1 else "fail"
    if blocked and reward is None:
        # Keep the attempt log and allow the same task to run after billing/access is fixed.
        record["state"] = "queued"
        record.pop("started_at", None)
        record["prompt_tokens"] = record["cost_usd"] = None
    write_json(path, record)
    return "blocked" if blocked and reward is None else record["state"]


def remove_task_image(task: str) -> None:
    """Pulled task images are not removed by Harbor and would fill the VM disk."""
    config = tomllib.loads((POOL / task / "task.toml").read_text())
    image = config["environment"]["docker_image"]
    subprocess.run(["docker", "rmi", image], capture_output=True, check=False)


def run_queue(series: Path, queue: list[Path], lock, retry_errors: bool) -> int:
    consecutive_errors = 0
    tasks = [json.loads(path.read_text())["task_id"] for path in queue]
    for index, path in enumerate(queue):
        if index and tasks[index] != tasks[index - 1]:
            remove_task_image(tasks[index - 1])
        record = json.loads(path.read_text())
        if record["state"] in ACTIVE:
            job = series / "jobs" / record["job_name"]
            if finish(path, record, job, series / record["attempt_log"]) in {"pass", "fail"}:
                continue
            record = json.loads(path.read_text())
            record["state"] = "queued"
        if record["state"] != "queued" and not (retry_errors and record["state"] == "error"):
            continue
        attempt = record.get("attempt", 0) + 1
        job_name = f"{path.stem}.attempt-{attempt}"
        job = series / "jobs" / job_name
        log = series / "logs" / f"{job_name}.log"
        record.update(
            state="running",
            attempt=attempt,
            job_name=job_name,
            attempt_log=str(log.relative_to(series)),
            started_at=datetime.now(UTC).isoformat(),
            timeout_multiplier=float(TIMEOUT_MULTIPLIER),
            prompt_tokens=None,
            cost_usd=None,
        )
        usage = UsageLog()
        with log.open("xb") as stream:
            write_json(path, record)
            print(f"START {record['model']} {record['task_id']} {job_name}", flush=True)
            process = subprocess.Popen(
                [
                    "bash",
                    str(LAUNCHER),
                    record["model"],
                    record["task_id"],
                    str(series / "jobs"),
                    job_name,
                ],
                cwd=PROJECT,
                env={**os.environ, "TB_TIMEOUT_MULTIPLIER": TIMEOUT_MULTIPLIER},
                stdout=stream,
                stderr=subprocess.STDOUT,
                pass_fds=(lock.fileno(),),
            )
            while process.poll() is None:
                time.sleep(POLL_SECONDS)
                responses = sorted(job.glob("*/agent/openrouter_responses.jsonl"))
                if responses:
                    tokens, cost = usage.update(responses[0])
                    record.update(prompt_tokens=tokens, cost_usd=cost)
                # Rewriting also refreshes mtime, which the monitor uses to flag stalls.
                write_json(path, record)
        record["exit_code"] = process.returncode
        state = finish(path, record, job, log)
        print(f"{state.upper()} {record['model']} {record['task_id']}", flush=True)
        if state == "blocked":
            print(
                "Series paused: OpenRouter rejected access or payment. Resume with the same series."
            )
            return 2
        consecutive_errors = consecutive_errors + 1 if state == "error" else 0
        if consecutive_errors == 3:
            print("Series paused after three consecutive attempts without a verdict. Check logs.")
            return 3
    return 0


def wait_for_series(name: str) -> None:
    """Block until the worker of another series releases its lock."""
    lock_path = RUNS / name / ".runner.lock"
    if not lock_path.is_file():
        return
    print(f"Waiting for series {name} to finish", flush=True)
    with lock_path.open("a") as other:
        fcntl.flock(other, fcntl.LOCK_EX)
        fcntl.flock(other, fcntl.LOCK_UN)
    print(f"Series {name} released its lock", flush=True)


def calibrate(series: Path) -> bool:
    """Measure amd64 emulation slowdown and refuse to start if it is too large."""
    timings = {}
    for platform in ("linux/arm64", "linux/amd64"):
        command = ["docker", "run", "--rm", "--platform", platform, CALIBRATION_IMAGE]
        subprocess.run(
            ["docker", "pull", "-q", "--platform", platform, CALIBRATION_IMAGE],
            capture_output=True,
            check=True,
        )
        result = subprocess.run(
            [*command, "python", "-c", CALIBRATION_CODE],
            capture_output=True,
            text=True,
            check=True,
        )
        timings[platform] = float(result.stdout.strip())
    subprocess.run(["docker", "rmi", CALIBRATION_IMAGE], capture_output=True, check=False)
    slowdown = timings["linux/amd64"] / timings["linux/arm64"]
    write_json(
        series / "calibration.json",
        {
            "measured_at": datetime.now(UTC).isoformat(),
            "benchmark": "Python integer loop, 3M iterations",
            "seconds": timings,
            "amd64_slowdown": slowdown,
            "timeout_multiplier": float(TIMEOUT_MULTIPLIER),
            "max_allowed_slowdown": MAX_EMULATION_SLOWDOWN,
        },
    )
    print(f"amd64 emulation slowdown: {slowdown:.2f}x", flush=True)
    return slowdown <= MAX_EMULATION_SLOWDOWN


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=PAPER / "terminal_bench_full_89.json")
    parser.add_argument("--series", default="20261227-terminal-bench-full-89")
    parser.add_argument("--after-series", help="Start after the worker of this series exits")
    parser.add_argument(
        "--restart-colima",
        action="store_true",
        help="Before the queue, restart Colima with Rosetta and a 60 GB disk",
    )
    parser.add_argument("--prepare", action="store_true", help="Register the queue without running")
    parser.add_argument("--retry-errors", action="store_true")
    args = parser.parse_args()
    for value in filter(None, (args.series, args.after_series)):
        if not NAME.fullmatch(value):
            parser.error(f"invalid series name: {value}")
    if not args.prepare and not os.environ.get("OPENROUTER_API_KEY"):
        parser.error("set OPENROUTER_API_KEY before launching")
    series = RUNS / args.series
    series.mkdir(parents=True, exist_ok=True)
    with (series / ".runner.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            parser.error("this series already has a running worker")
        queue = prepare(json.loads(args.manifest.read_text()), series)
        print(f"{len(queue)} task/model pairs registered in {series}", flush=True)
        if args.prepare:
            return
        if args.after_series:
            wait_for_series(args.after_series)
        if args.restart_colima:
            subprocess.run(["bash", str(COLIMA_ROSETTA), "60"], check=True)
        if not calibrate(series):
            print("Series not started: amd64 emulation is too slow for the timeout multiplier.")
            raise SystemExit(4)
        raise SystemExit(run_queue(series, queue, lock, args.retry_errors))


if __name__ == "__main__":
    main()
