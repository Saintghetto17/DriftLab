"""Run the small models on Boyle: vLLM in Slurm, benchmark clients on this Mac.

For each model the script keeps one Slurm job ``drift-<profile>``
(``experiments/configs/boyle/serve.sbatch``) in the queue, waits until vLLM is
ready, opens an SSH tunnel from the local port of the client profile to the
port the job reports, checks one tool call, and then runs the benchmark stages
in order: BrowseComp-Plus, τ²-bench Retail, BFCL Multi-Turn Base. Each stage is
the regular series worker of that benchmark, so progress files, monitoring and
resuming work as for OpenRouter runs. When all stages are done the job is
cancelled. If the job ends early (time limit, preemption, idle exit) the script
submits it again and resumes the unfinished stage with ``--retry-errors``.

    OPENROUTER_API_KEY=... python experiments/paper1/run_boyle_small.py

The Mac must stay awake and online while jobs run; the job releases the GPU by
itself after 30 minutes without requests.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shlex
import subprocess
import threading
import time
import urllib.request
from datetime import UTC, datetime
from pathlib import Path

from monitor_benchmarks import RUNS
from run_cowork_series import write_json

PAPER = Path(__file__).resolve().parent
PROJECT = PAPER.parents[1]
BENCHMARKS = PROJECT / "experiments/configs/benchmarks"
PROFILES = PROJECT / "experiments/configs/boyle"
HOST = "boyle"
REMOTE = "~/drift_lab"
STATE = RUNS / "20261227-boyle-small"
POLL_SECONDS = 60
MODELS = ["granite-4.2-8b", "k2-horizon-7b", "nemotron-bolt"]


def stages(profile: str) -> list[tuple[str, list[str], Path]]:
    """Stage name, worker command and the progress directory it fills."""
    return [
        (
            "browsecomp-plus",
            [
                "bash",
                str(BENCHMARKS / "browsecomp-openrouter.sh"),
                "--series",
                "20261227-browsecomp-clean-100-small",
                "--group",
                "small",
                "--model",
                profile,
                "--context-window",
                "65536",
            ],
            RUNS / "20261227-browsecomp-clean-100-small/progress",
        ),
        (
            "tau2-retail",
            [
                "bash",
                str(BENCHMARKS / "tau2-retail.sh"),
                "--series",
                "20261227-tau2-retail-50-small",
                "--group",
                "small",
                "--model",
                profile,
            ],
            RUNS / "20261227-tau2-retail-50-small/progress",
        ),
        (
            "bfcl-multi-turn-base",
            [
                "bash",
                str(BENCHMARKS / "bfcl-multi-turn.sh"),
                "--series",
                "20261227-bfcl-multi-turn-base-small",
                "--group",
                "small",
                "--model",
                profile,
            ],
            RUNS / "20261227-bfcl-multi-turn-base-small/progress",
        ),
    ]


def log(profile: str, message: str) -> None:
    line = f"{datetime.now(UTC).isoformat(timespec='seconds')} {profile} {message}"
    print(line, flush=True)
    with (STATE / "orchestrator.log").open("a") as stream:
        stream.write(line + "\n")


def ssh(command: str, check: bool = True) -> str:
    result = subprocess.run(
        ["ssh", "-o", "ConnectTimeout=20", HOST, command],
        capture_output=True,
        text=True,
        check=False,
    )
    if check and result.returncode:
        raise RuntimeError(f"ssh {command!r}: {result.stderr.strip()}")
    return result.stdout.strip()


def local_port(profile: str) -> int:
    text = (PROFILES / f"{profile}.env.sh").read_text()
    return int(re.search(r"LLM_BASE_URL=http://127\.0\.0\.1:(\d+)/v1", text)[1])


def job_state(profile: str) -> tuple[str, str] | None:
    """Job ID and Slurm state of the model job, if it is queued or running."""
    for _ in range(3):
        try:
            output = ssh(f"squeue -h -u $USER -n drift-{profile} -o '%i %T'")
            break
        except RuntimeError:
            time.sleep(30)
    else:
        return None
    lines = output.splitlines()
    return tuple(lines[0].split()) if lines else None


def submit(profile: str) -> str:
    output = ssh(
        f"cd {REMOTE} && sbatch --parsable --job-name=drift-{profile} "
        f"experiments/configs/boyle/serve.sbatch {shlex.quote(profile)}"
    )
    return output.split(";")[0]


def server_info(job: str) -> dict | None:
    text = ssh(f"cat {REMOTE}/runs/serve/{job}.json 2>/dev/null", check=False)
    return json.loads(text) if text else None


def endpoint_ok(port: int) -> bool:
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/v1/models", timeout=10) as response:
            return response.status == 200
    except OSError:
        return False


class Tunnel:
    def __init__(self, local: int):
        self.local = local
        self.remote: int | None = None
        self.process: subprocess.Popen | None = None

    def ensure(self, remote: int) -> bool:
        if self.process and (self.process.poll() is not None or self.remote != remote):
            self.close()
        if not self.process:
            self.remote = remote
            self.process = subprocess.Popen(
                [
                    "ssh",
                    "-N",
                    "-o",
                    "ExitOnForwardFailure=yes",
                    "-o",
                    "ServerAliveInterval=30",
                    "-o",
                    "ServerAliveCountMax=3",
                    "-L",
                    f"{self.local}:127.0.0.1:{remote}",
                    HOST,
                ],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
            time.sleep(5)
        return endpoint_ok(self.local)

    def close(self) -> None:
        if self.process:
            self.process.terminate()
            self.process.wait()
        self.process = None


def smoke_test(profile: str, port: int) -> dict:
    """One tool-calling request: the model must return a structured tool call."""
    env = dict(
        re.findall(r"^export (\w+)=(.*)$", (PROFILES / f"{profile}.env.sh").read_text(), re.M)
    )
    body = {
        "model": env["LLM_MODEL"],
        "messages": [{"role": "user", "content": "What is the weather in Paris? Use the tool."}],
        "tools": [
            {
                "type": "function",
                "function": {
                    "name": "get_weather",
                    "description": "Current weather for a city.",
                    "parameters": {
                        "type": "object",
                        "properties": {"city": {"type": "string"}},
                        "required": ["city"],
                    },
                },
            }
        ],
        "max_tokens": int(env["LLM_MAX_TOKENS"]),
        "temperature": float(env["LLM_TEMPERATURE"]),
    }
    request = urllib.request.Request(
        f"http://127.0.0.1:{port}/v1/chat/completions",
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
    )
    started = time.time()
    with urllib.request.urlopen(request, timeout=600) as response:
        payload = json.loads(response.read())
    with urllib.request.urlopen(f"http://127.0.0.1:{port}/version", timeout=10) as response:
        version = json.loads(response.read()).get("version")
    message = payload["choices"][0]["message"]
    calls = message.get("tool_calls") or []
    return {
        "checked_at": datetime.now(UTC).isoformat(),
        "vllm_version": version,
        "seconds": round(time.time() - started, 1),
        "usage": payload.get("usage"),
        "tool_calls": calls,
        "reasoning": bool(message.get("reasoning_content") or message.get("reasoning")),
        "passed": any(call["function"]["name"] == "get_weather" for call in calls),
    }


def stage_done(progress: Path, profile: str) -> bool:
    records = [json.loads(path.read_text()) for path in progress.glob(f"*-{profile}.json")]
    return bool(records) and all(record["state"] in {"pass", "fail"} for record in records)


class Model(threading.Thread):
    def __init__(self, profile: str, stop: threading.Event):
        super().__init__(name=profile)
        self.profile = profile
        self.stop = stop
        self.tunnel = Tunnel(local_port(profile))
        self.state_path = STATE / f"{profile}.json"
        self.state = (
            json.loads(self.state_path.read_text())
            if self.state_path.is_file()
            else {"profile": self.profile, "stages": {}, "jobs": []}
        )

    def save(self) -> None:
        write_json(self.state_path, self.state)

    def remaining(self) -> list[tuple[str, list[str], Path]]:
        return [stage for stage in stages(self.profile) if stage[0] not in self.state["stages"]]

    def endpoint(self) -> bool:
        """Make sure a job exists and, once vLLM is ready, that the tunnel works."""
        job = job_state(self.profile)
        if job is None:
            job_id = submit(self.profile)
            self.state["jobs"].append(job_id)
            self.save()
            log(self.profile, f"submitted job {job_id}")
            return False
        job_id, slurm_state = job
        if slurm_state != "RUNNING":
            return False
        info = server_info(job_id)
        if not info or info["state"] != "ready":
            return False
        return self.tunnel.ensure(info["port"])

    def run(self) -> None:
        try:
            self.loop()
        except Exception as error:
            log(self.profile, f"stopped: {type(error).__name__}: {error}")
        finally:
            self.tunnel.close()

    def loop(self) -> None:
        while not self.stop.is_set() and self.remaining():
            if not self.endpoint():
                self.stop.wait(POLL_SECONDS)
                continue
            if "smoke" not in self.state:
                result = smoke_test(self.profile, self.tunnel.local)
                self.state["smoke"] = result
                self.save()
                log(self.profile, f"smoke test passed={result['passed']} in {result['seconds']}s")
                if not result["passed"]:
                    log(self.profile, "no structured tool call; cancelling the job")
                    ssh(f"scancel -n drift-{self.profile} -u $USER", check=False)
                    return
            name, command, progress = self.remaining()[0]
            attempts = self.state.setdefault("attempts", {}).get(name, 0)
            if attempts:
                command = [*command, "--retry-errors"]
            self.state["attempts"][name] = attempts + 1
            self.save()
            log(self.profile, f"start {name} (run {attempts + 1})")
            stage_log = STATE / f"{self.profile}.{name}.log"
            with stage_log.open("a") as stream:
                process = subprocess.Popen(
                    command, cwd=PROJECT, stdout=stream, stderr=subprocess.STDOUT
                )
                while process.poll() is None:
                    if self.stop.wait(POLL_SECONDS):
                        process.terminate()
                        process.wait()
                        return
                    # Reopens a dropped tunnel and resubmits the job if it ended mid-stage.
                    self.endpoint()
            if process.returncode == 0 and stage_done(progress, self.profile):
                self.state["stages"][name] = datetime.now(UTC).isoformat()
                self.save()
                log(self.profile, f"done {name}")
            else:
                log(self.profile, f"{name} exited with {process.returncode}; will resume")
                if process.returncode == 2:
                    log(self.profile, "OpenRouter rejected access or payment; pausing")
                    return
                self.stop.wait(POLL_SECONDS)
        if not self.remaining():
            ssh(f"scancel -n drift-{self.profile} -u $USER", check=False)
            log(self.profile, "all stages done, job cancelled")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", nargs="+", default=MODELS, choices=MODELS)
    args = parser.parse_args()
    if not os.environ.get("OPENROUTER_API_KEY"):
        parser.error("set OPENROUTER_API_KEY: judges and the user simulator run on OpenRouter")
    STATE.mkdir(parents=True, exist_ok=True)
    stop = threading.Event()
    workers = [Model(profile, stop) for profile in args.models]
    for worker in workers:
        worker.start()
    try:
        for worker in workers:
            worker.join()
    except KeyboardInterrupt:
        stop.set()
        for worker in workers:
            worker.join()


if __name__ == "__main__":
    main()
