"""Show benchmark progress locally or in a private Telegram chat."""

from __future__ import annotations

import argparse
import html
import json
import os
import re
import sys
import time
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from decimal import Decimal
from hashlib import blake2s
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen
from zoneinfo import ZoneInfo

RUNS = Path(__file__).resolve().parent / "runs"
TERMINAL = {"pass", "fail", "error"}
ACTIVE = {"running", "verifying"}
LABELS = {
    "running": "В работе",
    "verifying": "Проверка",
    "queued": "В очереди",
    "stale": ">10 мин без событий",
}
MOSCOW = ZoneInfo("Europe/Moscow")
OUTPUT = re.compile(r"^\[\d\d:\d\d:\d\d\] +Output:\s+(.+)$", re.MULTILINE)
PHASE = re.compile(r"^\[(\d\d:\d\d:\d\d)\] (Agent|Eval) phase:", re.MULTILINE)
STATUS = re.compile(r"^([\w.-]+) exit=(\d+)$", re.MULTILINE)
REFRESH_SECONDS = 25
STALE_SECONDS = 600


@dataclass(frozen=True)
class Task:
    name: str
    state: str
    prompt_tokens: int | None = None
    cost_usd: Decimal | None = None
    started_at: datetime | None = None


@dataclass(frozen=True)
class GroupView:
    series: str
    started_at: datetime | None
    models: tuple[str, ...]
    title: str
    subtitle: str
    table: str
    details: list[tuple[str, str]]


def first_start(tasks) -> datetime | None:
    return min((task.started_at for task in tasks if task.started_at is not None), default=None)


def snapshot_start(value: str | None) -> datetime | None:
    if not value:
        return None
    started_at = datetime.fromisoformat(value)
    if started_at.tzinfo is None:
        raise ValueError("started_at must include a UTC offset")
    return started_at.astimezone(MOSCOW)


def cowork_start(dump: Path, phases: list[tuple[str, str]]) -> datetime | None:
    agent_time = next((clock for clock, phase in phases if phase == "Agent"), None)
    if agent_time is None:
        return None
    try:
        created = datetime.strptime(dump.name, "%Y%m%d-%H%M%S").replace(tzinfo=MOSCOW)
    except ValueError:
        return None
    started = datetime.combine(
        created.date(), datetime.strptime(agent_time, "%H:%M:%S").time(), tzinfo=MOSCOW
    )
    return started + timedelta(days=1) if started < created else started


def sum_known(values):
    observed = [value for value in values if value is not None]
    return sum(observed) if observed else None


@dataclass
class UsageLog:
    """Read only new lines and retain the latest usage per HTTP response."""

    inode: int = 0
    offset: int = 0
    responses: dict[str, tuple[int | None, Decimal | None]] = field(default_factory=dict)

    def update(self, path: Path):
        with path.open("rb") as stream:
            stat = os.fstat(stream.fileno())
            if stat.st_ino != self.inode or stat.st_size < self.offset:
                self.inode, self.offset = stat.st_ino, 0
                self.responses.clear()
            stream.seek(self.offset)
            while line := stream.readline():
                if not line.endswith(b"\n"):
                    break
                self.offset = stream.tell()
                if b'"prompt_tokens":' not in line:
                    continue
                try:
                    record = json.loads(line, parse_float=Decimal)
                except (ValueError, UnicodeError):
                    continue
                prompt, cost = record.get("prompt_tokens"), record.get("cost_usd")
                if prompt is not None or cost is not None:
                    response_id = record["response_id"]
                    previous_prompt, previous_cost = self.responses.get(response_id, (None, None))
                    self.responses[response_id] = (
                        prompt if prompt is not None else previous_prompt,
                        cost if cost is not None else previous_cost,
                    )
        if not self.responses:
            return None, None
        tokens, costs = zip(*self.responses.values(), strict=True)
        return sum_known(tokens), sum_known(costs)


class Monitor:
    def __init__(self, runs: Path, series: str | None = None):
        self.runs = runs
        self.series = series
        self.usage: dict[Path, UsageLog] = {}

    def table(self) -> str:
        sections = []
        for view in self.views():
            lines = [view.title, view.subtitle, view.table]
            lines.extend(f"{model} · {detail}" for model, detail in view.details)
            sections.append("\n".join(lines))
        return "\n\n".join(sections) or "Прогоны пока не зарегистрированы."

    def views(self) -> list[GroupView]:
        groups: dict[tuple[str, str, str], dict[str, list[Task]]] = defaultdict(
            lambda: defaultdict(list)
        )
        for series in sorted(self.runs.glob("*"), reverse=True):
            if not series.is_dir() or (self.series and series.name != self.series):
                continue
            if series.name.endswith("-openrouter-cowork"):
                self.read_cowork(series, groups[series.name, "Cowork Bench", "OpenRouter"])
            for path in sorted((series / "progress").glob("*.json")):
                record = json.loads(path.read_text(), parse_float=Decimal)
                state = record["state"]
                if state not in TERMINAL and state not in LABELS:
                    raise ValueError(f"{path.name}: unknown state {state!r}")
                group = series.name, record["benchmark"], record["backend"]
                attempt_log = record.get("attempt_log")
                if state in ACTIVE and attempt_log:
                    log = series / attempt_log
                    if log.is_file():
                        contents = log.read_text(errors="replace")
                        output = OUTPUT.search(contents)
                        if output:
                            groups[group][record["model"]].append(
                                self.read_cowork_task(
                                    Path(output[1].strip()), log, contents[output.end() :], None
                                )
                            )
                            continue
                if state in ACTIVE and time.time() - path.stat().st_mtime > STALE_SECONDS:
                    state = "stale"
                cost = record.get("cost_usd")
                groups[group][record["model"]].append(
                    Task(
                        record["task_id"],
                        state,
                        record.get("prompt_tokens"),
                        Decimal(str(cost)) if cost is not None else None,
                        snapshot_start(record.get("started_at")),
                    )
                )
        return [format_group(group, models) for group, models in groups.items() if models]

    def read_cowork(self, series: Path, models: dict[str, list[Task]]) -> None:
        status_path = series / "status.txt"
        status = dict(STATUS.findall(status_path.read_text())) if status_path.is_file() else {}
        for log in sorted(series.glob("*.log")):
            contents = log.read_text(errors="replace")
            outputs = list(OUTPUT.finditer(contents))
            for index, output in enumerate(outputs):
                dump = Path(output[1].strip())
                end = outputs[index + 1].start() if index + 1 < len(outputs) else len(contents)
                block = contents[output.end() : end]
                exit_code = status.get(log.stem) if index + 1 == len(outputs) else None
                models[log.stem].append(self.read_cowork_task(dump, log, block, exit_code))
            if not outputs:
                state = "error" if log.stem in status else "queued"
                models[log.stem].append(Task("ожидает каталог прогона", state))

    def read_cowork_task(self, dump: Path, log: Path, block: str, exit_code: str | None) -> Task:
        phases = PHASE.findall(block)
        state = (
            "verifying"
            if phases and phases[-1][1] == "Eval"
            else ("running" if phases else "queued")
        )
        logs = list(dump.glob("strands_*/*/openrouter_responses.jsonl"))
        latest = max(path.stat().st_mtime for path in [log, *logs])
        if time.time() - latest > STALE_SECONDS:
            state = "stale"
        if exit_code is not None:
            state = "error"
        for result in sorted(dump.glob("strands_*/*/eval_res.json")):
            try:
                verdict = json.loads(result.read_text()).get("pass")
            except json.JSONDecodeError:
                continue  # The verifier may still be writing the file.
            if isinstance(verdict, bool):
                state = "pass" if verdict else "fail"
                break
        usages = [self.usage.setdefault(path, UsageLog()).update(path) for path in logs]
        return Task(
            dump.parent.name,
            state,
            sum_known([prompt for prompt, _ in usages]),
            sum_known([cost for _, cost in usages]),
            cowork_start(dump, phases),
        )


def format_group(group, models) -> GroupView:
    series, benchmark, backend = group
    started_at = first_start(task for tasks in models.values() for task in tasks)
    start = started_at.strftime("%d.%m.%Y в %H:%M:%S МСК") if started_at else "ожидается"
    rows = [f"{'Модель':15} {'Старт':5} {'Готово':>6} {'PASS':>4} {'FAIL':>4} {'ERR':>3}"]
    details = []
    for model, tasks in models.items():
        counts = Counter(task.state for task in tasks)
        done = sum(counts[state] for state in TERMINAL)
        total = len(tasks)
        progress = f"{done}/{total}"
        model_start = first_start(tasks)
        clock = model_start.strftime("%H:%M") if model_start else "—"
        counters = (
            f"{clock:5} {progress:>6} {counts['pass']:>4} {counts['fail']:>4} {counts['error']:>3}"
        )
        name = model
        if len(model) > 15:
            rows.append(model)
            model = ""
        rows.append(f"{model:15} {counters}")
        tokens = sum_known([task.prompt_tokens for task in tasks])
        cost = sum_known([task.cost_usd for task in tasks])
        activity = []
        for state, label in LABELS.items():
            if not counts[state]:
                continue
            task_name = next(task.name for task in tasks if task.state == state)
            count = f" ({counts[state]})" if counts[state] > 1 else ""
            detail = f" · {task_name}" if state != "queued" or counts[state] == 1 else ""
            activity.append(f"{label}{count}{detail}")
        usage = []
        if tokens is not None:
            usage.append(f"{tokens:,}".replace(",", " ") + " входных токенов")
        if cost is not None:
            usage.append(f"{cost:.4f} USD")
        if usage:
            activity.append(" · ".join(usage))
        if activity:
            details.append((name, "\n".join(activity)))
    return GroupView(
        series,
        started_at,
        tuple(models),
        f"{benchmark} · {backend}",
        f"Начало замеров · {start}",
        "\n".join(rows),
        details,
    )


def telegram_text(views: list[GroupView]) -> str:
    parts = ["<b>DriftLab · прогоны</b>"]
    if not views:
        parts.append("Прогоны пока не зарегистрированы.")
    for view in views:
        section = [
            f"<b>{html.escape(view.title)}</b>",
            f"<i>{html.escape(view.subtitle)}</i>",
            f"<pre>{html.escape(view.table)}</pre>",
        ]
        section.extend(
            f"<b>{html.escape(model)}</b>\n{html.escape(detail)}" for model, detail in view.details
        )
        if len("\n".join([*parts, *section])) > 3800:
            parts.append("… Полная сводка в CLI.")
            break
        parts.extend(section)
    return "\n".join(parts)


class TelegramError(Exception):
    pass


class Telegram:
    def __init__(self, token: str):
        self.endpoint = f"https://api.telegram.org/bot{token}/"

    def call(self, method: str, **params):
        request = Request(
            self.endpoint + method,
            data=json.dumps(params).encode(),
            headers={"Content-Type": "application/json"},
        )
        try:
            with urlopen(request, timeout=REFRESH_SECONDS + 15) as result:
                payload = json.load(result)
        except HTTPError as exc:
            if method == "editMessageText" and exc.code == 400:
                # The same view can be selected on an earlier dashboard message.
                body = exc.read().decode(errors="replace")
                if "message is not modified" in body:
                    return True
            raise TelegramError(f"{method}: HTTP {exc.code}") from None
        except (URLError, TimeoutError, ValueError):
            raise TelegramError(f"{method}: ошибка соединения или ответа") from None
        if not payload.get("ok"):
            raise TelegramError(f"{method}: API {payload.get('error_code', 'error')}")
        return payload["result"]


COMMANDS = {
    "menu": "Меню монитора",
    "runs": "Выбрать запуск по дате",
    "current": "Текущая серия",
    "status": "Все серии",
}
RUNS_PER_PAGE = 5


@dataclass(frozen=True)
class SeriesChoice:
    name: str
    started_at: datetime | None
    models: tuple[str, ...]

    @property
    def key(self) -> str:
        return "series:" + blake2s(self.name.encode(), digest_size=8).hexdigest()

    @property
    def date_label(self) -> str:
        if self.started_at:
            return self.started_at.strftime("%d.%m.%Y %H:%M МСК")
        try:
            return datetime.strptime(self.name[:8], "%Y%m%d").strftime("%d.%m.%Y")
        except ValueError:
            return "Дата не указана"


def series_choices(views: list[GroupView]) -> list[SeriesChoice]:
    groups = defaultdict(list)
    for view in views:
        groups[view.series].append(view)
    choices = []
    for name, entries in groups.items():
        started = min((entry.started_at for entry in entries if entry.started_at), default=None)
        models = tuple(dict.fromkeys(model for entry in entries for model in entry.models))
        choices.append(SeriesChoice(name, started, models))
    return sorted(
        choices,
        key=lambda choice: (
            choice.started_at.strftime("%Y%m%d%H%M%S") if choice.started_at else choice.name[:8],
            choice.name,
        ),
        reverse=True,
    )


def run_picker(choices: list[SeriesChoice], page: int) -> dict:
    last = max(0, (len(choices) - 1) // RUNS_PER_PAGE)
    page = min(page, last)
    offset = page * RUNS_PER_PAGE
    text = ["<b>DriftLab · выбери запуск</b>"]
    buttons = []
    for index, choice in enumerate(choices[offset : offset + RUNS_PER_PAGE], offset + 1):
        text.append(
            f"<b>{index}. {html.escape(choice.date_label)}</b>\n"
            f"{html.escape(choice.name)} ({html.escape(', '.join(choice.models))})"
        )
        buttons.append([{"text": f"{index}. {choice.date_label}", "callback_data": choice.key}])
    if not choices:
        text.append("Прогоны пока не зарегистрированы.")
    navigation = []
    if page:
        navigation.append({"text": "← Новее", "callback_data": f"runs:{page - 1}"})
    if page < last:
        navigation.append({"text": "Раньше →", "callback_data": f"runs:{page + 1}"})
    if navigation:
        buttons.append(navigation)
    buttons.append([{"text": "Текущая серия", "callback_data": "view:current"}])
    return {
        "text": "\n\n".join(text),
        "parse_mode": "HTML",
        "reply_markup": {"inline_keyboard": buttons},
    }


def register_menu(telegram: Telegram, chat_id: int) -> None:
    telegram.call(
        "setMyCommands",
        scope={"type": "chat", "chat_id": chat_id},
        commands=[{"command": key, "description": label} for key, label in COMMANDS.items()],
    )
    telegram.call("setChatMenuButton", chat_id=chat_id, menu_button={"type": "commands"})


def dashboard(monitor: Monitor, scope: str) -> dict:
    views = monitor.views()
    choices = series_choices(views)
    if scope.startswith("runs:"):
        return run_picker(choices, int(scope.split(":")[1]))
    selected = None
    if scope == "current":
        views = [view for view in views if view.series == choices[0].name] if choices else []
    elif scope.startswith("series:"):
        selected = next((choice for choice in choices if choice.key == scope), None)
        if selected is None:
            return run_picker(choices, 0)
        views = [view for view in views if view.series == selected.name]
    refresh = scope if scope.startswith("series:") else f"view:{scope}"
    title = telegram_text(views)
    if selected:
        title = title.replace(
            "<b>DriftLab · прогоны</b>",
            f"<b>DriftLab · прогоны</b>\n<i>{html.escape(selected.name)}</i>",
            1,
        )
    return {
        "text": title,
        "parse_mode": "HTML",
        "reply_markup": {
            "inline_keyboard": [
                [
                    {
                        "text": ("✓ " if scope == mode else "") + label,
                        "callback_data": f"view:{mode}",
                    }
                    for mode, label in (("current", "Текущая серия"), ("all", "Все серии"))
                ],
                [
                    {"text": "Выбрать запуск", "callback_data": "runs:0"},
                    {"text": "↻ Обновить", "callback_data": refresh},
                ],
            ]
        },
    }


def run_bot(monitor: Monitor, telegram: Telegram, chat_id: int, *, publish: bool = False) -> None:
    offset = 0
    scope = "current"
    message_id: int | None = None
    rendered = None
    menu_registered = False
    while True:
        try:
            if not menu_registered:
                register_menu(telegram, chat_id)
                menu_registered = True
            if publish:
                rendered = dashboard(monitor, scope)
                sent = telegram.call("sendMessage", chat_id=chat_id, **rendered)
                message_id = sent["message_id"]
                publish = False
                print(f"Таблица опубликована (сообщение {message_id}).", flush=True)
            updates = telegram.call(
                "getUpdates",
                offset=offset,
                timeout=REFRESH_SECONDS,
                allowed_updates=["message", "callback_query"],
            )
            for update in updates:
                offset = update["update_id"] + 1
                callback = update.get("callback_query")
                message = callback.get("message", {}) if callback else update.get("message", {})
                chat = message.get("chat", {})
                if chat.get("id") != chat_id or chat.get("type") != "private":
                    continue
                if callback:
                    telegram.call("answerCallbackQuery", callback_query_id=callback["id"])
                    selection = callback.get("data", "")
                    if selection in {"view:current", "view:all"}:
                        scope = selection.split(":")[1]
                    elif re.fullmatch(r"runs:\d{1,6}|series:[0-9a-f]{16}", selection):
                        scope = selection
                    else:
                        continue
                    if message_id != message["message_id"]:
                        message_id, rendered = message["message_id"], None
                    continue
                command = message.get("text", "").split()
                name = command[0].split("@")[0] if command else ""
                if name in {"/start", "/status", "/current", "/menu", "/runs"}:
                    scope = {"/status": "all", "/runs": "runs:0"}.get(name, "current")
                    rendered = dashboard(monitor, scope)
                    sent = telegram.call("sendMessage", chat_id=chat_id, **rendered)
                    message_id = sent["message_id"]
            if message_id is not None:
                payload = dashboard(monitor, scope)
                if rendered != payload:
                    telegram.call(
                        "editMessageText",
                        chat_id=chat_id,
                        message_id=message_id,
                        **payload,
                    )
                    rendered = payload
        except (TelegramError, OSError, ValueError) as exc:
            print(f"Монитор: {exc}", file=sys.stderr, flush=True)
            time.sleep(5)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, default=RUNS)
    parser.add_argument("--series", help="Show a single run directory by name")
    parser.add_argument("--telegram", action="store_true", help="Serve a private Telegram chat")
    args = parser.parse_args()
    monitor = Monitor(args.runs, args.series)
    if not args.telegram:
        print(monitor.table())
        return
    token, chat_id = os.environ.get("TELEGRAM_BOT_TOKEN"), os.environ.get("TELEGRAM_CHAT_ID")
    if not token or not chat_id or not chat_id.isdecimal():
        parser.error("--telegram requires TELEGRAM_BOT_TOKEN and a private TELEGRAM_CHAT_ID")
    try:
        run_bot(monitor, Telegram(token), int(chat_id))
    except KeyboardInterrupt:
        return


if __name__ == "__main__":
    main()
