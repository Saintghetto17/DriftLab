"""Score BFCL multi-turn results with the official checker of the pinned checkout.

``score_result_file`` calls ``bfcl_eval.eval_checker.eval_runner.multi_turn_runner``, the
function behind ``bfcl evaluate``, with ``--partial-eval`` semantics for subsets. The
handler is replaced by the decoder of BFCL's OpenAI Chat Completions FC handler, which is
what the official run uses for every OpenAI-compatible model in FC mode.
"""

from __future__ import annotations

import json
from pathlib import Path

from driftlab.arena.bfcl_strands import TEST_CATEGORY, fc_handler, import_bfcl


def sort_key(entry: dict) -> tuple:
    """BFCL's ``sort_key``: entries are ordered by the numeric index of their id."""
    import_bfcl()
    from bfcl_eval.utils import sort_key as bfcl_sort_key  # pyright: ignore[reportMissingImports]

    return bfcl_sort_key(entry)


def read_results(path: Path) -> list[dict]:
    """Read a BFCL result file; like ``load_file``, keep the last entry of a repeated id."""
    entries: dict[str, dict] = {}
    for line in path.read_text().splitlines():
        if line.strip():
            entry = json.loads(line)
            if "id" in entry:
                entries[entry["id"]] = entry
    return sorted(entries.values(), key=sort_key)


def score_results(
    results: list[dict], score_dir: Path, model_name: str, category: str = TEST_CATEGORY
) -> tuple[float, dict[str, dict]]:
    """Return the official accuracy and per-task verdicts for BFCL result entries.

    A task passes only if the checker marks it valid; the checker's error entry, written
    to ``score_dir`` in the official layout, gives the reason.
    """
    import_bfcl()
    from bfcl_eval.eval_checker.eval_runner import multi_turn_runner  # pyright: ignore[reportMissingImports]
    from bfcl_eval.utils import (  # pyright: ignore[reportMissingImports]
        get_directory_structure_by_category,
        load_dataset_entry,
        load_ground_truth_entry,
    )

    present = {entry["id"] for entry in results}
    prompt = [entry for entry in load_dataset_entry(category) if entry["id"] in present]
    truth = [row for row in load_ground_truth_entry(category) if row["id"] in present]
    ordered = sorted(results, key=sort_key)
    score_dir.mkdir(parents=True, exist_ok=True)
    accuracy, _ = multi_turn_runner(
        fc_handler(), ordered, prompt, truth, model_name, category, score_dir
    )
    score_file = (
        score_dir
        / model_name
        / get_directory_structure_by_category(category)
        / f"BFCL_v4_{category}_score.json"
    )
    failures = {
        row["id"]: row
        for row in map(json.loads, filter(str.strip, score_file.read_text().splitlines()))
        if "id" in row
    }
    verdicts = {}
    for entry in ordered:
        error = failures.get(entry["id"])
        if error is not None:
            error = {
                key: value
                for key, value in error.items()
                if key not in ("prompt", "inference_log", "model_result_decoded")
            }
        verdicts[entry["id"]] = {"valid": error is None, "error": error}
    return accuracy, verdicts


def score_result_file(
    result_file: Path, score_dir: Path, model_name: str, category: str = TEST_CATEGORY
) -> tuple[float, dict[str, dict]]:
    return score_results(read_results(result_file), score_dir, model_name, category)
