#!/usr/bin/env bash
# Cowork Bench × OpenRouter. Чистая задача с записью полных ответов API.
# Из DriftLab: bash experiments/configs/benchmarks/cowork-openrouter.sh [profile] [task]
# Профили: deepseek-v4.1-flash (по умолчанию), glm-5.3-flash, qwen3.8-flash.
# Нужны OPENROUTER_API_KEY, Docker-образ с текущим Strands и PostgreSQL Cowork.
# COWORK_IMAGE переопределяет тег. Аргумент 100 передаётся существующему раннеру,
# в котором max_steps сейчас не ограничивает число ходов Strands.
set -euo pipefail

config_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
profile="${1:-deepseek-v4.1-flash}"
task="${2:-sales-territory-performance-audit}"
profile_path="$config_dir/../openrouter/$profile.env.sh"
if [[ $# -gt 2 || ! "$profile" =~ ^[a-z0-9][a-z0-9.-]*$ || ! -f "$profile_path" ||
      ! "$task" =~ ^[A-Za-z0-9][A-Za-z0-9._-]*$ ]]; then
    printf 'Usage: %s [deepseek-v4.1-flash|glm-5.3-flash|qwen3.8-flash] [task]\n' "$0" >&2
    exit 2
fi

: "${OPENROUTER_API_KEY:?Set OPENROUTER_API_KEY in the calling shell}"
source "$profile_path"
cd "$config_dir/../../../external/cowork_bench"

# The public cowork-bench/cowork_bench repository contains every evaluator and
# groundtruth_workspace; agents with web access must not reach it.
export BLOCKED_HOSTS="github.com api.github.com raw.githubusercontent.com codeload.github.com objects.githubusercontent.com gist.github.com"
export AGENT_ENTRY=main_strands.py
export AGENT_PHASE_AWARE=1
export LLM_API_KEY="$OPENROUTER_API_KEY"

exec bash scripts/run_containerized.sh "$task" 100 "${COWORK_IMAGE:-cowork-pack:latest}"
