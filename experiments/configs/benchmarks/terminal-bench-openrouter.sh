#!/usr/bin/env bash
# Terminal-Bench 2.1 × OpenRouter. Одна задача агентом Strands через Harbor
# с записью полных ответов API.
# Из DriftLab: bash experiments/configs/benchmarks/terminal-bench-openrouter.sh \
#     <profile> <task> <jobs-dir> <job-name>
# Профили: deepseek-v4.1-flash, glm-5.3-flash, qwen3.8-flash. Нужен OPENROUTER_API_KEY
# и Docker. Образы задач собраны под amd64, на arm64 они идут под эмуляцией Rosetta.
# Лимиты агента и верификатора умножаются на TB_TIMEOUT_MULTIPLIER (по умолчанию 2).
set -euo pipefail

config_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
project="$(cd "$config_dir/../../.." && pwd)"
profile="${1:-}"
task="${2:-}"
jobs_dir="${3:-}"
job_name="${4:-}"
profile_path="$config_dir/../openrouter/$profile.env.sh"
task_path="$project/external/terminal-bench-2-1/$task"
if [[ $# -ne 4 || ! "$profile" =~ ^[a-z0-9][a-z0-9.-]*$ || ! -f "$profile_path" ||
      ! "$task" =~ ^[A-Za-z0-9][A-Za-z0-9._-]*$ || ! -f "$task_path/task.toml" ||
      ! "$job_name" =~ ^[A-Za-z0-9][A-Za-z0-9._-]*$ ]]; then
    printf 'Usage: %s <profile> <task> <jobs-dir> <job-name>\n' "$0" >&2
    exit 2
fi

: "${OPENROUTER_API_KEY:?Set OPENROUTER_API_KEY in the calling shell}"
source "$profile_path"
export LLM_API_KEY="$OPENROUTER_API_KEY"
export PYTHONPATH="$project/src${PYTHONPATH:+:$PYTHONPATH}"

exec uvx --from harbor==0.25.0 \
    --with strands-agents==1.42.0 \
    --with litellm==1.110.2 \
    --with mcp==1.30.0 \
    --with openai==3.57.0 \
    --with httpx==0.28.1 \
    harbor run \
    --path "$task_path" \
    --agent driftlab.arena.harbor_strands:StrandsHarborAgent \
    --model "$LLM_MODEL" \
    --agent-timeout-multiplier "${TB_TIMEOUT_MULTIPLIER:-2}" \
    --verifier-timeout-multiplier "${TB_TIMEOUT_MULTIPLIER:-2}" \
    --n-concurrent 1 \
    --yes \
    --jobs-dir "$jobs_dir" \
    --job-name "$job_name"
