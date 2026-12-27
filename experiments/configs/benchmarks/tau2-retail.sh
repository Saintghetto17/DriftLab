#!/usr/bin/env bash
# τ²-bench v2.0.0 Retail (text-v1, en, retail_50) × одна малая модель на Boyle. Аргументы
# передаются в experiments/paper1/run_tau2_series.py, например:
#   bash experiments/configs/benchmarks/tau2-retail.sh --model granite-4.2-8b
# Нужен OPENROUTER_API_KEY: через него идут симулятор пользователя и оба судьи.
# Малые модели дополнительно требуют SSH-туннель к vLLM на Boyle.
# tau2 берётся из external/tau-bench (v2.0.0), его зависимости закреплены по
# uv.lock чекаута. Исключение — litellm: tau2 требует <1.82.7, а Strands 1.42.0
# работает с закреплённой в проекте 1.110.2. Версии Strands и клиентов — как в
# остальных адаптерах.
set -euo pipefail

project="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
: "${OPENROUTER_API_KEY:?Set OPENROUTER_API_KEY in the calling shell}"
export PYTHONPATH="$project/src:$project/external/tau-bench/src"
cd "$project/experiments/paper1"

exec uv run --no-project --python 3.12 \
    --with strands-agents==1.42.0 --with litellm==1.110.2 --with mcp==1.30.0 \
    --with openai==3.57.0 --with httpx==0.28.1 \
    --with rich==14.2.0 --with tabulate==0.9.0 --with fastapi==0.121.2 \
    --with uvicorn==0.38.0 --with pandas==2.3.3 --with psutil==7.1.3 \
    --with loguru==0.7.3 --with docstring-parser==0.17.0 --with tenacity==9.1.2 \
    --with deepdiff==8.6.2 --with addict==2.4.0 --with pyyaml==6.0.3 \
    --with toml==0.10.2 --with python-dotenv==1.2.4 --with typer==0.20.0 \
    --with requests==2.34.2 --with numpy==2.3.5 \
    python run_tau2_series.py "$@"
