#!/usr/bin/env bash
# BFCL V4 Multi-Turn × vLLM на Boyle. Один воркер на модель,
# аргументы передаются в experiments/paper1/run_bfcl_series.py, например:
#   bash experiments/configs/benchmarks/bfcl-multi-turn.sh --model granite-4.2-8b --group small
# Для моделей нужен SSH-туннель experiments/configs/boyle/tunnel.sh.
# Пакет bfcl_eval не устанавливается: его
# зависимости (numpy 1.26.4, tree_sitter 0.21.3 и др.) ставятся рядом со Strands,
# а checkout external/bfcl добавляется в PYTHONPATH. Версии Strands и клиентов —
# из образа Cowork.
set -euo pipefail

project="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
checkout="$project/external/bfcl/berkeley-function-call-leaderboard"
export TOKENIZERS_PARALLELISM=false
export PYTHONPATH="$project/src:$checkout"
cd "$project/experiments/paper1"

exec uv run --no-project --python 3.12 \
    --with strands-agents==1.42.0 --with litellm==1.110.2 --with mcp==1.30.0 \
    --with openai==3.57.0 --with httpx==0.28.1 \
    --with numpy==1.26.4 --with pandas --with mpmath==1.3.0 \
    --with tree_sitter==0.21.3 --with tree-sitter-java==0.21.0 --with tree-sitter-javascript==0.21.4 \
    --with tenacity --with overrides --with python-dotenv --with tqdm --with filelock==3.20.0 \
    python run_bfcl_series.py "$@"
