#!/usr/bin/env bash
# BrowseComp-Plus × OpenRouter. Один воркер на модель, аргументы передаются
# в experiments/paper1/run_browsecomp_series.py, например:
#   bash experiments/configs/benchmarks/browsecomp-openrouter.sh --model glm-5.3-flash
# Нужны OPENROUTER_API_KEY, JDK 21 из Homebrew и индекс external/browsecomp-plus/indexes/bm25.
# Версии pyserini, transformers и tokenizers взяты из uv.lock BrowseComp-Plus,
# версии Strands и клиентов — из образа Cowork.
set -euo pipefail

project="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
: "${OPENROUTER_API_KEY:?Set OPENROUTER_API_KEY in the calling shell}"
export JAVA_HOME="${JAVA_HOME:-/opt/homebrew/opt/openjdk@21/libexec/openjdk.jdk/Contents/Home}"
# pyserini 1.2.0 creates an OpenAI client at import time; BM25 never calls it.
export OPENAI_API_KEY=unused
# The judge runs in a subprocess after the tokenizer is loaded.
export TOKENIZERS_PARALLELISM=false
export PYTHONPATH="$project/src"
cd "$project/experiments/paper1"

exec uv run --no-project --python 3.12 \
    --with pyserini==1.2.0 --with transformers==4.53.2 --with tokenizers==0.21.2 \
    --with strands-agents==1.42.0 --with litellm==1.110.2 --with mcp==1.30.0 \
    --with openai==3.57.0 --with httpx==0.28.1 --with pyarrow --with numpy --with tqdm \
    python run_browsecomp_series.py "$@"
