# OpenRouter × Qwen3.8 Flash. Базовый прогон агентных задач.
# Общий бюджет с DeepSeek. Режим reasoning задаёт endpoint по умолчанию.
export LLM_MODEL=qwen/qwen3.8-flash
export LLM_BASE_URL=https://openrouter.ai/api/v1
export LLM_PARAM_PROFILE=clean
export LLM_CONTEXT_WINDOW=262144
export LLM_MAX_TOKENS=65536
export LLM_TEMPERATURE=1.0
export LLM_TOP_P=0.95
export LLM_REASONING_EFFORT=
