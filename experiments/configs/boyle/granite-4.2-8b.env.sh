# vLLM на Boyle × Granite 4.2 8B через SSH-туннель (experiments/configs/boyle/tunnel.sh).
# Остальные параметры семплирования vLLM берёт из generation_config чекпойнта.
export LLM_MODEL=granite-4.2-8b
export LLM_BASE_URL=http://127.0.0.1:18001/v1
export LLM_API_KEY=EMPTY
export LLM_PARAM_PROFILE=clean
export LLM_CONTEXT_WINDOW=32768
export LLM_MAX_TOKENS=8192
export LLM_TEMPERATURE=1.0
