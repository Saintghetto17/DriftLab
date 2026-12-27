# vLLM на Boyle × Nemotron 3.5 Bolt через SSH-туннель (experiments/configs/boyle/tunnel.sh).
# top_p 0.95 и top_k 64 vLLM берёт из generation_config чекпойнта.
export LLM_MODEL=nemotron-bolt
export LLM_BASE_URL=http://127.0.0.1:18003/v1
export LLM_API_KEY=EMPTY
export LLM_PARAM_PROFILE=clean
export LLM_CONTEXT_WINDOW=32768
export LLM_MAX_TOKENS=8192
export LLM_TEMPERATURE=1.0
