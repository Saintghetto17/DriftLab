# vLLM на Boyle × K2-Horizon-7B через SSH-туннель (experiments/configs/boyle/tunnel.sh).
# В generation_config чекпойнта параметров семплирования нет, остаются умолчания vLLM.
export LLM_MODEL=k2-horizon-7b
export LLM_BASE_URL=http://127.0.0.1:18002/v1
export LLM_API_KEY=EMPTY
export LLM_PARAM_PROFILE=clean
export LLM_CONTEXT_WINDOW=32768
export LLM_MAX_TOKENS=8192
export LLM_TEMPERATURE=1.0
