#!/bin/bash
# vLLM одной малой модели на одной A100 для клиентов с Mac через SSH-туннель.
# Отправка из ~/drift_lab: sbatch --job-name=drift-<профиль> experiments/configs/boyle/serve.sbatch <профиль>
# Порт выбирается при старте и пишется в runs/serve/<job>.json, его читает
# experiments/paper1/run_boyle_small.py. Без запросов дольше IDLE_MINUTES задание
# завершается само, чтобы не держать GPU простаивающей.
#SBATCH --partition=batch
#SBATCH --gpus=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=12:00:00
#SBATCH --requeue
#SBATCH --output=logs/slurm-%x-%j.out

set -euo pipefail
profile="$1"
cd "$SLURM_SUBMIT_DIR"
config="experiments/configs/vllm/$profile.yaml"
test -f "$config"
max_model_len="${MAX_MODEL_LEN:-65536}"
idle_minutes="${IDLE_MINUTES:-30}"
mkdir -p runs/serve logs

port=$(.venv-vllm/bin/python -c 'import socket; s = socket.socket(); s.bind(("127.0.0.1", 0)); print(s.getsockname()[1])')
info="runs/serve/$SLURM_JOB_ID.json"
printf '{"job": "%s", "profile": "%s", "port": %s, "max_model_len": %s, "state": "starting", "started_at": "%s"}\n' \
    "$SLURM_JOB_ID" "$profile" "$port" "$max_model_len" "$(date -Is)" > "$info"

export HF_HUB_OFFLINE=1
.venv-vllm/bin/vllm serve --config "$config" --port "$port" --max-model-len "$max_model_len" &
server=$!
trap 'kill "$server" 2>/dev/null; wait "$server" 2>/dev/null; sed -i "s/\"state\": \"[a-z]*\"/\"state\": \"stopped\"/" "$info"' EXIT

until curl -sf "http://127.0.0.1:$port/health" >/dev/null; do
    kill -0 "$server" 2>/dev/null || { echo "vLLM exited during startup"; exit 1; }
    sleep 10
done
sed -i 's/"state": "starting"/"state": "ready"/' "$info"
echo "ready on port $port"
nvidia-smi --query-gpu=name,memory.used,memory.total --format=csv

metric() {
    curl -sf "http://127.0.0.1:$port/metrics" | awk -v name="$1" '$1 ~ "^" name {s += $NF} END {print s + 0}'
}
last=$(metric vllm:request_success_total)
idle_since=$(date +%s)
while kill -0 "$server" 2>/dev/null; do
    sleep 60
    now=$(metric vllm:request_success_total)
    running=$(metric vllm:num_requests_running)
    if [[ "$now" != "$last" || "$running" != 0 ]]; then
        last=$now
        idle_since=$(date +%s)
    elif (( $(date +%s) - idle_since > idle_minutes * 60 )); then
        echo "no requests for $idle_minutes minutes, releasing the GPU"
        exit 0
    fi
done
echo "vLLM exited"
exit 1
