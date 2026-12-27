#!/usr/bin/env bash
# SSH-туннель с Mac к vLLM малой модели в задании Slurm на Boyle.
# Использование: bash experiments/configs/boyle/tunnel.sh <профиль>
# Профиль задаёт локальный порт (LLM_BASE_URL в <профиль>.env.sh), порт на Boyle
# берётся из runs/serve/<job>.json задания drift-<профиль>. После старта модель
# доступна как OpenAI-совместимый endpoint, например:
#   curl http://127.0.0.1:18001/v1/models
# Оркестратор experiments/paper1/run_boyle_small.py открывает такие туннели сам.
set -euo pipefail

profile="${1:?Usage: tunnel.sh <granite-4.2-8b|k2-horizon-7b|nemotron-bolt>}"
config_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
profile_path="$config_dir/$profile.env.sh"
[[ "$profile" =~ ^[a-z0-9][a-z0-9.-]*$ && -f "$profile_path" ]] || { echo "unknown profile $profile" >&2; exit 2; }
local_port="$(sed -n 's|^export LLM_BASE_URL=http://127.0.0.1:\([0-9]*\)/v1|\1|p' "$profile_path")"

read -r job state < <(ssh boyle "squeue -h -u \$USER -n drift-$profile -o '%i %T'") || true
if [[ "${state:-}" != RUNNING ]]; then
    echo "job drift-$profile is ${state:-not queued}" >&2
    exit 1
fi
info="$(ssh boyle "cat ~/drift_lab/runs/serve/$job.json")"
remote_port="$(printf '%s' "$info" | python3 -c 'import json, sys; print(json.load(sys.stdin)["port"])')"
echo "$profile: 127.0.0.1:$local_port -> Boyle 127.0.0.1:$remote_port (job $job)"
exec ssh -N -o ExitOnForwardFailure=yes -o ServerAliveInterval=30 -o ServerAliveCountMax=3 \
    -L "$local_port:127.0.0.1:$remote_port" boyle
