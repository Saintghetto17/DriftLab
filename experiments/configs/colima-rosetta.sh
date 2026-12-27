#!/usr/bin/env bash
# Перезапуск Colima с Rosetta для amd64-образов и увеличенным диском.
# Останавливает все контейнеры, поэтому запускать только между сериями.
# Использование: bash experiments/configs/colima-rosetta.sh [диск в ГБ, по умолчанию 60]
set -euo pipefail

disk="${1:-60}"
config="${COLIMA_HOME:-$HOME/.colima}/default/colima.yaml"
if [[ ! "$disk" =~ ^[0-9]+$ || ! -f "$config" ]]; then
    printf 'Usage: %s [disk-gb]; expects %s\n' "$0" "$config" >&2
    exit 2
fi

cp "$config" "$config.bak"
sed -i '' -E "s/^rosetta: .*/rosetta: true/; s/^disk: .*/disk: $disk/" "$config"
colima stop
colima start
colima ssh -- test -e /proc/sys/fs/binfmt_misc/rosetta
docker info --format '{{.Name}} {{.NCPU}} CPU' >/dev/null
# cowork_pg has no restart policy; Cowork attempts fail without it.
if docker container inspect cowork_pg >/dev/null 2>&1; then
    docker start cowork_pg >/dev/null
fi
colima list
