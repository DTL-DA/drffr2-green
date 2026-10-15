#!/bin/bash
# Corrida N de la medición en la Raspberry Pi 4 (v0.3.2-arm, imagen drffr2-green:0.3.2, diseño en configs/costo_arm.yaml).
# Uso: bash ~/corrida.sh N [verificar]      (la verificación de las 42 capturas se hace una vez, en la corrida 1)
set -euo pipefail
N=$1
cd ~/drffr2-green
[ "$(git describe --tags)" = "v0.3.2-arm" ] || { echo "El repositorio no está en v0.3.2-arm"; exit 1; }
mountpoint -q /mnt/drffr2 || mount /mnt/drffr2
DOCKER=(docker run --rm --network none
  -v "/mnt/drffr2/DRFFR2/DRFFR2%22:/datos:ro" -v "/mnt/drffr2/DRFFR2/cache_green:/cache:ro"
  -v "$HOME/pesos:/pesos:ro" -e TORCH_HOME=/pesos -e DRFFR2_CACHE=/cache
  -v "$HOME/drffr2-green/reports:/app/reports" drffr2-green:0.3.2)
estado() { echo "$(date '+%F %T') | $(vcgencmd get_throttled) | $(vcgencmd measure_temp) | $(cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_governor)"; }
echo "== Corrida $N, inicio: $(estado)"
if [ "${2:-}" = verificar ]; then
  "${DOCKER[@]}" python -m drffr2.predecir --verificar --salida reports/arm/verificacion.json
  "${DOCKER[@]}" python -m drffr2.predecir --verificar --modelo goat3_boosting --salida reports/arm/verificacion_goat3.json
  echo "== Verificación lista: $(estado)"
fi
"${DOCKER[@]}" python -m drffr2.costo latencia --config configs/costo_arm.yaml --corrida "$N"
echo "== Latencia lista: $(estado)"
"${DOCKER[@]}" python -m drffr2.costo medir --config configs/costo_arm.yaml --corrida "$N"
echo "== Corrida $N, fin: $(estado)"
