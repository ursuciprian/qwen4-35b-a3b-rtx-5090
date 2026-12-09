#!/usr/bin/env bash
set -u
OUT_DIR="${OUT_DIR:-/tmp/rtx-textfile}"
mkdir -p "$OUT_DIR"
OUT="${OUT_DIR}/gpu.prom"
while true; do
  TMP="$OUT.$$"
  read -r PWR UTIL TEMP MEMU MEMT <<<"$(nvidia-smi --query-gpu=power.draw,utilization.gpu,temperature.gpu,memory.used,memory.total \
    --format=csv,noheader,nounits 2>/dev/null | head -1 | tr -d ' ' | tr ',' ' ')"
  {
    echo "# HELP gb10_gpu_power_watts GPU power draw (compat name for Grafana dashboards)."
    echo "# TYPE gb10_gpu_power_watts gauge"
    case "$PWR" in ''|*[!0-9.]*) ;; *) echo "gb10_gpu_power_watts $PWR";; esac
    echo "# HELP gb10_gpu_utilization_percent GPU compute utilisation."
    echo "# TYPE gb10_gpu_utilization_percent gauge"
    case "$UTIL" in ''|*[!0-9.]*) ;; *) echo "gb10_gpu_utilization_percent $UTIL";; esac
    echo "# HELP gb10_gpu_temperature_celsius GPU temperature."
    echo "# TYPE gb10_gpu_temperature_celsius gauge"
    case "$TEMP" in ''|*[!0-9.]*) ;; *) echo "gb10_gpu_temperature_celsius $TEMP";; esac
    echo "# HELP rtx_gpu_memory_used_mib GPU VRAM used in MiB."
    echo "# TYPE rtx_gpu_memory_used_mib gauge"
    case "$MEMU" in ''|*[!0-9.]*) ;; *) echo "rtx_gpu_memory_used_mib $MEMU";; esac
    echo "# HELP rtx_gpu_memory_total_mib GPU VRAM total in MiB."
    echo "# TYPE rtx_gpu_memory_total_mib gauge"
    case "$MEMT" in ''|*[!0-9.]*) ;; *) echo "rtx_gpu_memory_total_mib $MEMT";; esac
  } > "$TMP" && mv "$TMP" "$OUT"
  sleep 10
done
