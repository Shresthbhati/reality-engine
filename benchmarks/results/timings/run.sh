#!/usr/bin/env bash
# run.sh LABEL TIMEOUT_S cmd...  -- waits for the machine GPU lock and >=3400 MB free RAM, samples GPU memory
label=$1; limit=$2; shift 2
L="$HOME/.reality_engine/gpu.lock"
while :; do
  if mkdir "$L" 2>/dev/null; then
    free=$(powershell -NoProfile -c "(Get-CimInstance Win32_OperatingSystem).FreePhysicalMemory" | tr -d '\r')
    [ "$free" -ge 3481600 ] && break
    rmdir "$L"; echo "$(date +%T) RAM low ${free}kB"; sleep 60
  fi
  sleep 2
done
trap 'kill $S 2>/dev/null; rmdir "$L"; echo "$(date +%T) lock released"' EXIT
echo "$(date +%T) start $label, free RAM ${free}kB, gpu $(nvidia-smi --query-gpu=memory.used --format=csv,noheader)"
nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -lms 500 > C:/rr_timings/gpu_$label.csv & S=$!
timeout -k 10 $limit "$@"; rc=$?
echo "$(date +%T) end $label rc=$rc peak_gpu_MiB=$(sort -n C:/rr_timings/gpu_$label.csv | tail -1)"
