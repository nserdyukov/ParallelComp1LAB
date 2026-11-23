#!/bin/bash
# Все замеры для ЛР №1. Запуск из папки lab1:  bash run_all.sh
set -e
cd "$(dirname "$0")"
LOG=run_all.log
: > "$LOG"

SETS="1000x1000 2000x2000 4000x4000"

echo "== 1. Эталон T_seq (50 повторов) ==" | tee -a "$LOG"
for d in $SETS; do
  python seq.py $d --repeat 50 --no-manual | tee -a "$LOG"
done

echo "== 2. Замеры 2/4/8 процессов, по 3 запуска ==" | tee -a "$LOG"
rm -f data/*/timings.csv
for d in $SETS; do
  for p in 2 4 8; do
    for k in 1 2 3; do
      mpiexec -n $p python par_p2p.py  $d --repeat 20 >> "$LOG"
      mpiexec -n $p python par_coll.py $d --repeat 20 >> "$LOG"
    done
    echo "готово: $d, p=$p"
  done
done

echo "== 3. Проверка произвольного M (Scatterv/Gatherv) ==" | tee -a "$LOG"
for cfg in "3 5x4" "8 5x4" "3 1000x1000" "4 1001x1000" "8 1001x1000"; do
  set -- $cfg
  echo "-n $1 $2:" | tee -a "$LOG"
  mpiexec -n $1 python par_coll.py $2 | grep -E "rcounts|Сверка" | tee -a "$LOG"
done

echo "== 4. Таблица и графики ==" | tee -a "$LOG"
python plot.py