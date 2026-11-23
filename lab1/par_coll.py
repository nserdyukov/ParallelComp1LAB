#!/usr/bin/env python3
"""
Лабораторная работа №1. Этапы 3-4: умножение матрицы на вектор на MPI
с коллективными операциями Scatterv / Gatherv. Работает для любого M
(в том числе M % size != 0 и M < size).

Запуск (из папки lab1):
    mpiexec -n 4 python par_coll.py 1000x1000
    mpiexec -n 3 python par_coll.py 5x4
    mpiexec -n 8 python par_coll.py 1001x1000
"""
import common  # ставит OMP_NUM_THREADS=1 ДО импорта numpy

import argparse
import csv
import json
import sys
import time
import traceback
from pathlib import Path

import numpy as np
from mpi4py import MPI


def split_rows(M: int, size: int):
    """Распределение M строк по size процессам: первые rem процессов получают на строку больше.
    Возвращает (rcounts, displs) в строках, списки обычных int."""
    base, rem = divmod(M, size)
    rcounts = [base + (1 if i < rem else 0) for i in range(size)]
    displs = [sum(rcounts[:i]) for i in range(size)]
    return rcounts, displs


def run(comm, data_dir: Path, repeat: int) -> None:
    rank = comm.Get_rank()
    size = comm.Get_size()

    # ---- 1. Размеры: читает процесс 0, Bcast рассылает ----
    dims = np.empty(2, dtype=np.int64)
    if rank == 0:
        dims[:] = common.read_header(data_dir)
    comm.Bcast(dims, root=0)
    M, N = int(dims[0]), int(dims[1])

    # ---- 2. Разбиение на полосы (одинаково на всех процессах) ----
    rcounts, displs = split_rows(M, size)
    counts_A = [r * N for r in rcounts]   # для Scatterv: в элементах
    displs_A = [d * N for d in displs]
    local_M = rcounts[rank]

    # ---- 3. Процесс 0 читает A и x, остальные выделяют память ----
    A = b = None
    if rank == 0:
        t0 = time.perf_counter()
        A, x = common.read_data(data_dir, M, N)
        t_read = time.perf_counter() - t0
        b = np.empty(M, dtype=np.float64)
        print(f"Набор: {data_dir.name}, M = {M}, N = {N}, процессов: {size}, чтение: {t_read:.3f} с")
        print(f"  rcounts = {rcounts}")
        print(f"  displs  = {displs}")
    else:
        x = np.empty(N, dtype=np.float64)

    A_part = np.empty((local_M, N), dtype=np.float64)
    b_part = np.empty(local_M, dtype=np.float64)

    def run_once():
        comm.Barrier()
        t0 = MPI.Wtime()

        # --- рассылка блоков A одной коллективной операцией ---
        sendA = [A, counts_A, displs_A, MPI.DOUBLE] if rank == 0 else None
        comm.Scatterv(sendA, A_part, root=0)
        # --- рассылка x ---
        comm.Bcast(x, root=0)
        t1 = MPI.Wtime()

        # --- локальное вычисление ---
        if local_M > 0:
            np.dot(A_part, x, out=b_part)
        t2 = MPI.Wtime()

        # --- сбор результата ---
        recvB = [b, rcounts, displs, MPI.DOUBLE] if rank == 0 else None
        comm.Gatherv(b_part, recvB, root=0)
        t3 = MPI.Wtime()

        return np.array([t1 - t0, t2 - t1, t3 - t2, t3 - t0])

    # ---- 4. Прогрев + повторные замеры ----
    run_once()
    runs = []
    for _ in range(repeat):
        local = run_once()
        worst = np.empty(4)
        comm.Reduce(local, worst, op=MPI.MAX, root=0)
        runs.append(worst)

    if rank != 0:
        return

    # ---- 5. Вывод, проверка, запись ----
    runs = np.array(runs)
    best = runs[np.argmin(runs[:, 3])]
    mean_total = float(runs[:, 3].mean())
    t_dist, t_comp, t_gather, t_total = (float(v) for v in best)

    print(f"Лучший из {repeat} прогонов (с):")
    print(f"  Scatterv A + Bcast x : {t_dist:.6f}")
    print(f"  вычисление           : {t_comp:.6f}")
    print(f"  Gatherv b            : {t_gather:.6f}")
    print(f"  ИТОГО                : {t_total:.6f}   (среднее {mean_total:.6f})")

    seq_json = data_dir / "Time_seq.json"
    if seq_json.exists():
        t_seq = json.loads(seq_json.read_text())["t_numpy_min"]
        print(f"T_seq (numpy.dot) = {t_seq:.6f} с")
        if t_total > 0 and t_comp > 0:
            print(f"  ускорение полное        : {t_seq / t_total:.3f}")
            print(f"  ускорение только расчёт : {t_seq / t_comp:.3f}")

    ref_file = data_dir / "Results_seq.dat"
    ref = np.loadtxt(ref_file, ndmin=1) if ref_file.exists() else np.dot(A, x)
    ok = np.allclose(b, ref, rtol=1e-9, atol=1e-10)
    print(f"Сверка с {'Results_seq.dat' if ref_file.exists() else 'numpy.dot'}: "
          f"{'OK' if ok else 'ОШИБКА'}, max |diff| = {np.max(np.abs(b - ref)):.3e}")

    if M <= 10 and N <= 10:
        np.set_printoptions(precision=4, suppress=True, linewidth=150)
        print("b =", b)

    np.savetxt(data_dir / "Results_parallel.dat", b, fmt="%.15e")

    csv_path = data_dir / "timings.csv"
    new_file = not csv_path.exists()
    with open(csv_path, "a", newline="") as f:
        w = csv.writer(f)
        if new_file:
            w.writerow(["program", "procs", "M", "N", "repeat",
                        "t_dist", "t_comp", "t_gather", "t_total_min", "t_total_mean"])
        w.writerow(["coll", size, M, N, repeat,
                    f"{t_dist:.9f}", f"{t_comp:.9f}", f"{t_gather:.9f}",
                    f"{t_total:.9f}", f"{mean_total:.9f}"])

    if not ok:
        sys.exit(1)


def main() -> None:
    comm = MPI.COMM_WORLD
    parser = argparse.ArgumentParser(description="MPI: матрица на вектор, Scatterv/Gatherv")
    parser.add_argument("data_dir", help="папка с данными или имя набора, например 1000x1000")
    parser.add_argument("--repeat", type=int, default=5, help="число замеров")
    args = parser.parse_args()

    try:
        data_dir = common.resolve_dir(args.data_dir)
        run(comm, data_dir, args.repeat)
    except Exception:
        traceback.print_exc()
        sys.stdout.flush()
        comm.Abort(1)


if __name__ == "__main__":
    main()