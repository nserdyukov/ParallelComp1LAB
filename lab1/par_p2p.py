#!/usr/bin/env python3
"""
Лабораторная работа №1. Этап 2: параллельное умножение матрицы на вектор
на MPI (mpi4py), точка-точка: Send / Recv. Требуется M % size == 0.

Запуск (из папки lab1):
    mpiexec -n 4 python par_p2p.py 1000x1000
    mpiexec -n 2 python par_p2p.py 8x8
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

TAG_A = 11   # метка сообщений с блоками матрицы
TAG_B = 22   # метка сообщений с частями результата


def run(comm, data_dir: Path, repeat: int) -> None:
    rank = comm.Get_rank()
    size = comm.Get_size()

    # ---- 1. Процесс 0 читает размеры, Bcast рассылает всем ----
    dims = np.empty(2, dtype=np.int64)
    if rank == 0:
        dims[:] = common.read_header(data_dir)
    comm.Bcast(dims, root=0)
    M, N = int(dims[0]), int(dims[1])

    if M % size != 0:
        if rank == 0:
            print(f"M = {M} не делится на число процессов {size}. "
                  f"Эта версия требует M % size == 0 (остаток - этап 4).")
        return  # все процессы выходят одинаково, зависаний нет
    local_M = M // size

    # ---- 2. Процесс 0 читает A и x, остальные выделяют память ----
    A = b = None
    if rank == 0:
        t0 = time.perf_counter()
        A, x = common.read_data(data_dir, M, N)
        t_read = time.perf_counter() - t0
        b = np.empty(M, dtype=np.float64)
        print(f"Набор: {data_dir.name}, M = {M}, N = {N}, процессов: {size}, "
              f"local_M = {local_M}, чтение: {t_read:.3f} с")
    else:
        x = np.empty(N, dtype=np.float64)

    A_part = np.empty((local_M, N), dtype=np.float64)
    b_part = np.empty(local_M, dtype=np.float64)

    def run_once():
        """Один полный цикл: рассылка -> вычисление -> сбор. Возвращает времена фаз."""
        comm.Barrier()
        t0 = MPI.Wtime()

        # --- рассылка блоков A: Send на 0, Recv на остальных ---
        if rank == 0:
            for dest in range(1, size):
                block = A[dest * local_M:(dest + 1) * local_M]  # непрерывный срез
                comm.Send([block, MPI.DOUBLE], dest=dest, tag=TAG_A)
            A_part[:] = A[:local_M]                              # свой блок - локально
        else:
            comm.Recv([A_part, MPI.DOUBLE], source=0, tag=TAG_A)

        # --- рассылка вектора x всем ---
        comm.Bcast(x, root=0)
        t1 = MPI.Wtime()

        # --- локальное вычисление ---
        np.dot(A_part, x, out=b_part)
        t2 = MPI.Wtime()

        # --- сбор результата: Recv на 0, Send на остальных ---
        if rank == 0:
            b[:local_M] = b_part
            for src in range(1, size):
                comm.Recv([b[src * local_M:(src + 1) * local_M], MPI.DOUBLE],
                          source=src, tag=TAG_B)
        else:
            comm.Send([b_part, MPI.DOUBLE], dest=0, tag=TAG_B)
        t3 = MPI.Wtime()

        return np.array([t1 - t0, t2 - t1, t3 - t2, t3 - t0])

    # ---- 3. Прогрев + повторные замеры ----
    run_once()
    runs = []
    for _ in range(repeat):
        local = run_once()
        worst = np.empty(4)
        # время фазы = максимум по процессам (программа ждёт самого медленного)
        comm.Reduce(local, worst, op=MPI.MAX, root=0)
        runs.append(worst)

    # ---- 4. Вывод, проверка, запись (только процесс 0) ----
    if rank != 0:
        return

    runs = np.array(runs)                     # repeat x 4
    best = runs[np.argmin(runs[:, 3])]        # прогон с минимальным полным временем
    mean_total = float(runs[:, 3].mean())
    t_dist, t_comp, t_gather, t_total = (float(v) for v in best)

    print(f"Лучший из {repeat} прогонов (с):")
    print(f"  рассылка A и x : {t_dist:.6f}")
    print(f"  вычисление     : {t_comp:.6f}")
    print(f"  сбор b         : {t_gather:.6f}")
    print(f"  ИТОГО          : {t_total:.6f}   (среднее {mean_total:.6f})")

    # сравнение с последовательной версией
    seq_json = data_dir / "Time_seq.json"
    if seq_json.exists():
        t_seq = json.loads(seq_json.read_text())["t_numpy_min"]
        print(f"T_seq (numpy.dot) = {t_seq:.6f} с")
        print(f"  ускорение полное        : {t_seq / t_total:.3f}")
        print(f"  ускорение только расчёт : {t_seq / t_comp:.3f}")

    # проверка правильности
    ref_file = data_dir / "Results_seq.dat"
    ref = np.loadtxt(ref_file) if ref_file.exists() else np.dot(A, x)
    ok = np.allclose(b, ref, rtol=1e-9, atol=1e-10)
    print(f"Сверка с {'Results_seq.dat' if ref_file.exists() else 'numpy.dot'}: "
          f"{'OK' if ok else 'ОШИБКА'}, max |diff| = {np.max(np.abs(b - ref)):.3e}")

    if M <= 10 and N <= 10:
        np.set_printoptions(precision=4, suppress=True, linewidth=150)
        print("b =", b)

    np.savetxt(data_dir / "Results_parallel.dat", b, fmt="%.15e")

    # дописываем строку в timings.csv для будущего графика
    csv_path = data_dir / "timings.csv"
    new_file = not csv_path.exists()
    with open(csv_path, "a", newline="") as f:
        w = csv.writer(f)
        if new_file:
            w.writerow(["program", "procs", "M", "N", "repeat",
                        "t_dist", "t_comp", "t_gather", "t_total_min", "t_total_mean"])
        w.writerow(["p2p", size, M, N, repeat,
                    f"{t_dist:.9f}", f"{t_comp:.9f}", f"{t_gather:.9f}",
                    f"{t_total:.9f}", f"{mean_total:.9f}"])

    if not ok:
        sys.exit(1)


def main() -> None:
    comm = MPI.COMM_WORLD
    parser = argparse.ArgumentParser(description="MPI: матрица на вектор, Send/Recv")
    parser.add_argument("data_dir", help="папка с данными или имя набора, например 1000x1000")
    parser.add_argument("--repeat", type=int, default=5, help="число замеров")
    args = parser.parse_args()

    try:
        data_dir = common.resolve_dir(args.data_dir)
        run(comm, data_dir, args.repeat)
    except Exception:
        traceback.print_exc()
        sys.stdout.flush()
        comm.Abort(1)   # иначе остальные процессы зависнут в ожидании


if __name__ == "__main__":
    main()