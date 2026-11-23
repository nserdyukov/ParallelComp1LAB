#!/usr/bin/env python3
"""
Лабораторная работа №1. Этап 1: последовательное умножение матрицы на вектор.

Запуск (из папки lab1):
    python seq.py 1000x1000
    python seq.py data/1000x1000 --repeat 10
    python seq.py 4000x4000 --no-manual      # пропустить медленный ручной цикл

Читает:   <data_dir>/in.dat, AData.dat, xData.dat
Пишет:    <data_dir>/Results_seq.dat (эталон), <data_dir>/Time_seq.json
"""
import os

for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_var, "1")

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np


def resolve_dir(arg: str) -> Path:
    """Принимает путь к папке или короткое имя вида 1000x1000 (папка data/1000x1000)."""
    p = Path(arg)
    if p.is_dir():
        return p.resolve()
    p = Path(__file__).resolve().parent / "data" / arg
    if p.is_dir():
        return p
    sys.exit(f"Папка с данными не найдена: {arg}. Сначала запусти gen_data.py")


def read_array(path: Path, count: int) -> np.ndarray:
    """Читает count чисел float64. Формат определяется по размеру файла:
    ровно count*8 байт - бинарный, иначе - текстовый (числа через пробелы/переводы строк)."""
    if path.stat().st_size == count * 8:
        data = np.fromfile(path, dtype=np.float64)
    else:
        data = np.fromfile(path, dtype=np.float64, sep=" ")
    if data.size != count:
        sys.exit(f"{path.name}: ожидалось {count} чисел, прочитано {data.size}")
    return data


def read_input(data_dir: Path):
    M, N = (int(v) for v in (data_dir / "in.dat").read_text().split()[:2])
    A = read_array(data_dir / "AData.dat", M * N).reshape(M, N)
    x = read_array(data_dir / "xData.dat", N)
    return M, N, A, x


def matvec_manual(A: np.ndarray, x: np.ndarray) -> np.ndarray:
    """Наивное умножение: два вложенных цикла на чистом Python.
    Строка переводится в list (быстрее, чем индексировать numpy-скаляры),
    преобразование входит в замер."""
    M = A.shape[0]
    x_list = x.tolist()
    b = np.empty(M, dtype=np.float64)
    for i in range(M):
        row = A[i].tolist()
        s = 0.0
        for a_ij, x_j in zip(row, x_list):
            s += a_ij * x_j
        b[i] = s
    return b


def main() -> None:
    parser = argparse.ArgumentParser(description="Последовательное умножение матрицы на вектор")
    parser.add_argument("data_dir", help="папка с данными или имя набора, например 1000x1000")
    parser.add_argument("--repeat", type=int, default=5, help="число повторов замера numpy.dot")
    parser.add_argument("--no-manual", action="store_true",
                        help="не считать ручным циклом (для больших матриц)")
    args = parser.parse_args()

    data_dir = resolve_dir(args.data_dir)

    # --- чтение данных ---
    t0 = time.perf_counter()
    M, N, A, x = read_input(data_dir)
    t_read = time.perf_counter() - t0
    print(f"Набор: {data_dir}")
    print(f"M = {M}, N = {N}, чтение файлов: {t_read:.3f} с")
    print(f"Потоков BLAS: OMP_NUM_THREADS={os.environ['OMP_NUM_THREADS']}")

    # --- numpy.dot: прогрев + несколько замеров ---
    b_np = np.dot(A, x)                      # прогрев (подгрузка библиотек, кэш)
    times = []
    for _ in range(args.repeat):
        t0 = time.perf_counter()
        b_np = np.dot(A, x)
        times.append(time.perf_counter() - t0)
    t_np_min, t_np_mean = min(times), sum(times) / len(times)
    print(f"numpy.dot:      min = {t_np_min:.6f} с, mean = {t_np_mean:.6f} с ({args.repeat} повторов)")

    # --- ручной цикл ---
    t_manual = None
    if not args.no_manual:
        t0 = time.perf_counter()
        b_manual = matvec_manual(A, x)
        t_manual = time.perf_counter() - t0
        print(f"ручной цикл:    {t_manual:.6f} с")

        ok = np.allclose(b_manual, b_np, rtol=1e-9, atol=1e-10)
        max_diff = float(np.max(np.abs(b_manual - b_np)))
        print(f"Сверка ручной цикл / numpy.dot: {'OK' if ok else 'ОШИБКА'}, "
              f"max |diff| = {max_diff:.3e}")
        if not ok:
            sys.exit(1)

    # --- маленькие матрицы покажем целиком ---
    if M <= 10 and N <= 10:
        np.set_printoptions(precision=4, suppress=True, linewidth=150)
        print("A =\n", A)
        print("x =", x)
        print("b =", b_np)

    # --- сохранение эталона и времён ---
    np.savetxt(data_dir / "Results_seq.dat", b_np, fmt="%.15e")
    info = {
        "M": M, "N": N,
        "t_read": t_read,
        "t_numpy_min": t_np_min,
        "t_numpy_mean": t_np_mean,
        "t_manual": t_manual,
        "repeat": args.repeat,
        "blas_threads": os.environ["OMP_NUM_THREADS"],
    }
    (data_dir / "Time_seq.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
    print(f"Эталон сохранён: {data_dir / 'Results_seq.dat'}")


if __name__ == "__main__":
    main()