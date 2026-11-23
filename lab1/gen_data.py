#!/usr/bin/env python3
"""
Генератор тестовых данных

Создаёт в папке data/<M>x<N>/ три файла:
    in.dat     - "M N"
    AData.dat  - матрица A (M x N)
    xData.dat  - вектор x (N)

Примеры:
    python gen_data.py 1000 1000
    python gen_data.py 1001 1000          # M не делится на число процессов
    python gen_data.py 4000 4000 --binary # бинарный формат
"""
import argparse
import time
from pathlib import Path

import numpy as np


def main() -> None:
    parser = argparse.ArgumentParser(description="Генератор данных для умножения матрицы на вектор")
    parser.add_argument("M", type=int, help="число строк матрицы")
    parser.add_argument("N", type=int, help="число столбцов матрицы (длина вектора x)")
    parser.add_argument("--out", type=Path, default=None,
                        help="папка вывода (по умолчанию data/<M>x<N> рядом со скриптом)")
    parser.add_argument("--seed", type=int, default=42, help="seed генератора случайных чисел")
    parser.add_argument("--binary", action="store_true",
                        help="писать A и x в бинарном формате float64 вместо текстового")
    args = parser.parse_args()

    if args.M <= 0 or args.N <= 0:
        parser.error("M и N должны быть положительными")

    M, N = args.M, args.N
    out_dir = args.out or Path(__file__).resolve().parent / "data" / f"{M}x{N}"
    out_dir.mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(args.seed)
    t0 = time.perf_counter()
    A = rng.uniform(-1.0, 1.0, size=(M, N))
    x = rng.uniform(-1.0, 1.0, size=N)

    (out_dir / "in.dat").write_text(f"{M} {N}\n", encoding="utf-8")

    if args.binary:
        A.tofile(out_dir / "AData.dat")   # float64, построчно (C-order)
        x.tofile(out_dir / "xData.dat")
        fmt = "binary float64"
    else:
        np.savetxt(out_dir / "AData.dat", A, fmt="%.8f")  # M строк по N чисел
        np.savetxt(out_dir / "xData.dat", x, fmt="%.8f")  # N строк по 1 числу
        fmt = "text"

    dt = time.perf_counter() - t0
    print(f"Готово: {M}x{N}, формат: {fmt}, папка: {out_dir}, время: {dt:.1f} с")
    for name in ("in.dat", "AData.dat", "xData.dat"):
        size_mb = (out_dir / name).stat().st_size / 1024 / 1024
        print(f"  {name:10s} {size_mb:8.2f} МБ")


if __name__ == "__main__":
    main()