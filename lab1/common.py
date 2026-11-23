"""Общие функции для параллельных программ ЛР №1."""
import os

# До импорта numpy: один поток BLAS на процесс, иначе MPI-процессы
# начнут конкурировать за ядра с потоками BLAS.
for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_var, "1")

import sys
from pathlib import Path

import numpy as np


def resolve_dir(arg: str) -> Path:
    """Путь к папке или короткое имя набора (1000x1000 -> data/1000x1000)."""
    p = Path(arg)
    if p.is_dir():
        return p.resolve()
    p = Path(__file__).resolve().parent / "data" / arg
    if p.is_dir():
        return p
    sys.exit(f"Папка с данными не найдена: {arg}")


def read_header(data_dir: Path):
    M, N = (int(v) for v in (data_dir / "in.dat").read_text().split()[:2])
    return M, N


def read_array(path: Path, count: int) -> np.ndarray:
    """count чисел float64; бинарный формат определяется по размеру файла."""
    if path.stat().st_size == count * 8:
        data = np.fromfile(path, dtype=np.float64)
    else:
        data = np.fromfile(path, dtype=np.float64, sep=" ")
    if data.size != count:
        raise ValueError(f"{path.name}: ожидалось {count} чисел, прочитано {data.size}")
    return data


def read_data(data_dir: Path, M: int, N: int):
    """Возвращает A (M x N, C-order, непрерывная) и x (N)."""
    A = read_array(data_dir / "AData.dat", M * N).reshape(M, N)
    x = read_array(data_dir / "xData.dat", N)
    return np.ascontiguousarray(A), np.ascontiguousarray(x)