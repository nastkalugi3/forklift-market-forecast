"""Сверка таблиц data/processed после `python update.py` с версией из git.

Зачем: цифры в README взяты из этих таблиц, поэтому код должен их воспроизводить.
Последние знаки зависят от процессора и библиотек, поэтому числа сравниваются с допуском.
"""
from __future__ import annotations

import io
import subprocess
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RELATIVE_TOLERANCE = 1e-6
ABSOLUTE_TOLERANCE = 1e-6


def git(*args: str) -> bytes:
    """Вывод команды git в корне репозитория."""
    return subprocess.run(["git", *args], cwd=ROOT, check=True, capture_output=True).stdout


def difference(name: str) -> str | None:
    """Описание расхождения файла с версией из git или None, если он совпал."""
    if not (ROOT / name).exists():
        return "файл пропал"
    expected = pd.read_csv(io.BytesIO(git("show", f"HEAD:{name}")))
    try:
        pd.testing.assert_frame_equal(pd.read_csv(ROOT / name), expected,
                                      rtol=RELATIVE_TOLERANCE, atol=ABSOLUTE_TOLERANCE)
    except AssertionError as error:
        return str(error)
    return None


def main() -> int:
    """Код возврата 1, если хотя бы одна таблица разошлась."""
    names = [n for n in git("ls-files", "-z", "data/processed").decode().split("\0") if n.endswith(".csv")]
    if not names:
        print("В data/processed нет таблиц: сверять нечего")
        return 1
    failed = {name: text for name in names if (text := difference(name))}
    for name, text in failed.items():
        print(f"РАСХОЖДЕНИЕ {name}\n{text}\n")
    print(f"Совпало таблиц: {len(names) - len(failed)} из {len(names)}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
