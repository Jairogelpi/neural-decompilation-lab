"""The jobs of modal_exploratory.py on one machine with many cores (see vm.sh). Usage, inside the machine: python research/INV-02/on_vm.py <what>"""
import importlib
import json
import os
import subprocess
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

os.environ["OPENBLAS_NUM_THREADS"] = "1"
HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), *(str(HERE.parent / d) for d in ("INV-01.07", "INV-00", "INV-03"))]


def work(module, function, job):
    return json.dumps(getattr(importlib.import_module(module), function)(job))


class Here:
    """In place of a function of Modal that asks for so many cores."""

    def __init__(self, cores):
        self.many = max(1, os.cpu_count() // cores)

    def starmap(self, jobs, order_outputs=True):
        with ProcessPoolExecutor(self.many) as pool:
            all_ = [pool.submit(work, *j) for j in jobs]
            for f in all_ if order_outputs else as_completed(all_):
                yield f.result()


if __name__ == "__main__":
    if sys.argv[1] == "tests":
        sys.exit(subprocess.run([sys.executable, "-m", "pytest", "-q", "-n", "auto", "-p", "no:cacheprovider", *(f"tests/test_{t}.py" for t in ("inv02", "inv0107", "storage", "inv03"))], cwd=HERE.parent.parent).returncode)
    import modal_exploratory as M
    M.solve, M.solve_4, M.solve_big = Here(1), Here(4), Here(16)
    M.main.info.raw_f(sys.argv[1])
