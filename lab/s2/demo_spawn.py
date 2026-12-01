"""Run me:  python run.py s2 spawn      (or: python -m lab.s2.demo_spawn)

Works on some Linux setups, breaks on Windows/macOS. Read the error, then fix THIS file
so it works everywhere. Do not change the start method.
"""
import multiprocessing as mp
import os
from concurrent.futures import ProcessPoolExecutor



def square(x):
    return x * x


def main():
    print(f"pid {os.getpid()} starting a pool")
    with ProcessPoolExecutor(2) as pool:
        print(list(pool.map(square, range(8))))


# spawn starts each child as a fresh interpreter that re-imports this module.
# Without the guard, every child would run the pool code again at import time.
if __name__ == "__main__":
    mp.set_start_method("spawn", force=True)
    main()
