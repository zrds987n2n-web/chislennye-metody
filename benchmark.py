"""Измерения времени. Необязательный worker позволяет ограничить долгий замер."""

import json
import subprocess
import sys
from pathlib import Path
from statistics import median
from time import perf_counter

import model

FULL = (100, 300, 1_000, 3_000, 10_000)
SPARSE = (1_000, 100_000, 10**7, 10**9, 10**12, 10**15)
METHODS = ("naive", "fastpow", "iter")
LIMIT = 60


def measure(method, b):
    counter = getattr(model, method)
    tick = perf_counter()
    answer = counter(2, b, 1)
    elapsed = perf_counter() - tick
    if elapsed >= 0.25:
        return {"seconds": elapsed, "answer": answer, "runs": 1}
    batch_size = min(20_000, max(1, int(0.10 / elapsed)))
    times = []
    for _ in range(7):
        tick = perf_counter()
        for _ in range(batch_size):
            counter(2, b, 1)
        times.append((perf_counter() - tick) / batch_size)
    return {"seconds": median(times), "answer": answer, "runs": 7 * batch_size}


def measured_in_process(method, b):
    output = subprocess.check_output(
        [sys.executable, __file__, "--worker", method, str(b)],
        timeout=LIMIT,
    )
    return json.loads(output)


def work(method, b):
    if method == "naive":
        return b * (b - 1) // 2
    if method == "sp_naive":
        return sum(model.sparse_exponents(b))
    return b - 1


def run():
    results = {}
    for prefix, sizes in (("", FULL), ("sp_", SPARSE)):
        for variant in METHODS:
            method = prefix + variant
            timings = {}
            results[method] = timings
            base = None
            for b in sizes:
                estimate = None
                if prefix and variant != "fastpow" and base is not None:
                    base_b, base_time = base
                    estimate = base_time * work(method, b) / work(method, base_b)
                if estimate is not None and estimate > LIMIT:
                    timings[b] = {"estimate": estimate, "base": base_b}
                    print(f"{method:12} {b:>16}: > 60 s (estimate)", flush=True)
                    continue
                try:
                    entry = measured_in_process(f"count_{method}", b)
                except subprocess.TimeoutExpired:
                    timings[b] = {"estimate": estimate, "timeout": True}
                    print(f"{method:12} {b:>16}: timeout", flush=True)
                    continue
                base = b, entry["seconds"]
                timings[b] = entry
                print(f"{method:12} {b:>16}: {entry['seconds']:.6g} s", flush=True)
    return results


if __name__ == "__main__":
    if sys.argv[1:2] == ["--worker"]:
        print(json.dumps(measure(sys.argv[2], int(sys.argv[3]))))
    else:
        destination = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("timings.json")
        destination.write_text(json.dumps(run(), indent=2) + "\n", encoding="utf-8")
