"""Лабораторная № 1. Запуск примера: python lab.py."""

from collections import Counter
from fractions import Fraction
import subprocess
import sys
from time import perf_counter

K = 500


def _naive_power(a: int, y: int, b: int) -> int:
    residue = 1
    for _ in range(y):
        residue = residue * a % b
    return residue


def count_naive(a: int, b: int, c: int) -> int:
    count = 0
    for y in range(b):
        if _naive_power(a, y, b) == c:
            count += 1
    return count


def count_fastpow(a: int, b: int, c: int) -> int:
    return sum(pow(a, y, b) == c for y in range(b))


def residues(a, b):
    # Начинаем с a**0 = 1, в том числе при a = 0.
    residue = 1
    yield residue
    for _ in range(1, b):
        residue = residue * a % b
        yield residue


def count_iter(a: int, b: int, c: int) -> int:
    return sum(residue == c for residue in residues(a, b))


def sparse_exponents(b: int) -> set[int]:
    # // округляет вниз, а множество убирает повторы.
    return {i * (b - 1) // (K - 1) for i in range(K)}


def count_sp_naive(a: int, b: int, c: int) -> int:
    return sum(_naive_power(a, y, b) == c for y in sparse_exponents(b))


def count_sp_fastpow(a: int, b: int, c: int) -> int:
    return sum(pow(a, y, b) == c for y in sparse_exponents(b))


def count_sp_iter(a: int, b: int, c: int) -> int:
    exponents = sparse_exponents(b)
    return sum(y in exponents and residue == c
               for y, residue in enumerate(residues(a, b)))


def perturbations(point):
    a, b, c = point
    for step, sign in ((-1, "-"), (1, "+")):
        yield f"a{sign}1", ((a + step) % b, b, c)
        if b + step >= 2:
            new_b = b + step
            yield f"b{sign}1", (a % new_b, new_b, c % new_b)
        yield f"c{sign}1", (a, b, (c + step) % b)


def sensitivity(point, neighbor, count, new_count):
    input_changes = []
    for old, new in zip(point, neighbor):
        input_changes.append(Fraction(abs(new - old), max(abs(old), 1)))
    output_change = Fraction(abs(new_count - count), max(count, 1))
    return output_change / max(input_changes)


def condition_number(point, counter=count_iter):
    count = counter(*point)
    maximum = 0
    for _, neighbor in perturbations(point):
        new_count = counter(*neighbor)
        change = sensitivity(point, neighbor, count, new_count)
        maximum = max(maximum, change)
    return maximum


def demo():
    print("Точка (a, b, c) | Наивный | Быстрый | Итеративный")
    points = [(2, 7, 4), (2, 7, 3), (3, 11, 1), (0, 7, 0), (0, 7, 1)]
    for a, b, c in points:
        print((a, b, c), count_naive(a, b, c), count_fastpow(a, b, c), count_iter(a, b, c))

    point = (2, 7, 4)
    count = count_iter(*point)
    print(f"\nВозмущения {point}, исходное число решений N = {count}")
    for name, neighbor in perturbations(point):
        new_count = count_iter(*neighbor)
        change = sensitivity(point, neighbor, count, new_count)
        print(f"{name}: {neighbor}, N = {new_count}, S = {change}")
    print("Число обусловленности:", condition_number(point))
    print("\nРазреженная модель, a = 2 и c = 1")
    for b in (10**6, 10**9, 10**12):
        print(f"b = {b}: число обусловленности = {condition_number((2, b, 1), count_sp_fastpow)}")


def study():
    distribution = Counter()
    largest, worst_point = -1, None
    stable_point = None
    print("b | доля точек, где хотя бы один шаг меняет N")
    for b in range(2, 51):
        changed = 0
        for a in range(b):
            for c in range(b):
                point = (a, b, c)
                distribution[count_iter(*point)] += 1
                kappa = condition_number(point)
                if kappa > largest:
                    largest, worst_point = kappa, point
                if kappa > 0:
                    changed += 1
                elif b > 2 and stable_point is None:
                    stable_point = point
        print(f"{b:2}  {changed / b**2:7.2%}")
    print("N = 0:", distribution[0])
    print("N >= 2:", sum(freq for n, freq in distribution.items() if n >= 2))
    print("Максимум:", largest, "в точке", worst_point)
    print("Устойчивая точка:", stable_point)
    print("Частоты для гистограммы:", dict(sorted(distribution.items())))


def measure(counter, b):
    start = perf_counter()
    counter(2, b, 1)
    elapsed = perf_counter() - start
    repeats = min(10_000, max(1, int(0.1 / elapsed)))
    if repeats == 1:
        return elapsed
    start = perf_counter()
    for _ in range(repeats):
        counter(2, b, 1)
    return (perf_counter() - start) / repeats


def benchmark():
    full_sizes = (100, 300, 1000, 3000, 10**4)
    sparse_sizes = (10**3, 10**5, 10**7, 10**9, 10**12, 10**15)
    methods = [
        (count_naive, full_sizes), (count_fastpow, full_sizes), (count_iter, full_sizes),
        (count_sp_naive, sparse_sizes), (count_sp_fastpow, sparse_sizes),
        (count_sp_iter, sparse_sizes),
    ]
    for counter, sizes in methods:
        print(f"\n{counter.__name__}, время в секундах", flush=True)
        previous_time = previous_work = None
        for b in sizes:
            # Для двух медленных разреженных методов считаем число умножений.
            work = None
            if counter == count_sp_naive:
                work = sum(sparse_exponents(b))
            if counter == count_sp_iter:
                work = b - 1
            if work is not None and previous_work is not None:
                estimate = previous_time * work / previous_work
                if estimate > 60:
                    print(f"{b:16}: не выполнять (оценка {estimate:.3g} с)", flush=True)
                    continue
            try:
                command = [sys.executable, __file__, "--time", counter.__name__, str(b)]
                elapsed = float(subprocess.check_output(command, timeout=60))
            except subprocess.TimeoutExpired:
                print(f"{b:16}: не выполнять (тайм-аут 60 с)", flush=True)
                continue
            previous_time, previous_work = elapsed, work
            print(f"{b:16}: {elapsed:.6g}", flush=True)


if __name__ == "__main__":
    args = sys.argv[1:]
    if not args:
        demo()
    elif args == ["--study"]:
        study()
    elif args == ["--bench"]:
        benchmark()
    elif len(args) == 3 and args[0] == "--time":
        print(measure(globals()[args[1]], int(args[2])))
    else:
        print("Запуск: python lab.py [--study | --bench]")
