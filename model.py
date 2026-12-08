"""Подсчёт решений и чувствительность дискретной модели."""

from collections.abc import Callable, Iterator
from fractions import Fraction

Point = tuple[int, int, int]
Counter = Callable[[int, int, int], int]
K = 500


def _naive_power(a: int, y: int, b: int) -> int:
    residue = 1
    for _ in range(y):
        residue = residue * a % b
    return residue


def count_naive(a: int, b: int, c: int) -> int:
    return sum(_naive_power(a, y, b) == c for y in range(b))


def count_fastpow(a: int, b: int, c: int) -> int:
    return sum(pow(a, y, b) == c for y in range(b))


def residues(a: int, b: int) -> Iterator[int]:
    residue = 1
    yield residue
    for _ in range(1, b):
        residue = residue * a % b
        yield residue


def count_iter(a: int, b: int, c: int) -> int:
    return sum(residue == c for residue in residues(a, b))


def sparse_exponents(b: int) -> set[int]:
    return {i * (b - 1) // (K - 1) for i in range(K)}


def count_sp_naive(a: int, b: int, c: int) -> int:
    return sum(_naive_power(a, y, b) == c for y in sparse_exponents(b))


def count_sp_fastpow(a: int, b: int, c: int) -> int:
    return sum(pow(a, y, b) == c for y in sparse_exponents(b))


def count_sp_iter(a: int, b: int, c: int) -> int:
    exponents = sparse_exponents(b)
    return sum(y in exponents and residue == c
               for y, residue in enumerate(residues(a, b)))


def perturbations(point: Point) -> Iterator[tuple[str, Point]]:
    a, b, c = point
    for step, sign in ((-1, "−"), (1, "+")):
        yield f"a{sign}1", ((a + step) % b, b, c)
        if b + step >= 2:
            new_b = b + step
            yield f"b{sign}1", (a % new_b, new_b, c % new_b)
        yield f"c{sign}1", (a, b, (c + step) % b)


def sensitivity(point: Point, neighbor: Point, count: int, new_count: int) -> Fraction:
    change = max(Fraction(abs(q - p), max(abs(p), 1))
                 for p, q in zip(point, neighbor))
    return Fraction(abs(new_count - count), max(count, 1)) / change


def condition_number(point: Point, counter: Counter = count_iter) -> Fraction:
    count = counter(*point)
    return max(sensitivity(point, neighbor, count, counter(*neighbor))
               for _, neighbor in perturbations(point) if point != neighbor)
