"""Формирует отчёт и графики по результатам экспериментов."""

import json
import sys
from collections import Counter
from math import log10
from pathlib import Path
from statistics import linear_regression

from benchmark import FULL, METHODS, SPARSE
from charts import make_charts
from model import (
    condition_number, count_fastpow, count_iter, count_naive,
    count_sp_fastpow, count_sp_iter, count_sp_naive, perturbations, residues,
    sensitivity,
)

CHECKS = (
    ((2, 7, 4), 2), ((2, 7, 3), 0), ((3, 11, 1), 1),
    ((0, 7, 0), 1), ((0, 7, 1), 1),
)


def table(headers, rows):
    return "\n".join(
        "| " + " | ".join(map(str, row)) + " |"
        for row in (headers, ("---",) * len(headers), *rows)
    )


def matching_counts(point, counters):
    answers = tuple(counter(*point) for counter in counters)
    if len(set(answers)) != 1:
        raise ValueError(f"{point}: {answers}")
    return answers


def timings_table(timings, prefix, sizes):
    def format_entry(entry):
        if "seconds" in entry:
            return f"{entry['seconds']:.6g}"
        if entry.get("timeout"):
            return "не выполнять (> 60 с по тайм-ауту)"
        return f"не выполнять (≈ {entry['estimate']:.3g} с от b = {entry['base']})"

    return table(
        ("b", *(f"count_{prefix}{name}, с" for name in METHODS)),
        [(b, *(format_entry(timings[prefix + name][str(b)]) for name in METHODS)) for b in sizes],
    )


def sensitivity_sections():
    points = []
    for b in (7, 11, 13, 17):
        for a in (2, 3, 5):
            c = max(range(b), key=lambda c: abs(count_iter(a, b, (c + 1) % b) - count_iter(a, b, c)))
            points.append((a, b, c))

    def changes(point):
        return {name: count_iter(*neighbor) for name, neighbor in perturbations(point)}

    c_rows, a_rows, b_rows = [], [], []
    for point in points:
        count = count_iter(*point)
        neighbors = changes(point)
        c_rows.append((*point, count, neighbors["c+1"], neighbors["c+1"] - count))
        a_rows.append((*point, count, neighbors["a−1"], neighbors["a+1"]))
        b_rows.append((*point, count, neighbors["b−1"], neighbors["b+1"]))

    sample = [(2, 7, 4), (2, 7, 3), (3, 11, 1), (0, 7, 0), (0, 7, 1),
              (2, 11, 0), (3, 13, 1), (5, 13, 0), (5, 17, 1), (2, 17, 0)]
    conditions = {p: condition_number(p) for p in sample}
    largest = max(conditions, key=conditions.__getitem__)
    transitions = [
        ((2, 7, 3), "c+1"),
        ((2, 7, 0), "b+1"),
        ((3, 10, 0), "b−1"),
    ]
    zero_rows = []
    for point, move in transitions:
        neighbor = dict(perturbations(point))[move]
        old_count, new_count = count_iter(*point), count_iter(*neighbor)
        if old_count != 0 or new_count <= 0:
            raise ValueError((point, neighbor))
        zero_rows.append((point, neighbor, move, old_count, new_count,
                          "+∞", sensitivity(point, neighbor, old_count, new_count)))
    return [
        "## Чувствительность и число обусловленности",
        "Для каждого сочетания a и b взят наименьший c с наибольшим "
        "|ΔN| при c → (c + 1) mod b. В таблицах a и b использованы те же точки.",
        table(("a", "b", "c", "N(p)", "N(c + 1)", "ΔN"), c_rows),
        table(("a", "b", "c", "N(p)", "N(a − 1)", "N(a + 1)"), a_rows),
        table(("a", "b", "c", "N(p)", "N(b − 1)", "N(b + 1)"), b_rows),
        "При изменении b меняются арифметика остатков и число проверяемых "
        "показателей y. Также a и c приводятся по новому модулю. Даже когда "
        "меняется только b, относительный шаг 1/b мал и может дать большое S. "
        "В конкретной точке самым сильным может оказаться и другое возмущение.",
        "Использованы фактические координаты p′ после приведения по модулю. "
        "Например, при переходе a = 0 → b − 1 числитель соответствующего "
        "относительного изменения параметра равен b − 1. При b = 2 шаг b − 1 недопустим.",
        table(("p", "N(p)", "κ_lab"), [(p, count_iter(*p), k) for p, k in conditions.items()]),
        f"В выборке максимум κ_lab = {conditions[largest]} достигается в точке {largest}. "
        f"В точке (2, 7, 4) с N = 2 получаем κ_lab = {conditions[(2, 7, 4)]}, "
        f"а в точке (2, 7, 3) с N = 0 получаем κ_lab = {conditions[(2, 7, 3)]}.",
        "При переходе от нуля к положительному результату строгая относительная "
        "дробь делит положительное число на ноль. Она не определена как "
        "вещественное число, а в расширенном смысле даёт +∞. "
        "Регуляризация заменяет ноль в знаменателе на единицу.",
        table(("p", "p′", "Шаг", "N(p)", "N(p′)", "Строгая S", "Регуляризованная S"), zero_rows),
    ]


def small_study():
    # Одна последовательность остатков даёт одновременно ответы для всех c.
    counts = {(a, b): Counter(residues(a, b)) for b in range(2, 52) for a in range(b)}

    def lookup(a, b, c):
        return counts[a, b][c]

    distribution, shares = Counter(), {}
    stable = None
    largest_value, largest_point = -1, None
    for b in range(2, 51):
        changed_count = 0
        for a in range(b):
            for c in range(b):
                point = (a, b, c)
                distribution[lookup(*point)] += 1
                kappa = condition_number(point, lookup)
                if kappa:
                    changed_count += 1
                elif b > 2 and stable is None:
                    stable = point
                if kappa > largest_value:
                    largest_value, largest_point = kappa, point
        shares[b] = changed_count / b**2

    sections = [
        "## Исследование при b ≤ 50",
        f"Всего точек **{sum(distribution.values())}**. "
        f"Из них **{distribution[0]}** с N = 0 и "
        f"**{sum(count for n, count in distribution.items() if n >= 2)}** с N ≥ 2.",
        f"Максимум κ_lab = **{largest_value}**. Одна из точек максимума {largest_point} "
        f"имеет N = {lookup(*largest_point)}. "
        f"В устойчивой точке {stable} и всех шести соседях N = {lookup(*stable)}.",
        "В расчёте для b = 50 разрешён сосед с b′ = 51. "
        "Для каждого b доля равна числу точек хотя бы с одним ΔN ≠ 0, делённому на b².",
        "![Гистограмма числа решений](plots/distribution.svg)",
        "![Доля точек с ненулевым изменением](plots/changes.svg)",
    ]
    return sections, distribution, shares


def sparse_sections(timings):
    rows = []
    for b in (1_000, 100_000):
        for a, c in ((2, 1), (0, 0), (b - 1, b - 1)):
            answers = matching_counts(
                (a, b, c), (count_sp_naive, count_sp_fastpow, count_sp_iter)
            )
            rows.append((a, b, c, *answers))

    condition_rows = []
    for b in (10**6, 10**9, 10**12):
        point = (2, b, 1)
        count = count_sp_fastpow(*point)
        for name, neighbor in perturbations(point):
            new_count = count_sp_fastpow(*neighbor)
            condition_rows.append((b, name, neighbor, count, new_count,
                                   sensitivity(point, neighbor, count, new_count)))
        condition_rows.append((b, "**κ_lab**", "—", "—", "—",
                               condition_number(point, count_sp_fastpow)))

    return [
        "## Разреженная модель",
        "Использовано множество Y(b) из 500 равномерно распределённых по формуле "
        "задания показателей. Целочисленное деление вычисляет пол точно даже при "
        "b = 10¹⁵. Для b < 500 одинаковые показатели учитываются один раз.",
        table(("a", "b", "c", "Наивный", "Быстрый", "Итеративный"), rows),
        "Время при a = 2 и c = 1",
        timings_table(timings, "sp_", SPARSE),
        "Оценки в пропущенных ячейках получены из последнего измерения "
        "для того же алгоритма пропорционально работе. Для наивного метода "
        "это сумма показателей из Y(b), для итеративного — b − 1. "
        "Запуски с расчётным временем свыше 60 секунд пропущены.",
        "Возмущения в точках p = (2, b, 1)",
        table(("b", "Шаг", "p′", "N_sp(p)", "N_sp(p′)", "S или κ_lab"), condition_rows),
        "При b = 10⁶ максимум даёт уменьшение модуля. При b′ = 999999 "
        "получаем 17 решений вместо одного, а относительный шаг равен 10⁻⁶, "
        "поэтому κ_lab = 16 000 000. При b = 10⁹ и 10¹² оба изменения модуля "
        "сохраняют один ответ. Максимум даёт переход a = 2 → 1, при котором "
        "все 500 степеней имеют остаток 1 и κ_lab = 499 / (1/2) = 998.",
        "Утверждение раздела 8.3 о любом a при b = 10¹² и c = 1 имеет "
        "контрпример a = 1, при котором N_sp = 500. Для a = 2 утверждение "
        "верно: y = 0 даёт 1, а при y > 0 степень и её остаток по чётному "
        "модулю чётны. То же рассуждение работает для любого чётного a.",
    ]


def full_sections(timings, full):
    checks = [
        (*point, expected, *matching_counts(point, (count_naive, count_fastpow, count_iter)))
        for point, expected in CHECKS
    ]
    slopes = {}
    for name, points in full.items():
        b_values, times = zip(*points)
        slopes[name] = linear_regression(list(map(log10, b_values)), list(map(log10, times))).slope
    naive_last = full["naive"][-1][1]
    ratio = naive_last / full["iter"][-1][1]
    projected = naive_last * (100_000 * 99_999) / (10_000 * 9_999)
    return [
        "# Лабораторная работа № 1. Число обусловленности и чувствительность",
        "Модель N(a, b, c) считает показатели y от 0 до b − 1, для которых "
        "aʸ mod b = c. Принято 0⁰ = 1. Все вычисления используют стандартную библиотеку Python.",
        "## Проверка на полном диапазоне",
        table(("a", "b", "c", "В методичке", "Наивный", "Быстрый", "Итеративный"), checks),
        "- При a = 2, b = 7 остатки повторяются как 1, 2, 4. "
        "Остаток 4 получается при y = 2 и 5. Остатка 3 в цикле нет.\n"
        "- При a = 3, b = 11 период равен 5. Единица получается при y = 0, 5 и 10, "
        "поэтому правильный ответ 3.\n"
        "- При a = 0, b = 7 нулевой показатель даёт 1, "
        "а шесть положительных дают 0. Поэтому для c = 0 правильный ответ 6, а для c = 1 ответ 1.",
        "## Число модульных умножений",
        table(("Алгоритм", "Полный диапазон", "Разреженное множество Y, |Y| = k"), [
            ("Наивный", "∑y = b(b − 1)/2, O(b²)", "∑(y ∈ Y) y ≤ k(b − 1), O(kb)"),
            ("Быстрая степень", "∑ O(log(y + 1)), O(b log b)", "∑ O(log(y + 1)), O(k log b)"),
            ("Итеративный", "b − 1, O(b)", "b − 1, O(b)"),
        ]),
        "В двоичном алгоритме для y > 0 после старшего бита выполняется "
        "⌊log₂ y⌋ возведений в квадрат и ещё по одному умножению на каждую "
        "оставшуюся единицу в записи y. При y = 0 умножений нет. "
        "На полном диапазоне итеративный проход асимптотически лучше. "
        "На разреженном наборе перебор всех b показателей проигрывает "
        "быстрому возведению в степень при b ≫ k log b. Эти оценки считают "
        "операции. Стоимость каждой операции зависит и от длины целых чисел.",
        "## Замеры на полном диапазоне",
        "Параметры a = 2 и c = 1. Время вызова получено через perf_counter. "
        "Для коротких вызовов взята медиана средних времён семи серий, "
        "для долгих — время одного запуска.",
        timings_table(timings, "", FULL),
        "![Время вычисления на логарифмических осях](plots/time.svg)",
        f"Наклоны линейной регрессии в координатах log₁₀(b), log₁₀(t) равны "
        f"{slopes['naive']:.2f} для наивного, {slopes['fastpow']:.2f} для быстрого и "
        f"{slopes['iter']:.2f} для итеративного метода. По числу операций "
        "ожидаются наклон 2 для наивного и 1 для итеративного. У быстрого метода "
        "множитель log b даёт наклон немного больше 1. Замеры зависят "
        "от нагрузки машины, особенно для коротких вызовов.",
        f"При b = 10⁴ наивный метод медленнее итеративного примерно в {ratio:.0f} раз. "
        f"Для b = 10⁵ оценка по отношению числа умножений составляет "
        f"{projected:.0f} с (около {projected / 60:.1f} мин), поэтому размер пропущен.",
        "В CPython pow(a, y, b) выполняется в C, поэтому быстрый метод выигрывает "
        "у интерпретируемого цикла и за счёт константы. Число операций pow растёт "
        "с длиной показателя, так что его нельзя считать O(1).",
    ]


def main(timing_path):
    timings = json.loads(timing_path.read_text(encoding="utf-8"))
    full = {name: [(b, timings[name][str(b)]["seconds"]) for b in FULL] for name in METHODS}
    sections = full_sections(timings, full)
    sections.extend(sensitivity_sections())
    study, distribution, shares = small_study()
    sections.extend(study)
    sections.extend(sparse_sections(timings))
    for prefix, sizes in (("", FULL), ("sp_", SPARSE)):
        for b in sizes:
            answers = {timings[prefix + name][str(b)]["answer"]
                       for name in METHODS if "answer" in timings[prefix + name][str(b)]}
            if len(answers) != 1:
                raise ValueError(f"Замеры {prefix=} {b=}: {answers}")
    make_charts(Path("plots"), full, distribution, shares)
    Path("REPORT.md").write_text("\n\n".join(sections) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main(Path(sys.argv[1]) if len(sys.argv) > 1 else Path("timings.json"))
