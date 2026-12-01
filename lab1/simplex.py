from fractions import Fraction
from typing import Callable


class InfeasibleError(ValueError):
    """Ограничения несовместны"""


class UnboundedError(ValueError):
    """Целевая функция не ограничена в направлении оптимизации"""


def number(value):
    """Десятичные значения преобразуются через строку, без ошибок float"""
    return Fraction(str(value))


def print_table(table, basis, names, nonbasic, title, emit=print):
    """Выводим только небазисные столбцы, как в ручном решении"""
    rows = [["Базис"] + [names[j] for j in nonbasic] + ["b"]]
    for i, basic in enumerate(basis):
        rows.append([names[basic]] + [str(table[i][j]) for j in nonbasic]
                    + [str(table[i][-1])])
    rows.append(["p"] + [str(table[-1][j]) for j in nonbasic]
                + [str(table[-1][-1])])
    widths = [max(len(row[j]) for row in rows) for j in range(len(rows[0]))]
    emit("\n" + title)
    for i, row in enumerate(rows):
        emit(" | ".join(cell.rjust(w) for cell, w in zip(row, widths)))
        if i == 0:
            emit("-+-".join("-" * w for w in widths))


def pivot(table, row, col):
    """Нормируем строку и обнуляем столбец"""
    element = table[row][col]
    table[row] = [value / element for value in table[row]]
    for i in range(len(table)):
        if i != row:
            factor = table[i][col]
            table[i] = [a - factor * b for a, b in zip(table[i], table[row])]


def objective_row(table, basis, costs):
    """Исключаем базисные переменные из целевой функции"""
    row = list(costs) + [Fraction(0)]
    for i, basic in enumerate(basis):
        coefficient = costs[basic]
        row = [a - coefficient * b for a, b in zip(row, table[i])]
    return row


def solve(c, A, b, signs, optimization="min", emit: Callable[[str], None] = print):
    """Решаем min/max c*x при ограничениях A*x (<=, =, >=) b, x>=0"""
    n, m = len(c), len(A)
    if not n or len(b) != m or len(signs) != m:
        raise ValueError("Неверные размеры входных данных")
    if any(len(row) != n for row in A):
        raise ValueError("Число коэффициентов ограничения не совпадает с числом переменных")
    if optimization not in ("min", "max") or any(s not in ("<=", ">=", "=") for s in signs):
        raise ValueError("Допустимы min/max и знаки <=, >=, =.")
    c = list(map(number, c))
    A = [list(map(number, row)) for row in A]
    b = list(map(number, b))
    signs = list(signs)
    for i in range(m):
        if b[i] < 0:
            A[i] = [-v for v in A[i]]
            b[i] = -b[i]
            signs[i] = {"<=": ">=", ">=": "<=", "=": "="}[signs[i]]

    names = [f"x{j + 1}" for j in range(n)]
    basis = [-1] * m
    artificial = set()

    def add_column(name, row, coefficient):
        j = len(names)
        names.append(name)
        for i in range(m):
            A[i].append(Fraction(coefficient if i == row else 0))
        return j

    # Сначала дополнительные переменные x_(n+1), ...; затем искусственные y1, ... .
    extra = n
    for i, sign in enumerate(signs):
        if sign != "=":
            extra += 1
            j = add_column(f"x{extra}", i, 1 if sign == "<=" else -1)
            if sign == "<=":
                basis[i] = j
    y = 0
    for i in range(m):
        if basis[i] == -1:
            y += 1
            j = add_column(f"y{y}", i, 1)
            artificial.add(j)
            basis[i] = j

    total = len(names)
    table = [row + [rhs] for row, rhs in zip(A, b)]
    nonbasic = [j for j in range(total) if j not in basis]
    emit("Каноническая система с искусственными переменными:")
    for row in table:
        terms = [f"({v})*{names[j]}" for j, v in enumerate(row[:-1]) if v]
        emit(" + ".join(terms) + f" = {row[-1]}")
    emit("Все переменные неотрицательны")
    emit("Начальный базис: " + ", ".join(names[j] for j in basis))
    counter = 0

    def show(title):
        nonlocal counter
        counter += 1
        print_table(table, basis, names, nonbasic, f"Таблица {counter}. {title}", emit)
        emit(f"Текущее значение функции: {-table[-1][-1]}")

    def exchange(row, col):
        leaving = basis[row]
        slot = nonbasic.index(col)
        pivot(table, row, col)
        basis[row] = col
        # Искусственную переменную после выхода фиксируем в нуле, то есть назад не вводим.
        if leaving in artificial:
            nonbasic.pop(slot)
        else:
            nonbasic[slot] = leaving

    def simplex(phase):
        seen = set()
        bland = False
        while True:
            state = tuple(basis)
            if state in seen:
                bland = True  # Защита от зацикливания при вырожденных планах
            seen.add(state)
            candidates = [j for j in nonbasic if table[-1][j] < 0]
            if not candidates:
                return
            col = min(candidates) if bland else min(candidates, key=lambda j: (table[-1][j], j))
            emit(f"\nВводим {names[col]}: оценка {table[-1][col]}.")
            ratios = []
            for i, basic in enumerate(basis):
                a = table[i][col]
                if a > 0:
                    ratio = table[i][-1] / a
                    ratios.append((ratio, basic, i))
                    emit(f"Строка {names[basic]}: {table[i][-1]} / ({a}) = {ratio}")
                else:
                    emit(f"Строка {names[basic]}: коэффициент {a} <= 0, пропускаем.")
            if not ratios:
                raise UnboundedError("Нет положительных элементов разрешающего столбца: функция неограничена")
            _, _, row = min(ratios)
            emit(f"Выводим {names[basis[row]]}; разрешающий элемент {table[row][col]}.")
            exchange(row, col)
            emit("Новый базис: " + ", ".join(names[j] for j in basis))
            show(phase + ": после замены базиса")

    costs = [Fraction(int(j in artificial)) for j in range(total)]
    table.append(objective_row(table, basis, costs))
    emit("\nI. Минимизируем сумму искусственных переменных F")
    show("начальная таблица вспомогательной задачи")
    simplex("Вспомогательная задача")
    if -table[-1][-1] != 0:
        raise InfeasibleError("F_min > 0: исходные ограничения несовместны")
    emit("\nF_min = 0: допустимый план исходной задачи существует")

    # Искусственная базисная переменная может остаться нулевой при вырождении.
    i = 0
    while i < len(basis):
        if basis[i] in artificial:
            candidates = [j for j in nonbasic if j not in artificial and table[i][j] != 0]
            if candidates:
                col = min(candidates)
                emit(f"Выводим нулевую искусственную {names[basis[i]]}, вводим {names[col]}")
                exchange(i, col)
                show("очистка искусственного базиса")
            else:
                emit("Удаляем зависимое уравнение 0 = 0")
                del table[i]
                del basis[i]
                continue
        i += 1
    nonbasic[:] = [j for j in nonbasic if j not in artificial]

    emit("\nII. Возвращаем исходную целевую функцию Z")
    # Для максимизации минимизируем -Z. Исходный знак восстанавливаем в ответе.
    direction = 1 if optimization == "min" else -1
    costs = [direction * v for v in c] + [Fraction(0)] * (total - n)
    table[-1] = objective_row(table, basis, costs)
    show("начальная таблица основной задачи" + (" (-Z)" if direction == -1 else ""))
    simplex("Основная задача")
    expanded = [Fraction(0)] * total
    for i, j in enumerate(basis):
        expanded[j] = table[i][-1]
    solution = expanded[:n]
    value = sum(a * x for a, x in zip(c, solution))
    emit("\nОТВЕТ")
    emit("x* = (" + ", ".join(map(str, solution)) + ")")
    emit(f"Z_{optimization} = {value}")
    emit("Дополнительные переменные: " + ", ".join(
        f"{names[j]} = {expanded[j]}" for j in range(n, total) if j not in artificial))
    return solution, value


def main():
    c = [4, 1, 1, 2]
    A = [[2, 1, 0, 1], [1, 1, 1, 0], [0, 0, 1, 1]]
    b = [9, 7, 5]
    signs = ["<=", "=", ">="]
    print("Вариант 10. Z = 4*x1 + x2 + x3 + 2*x4 -> min.")
    print("Считаем что x1, x2, x3, x4 >= 0\n")
    solution, value = solve(c, A, b, signs)
    print("\nПРОВЕРКА ИСХОДНЫХ ОГРАНИЧЕНИЙ")
    for row, sign, rhs in zip(A, signs, b):
        lhs = sum(a * x for a, x in zip(row, solution))
        ok = {"<=": lhs <= rhs, "=": lhs == rhs, ">=": lhs >= rhs}[sign]
        print(f"{lhs} {sign} {rhs}: {'выполнено' if ok else 'НЕ выполнено'}")
    print("Неотрицательность:", all(x >= 0 for x in solution))
    print("Проверка Z:", sum(a * x for a, x in zip(c, solution)), "=", value)


if __name__ == "__main__":
    main()
