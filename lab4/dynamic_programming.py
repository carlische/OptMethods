BUDGET = 8
RETURNS = (
    {1: 10, 2: 16, 3: 21, 4: 24, 5: 26, 6: 27},
    {1: 9, 2: 15, 3: 20, 4: 23, 5: 25, 6: 26},
    {2: 6, 3: 11, 4: 15, 5: 18, 6: 20},
)


def solve(returns, budget):
    if type(budget) is not int or budget < 0:
        raise ValueError("Бюджет должен быть неотрицательным целым числом")
    if not returns or any(not row for row in returns):
        raise ValueError("Нужна непустая таблица допустимых вложений каждого проекта")
    if any(type(x) is not int or x < 0 for row in returns for x in row):
        raise ValueError("Вложения должны быть неотрицательными целыми числами")
    n = len(returns)
    values = [{} for _ in range(n + 1)]
    choices = [{} for _ in range(n)]
    values[n][0] = 0
    for i in range(n - 1, -1, -1):
        for s in range(budget + 1):
            candidates = [
                (gain + values[i + 1][s - x], x)
                for x, gain in sorted(returns[i].items())
                if 0 <= x <= s and s - x in values[i + 1]
            ]
            if candidates:
                best = max(gain for gain, _ in candidates)
                values[i][s] = best
                choices[i][s] = [x for gain, x in candidates if gain == best]
    if budget not in values[0]:
        raise ValueError("Допустимых распределений нет")

    def restore(i, s):
        if i == n:
            return [()]
        return [
            (x,) + tail
            for x in choices[i][s]
            for tail in restore(i + 1, s - x)
        ]

    plans = restore(0, budget)
    for plan in plans:
        if (len(plan) != n or sum(plan) != budget
                or any(x not in row for row, x in zip(returns, plan))
                or sum(row[x] for row, x in zip(returns, plan)) != values[0][budget]):
            raise RuntimeError("Восстановленный план не прошёл проверку")
    return values[0][budget], plans, values, choices


if __name__ == "__main__":
    best, plans, values, choices = solve(RETURNS, BUDGET)

    for i in range(len(RETURNS) - 1, -1, -1):
        print(f"F{i + 1}:")
        print("S | Доход | Оптимальные вложения")
        for s, value in sorted(values[i].items()):
            print(f"{s} | {value} | {choices[i][s]}")
        print()

    print("Максимальный доход:", best)
    print("Оптимальные планы:")
    for plan in plans:
        print(plan)
