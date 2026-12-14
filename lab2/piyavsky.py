import argparse
import ast
import bisect
import csv
import math
from pathlib import Path
from time import perf_counter


FUNCTION = "x**2 - 10*cos(2*pi*x) + 10"


def parse_function(expression):
    names = {name: getattr(math, name) for name in
             ("sin", "cos", "tan", "exp", "log", "sqrt", "pi", "e")}
    names["abs"] = abs
    tree = ast.parse(expression, mode="eval")
    allowed = (ast.Expression, ast.BinOp, ast.UnaryOp, ast.Constant,
               ast.Name, ast.Load, ast.Call, ast.Add, ast.Sub, ast.Mult,
               ast.Div, ast.Pow, ast.UAdd, ast.USub)
    for node in ast.walk(tree):
        if not isinstance(node, allowed):
            raise ValueError("В формуле разрешены только арифметика и функции math.")
        if isinstance(node, ast.Name) and node.id not in {"x", *names}:
            raise ValueError(f"Неизвестное имя: {node.id}")
        if isinstance(node, ast.Call):
            if not isinstance(node.func, ast.Name) or not callable(names.get(node.func.id)):
                raise ValueError("Неизвестная функция.")
        if isinstance(node, ast.Constant) and type(node.value) not in (int, float):
            raise ValueError("В формуле разрешены только числовые константы.")
    code = compile(tree, "<function>", "eval")

    def function(x):
        value = float(eval(code, {"__builtins__": {}}, dict(names, x=x)))
        if not math.isfinite(value):
            raise ValueError(f"Функция не конечна в x={x}.")
        return value

    return function


def corners(points, lipschitz):
    """По одной нижней вершине между соседними верхними вершинами."""
    result = []
    for (left, fl), (right, fr) in zip(points, points[1:]):
        if abs(fr - fl) > lipschitz * (right - left) + 1e-12:
            raise ValueError("Нарушено условие Липшица: увеличьте L.")
        x = (left + right) / 2 + (fl - fr) / (2 * lipschitz)
        p = (fl + fr - lipschitz * (right - left)) / 2
        result.append((p, x, left, right))
    return result


def solve(function, a, b, eps, lipschitz, max_iterations=100000):
    if not all(math.isfinite(v) for v in (a, b, eps, lipschitz)):
        raise ValueError("Параметры должны быть конечными.")
    if a >= b or eps <= 0 or lipschitz <= 0 or max_iterations < 1:
        raise ValueError("Нужны a < b, eps > 0, L > 0 и положительный лимит итераций.")
    start = perf_counter()
    points = [(a, function(a)), (b, function(b))]
    history = []
    # Снимок первых шагов
    snapshots = [points.copy()]
    for iteration in range(1, max_iterations + 1):
        # min сравнивает сначала p, затем x: при равенстве берем левый угол
        p, x, left, right = min(corners(points, lipschitz))
        if not left < x < right:
            raise RuntimeError("Исчерпана машинная точность: проверьте L и eps.")
        fx = function(x)
        if fx < p - 1e-10:
            raise ValueError("Новая точка ниже миноранты: увеличьте L.")
        bisect.insort(points, (x, fx))
        # Проверяем условие Липшица также после вставки новой точки
        corners(points, lipschitz)
        best_x, best_f = min(points, key=lambda pair: pair[1])
        delta = fx - p
        history.append({"iteration": iteration, "left": left, "right": right,
                        "x": x, "f_x": fx, "lower_bound": p,
                        "delta": delta, "best_x": best_x, "best_f": best_f})
        if iteration <= 5:
            snapshots.append(points.copy())
        # Критерий из лекции: W(u_n) - p_(n-1)(u_n) < eps
        if delta < eps:
            return {"x": best_x, "f": best_f, "points": points,
                    "history": history, "snapshots": snapshots,
                    "lower_bound": p, "gap": best_f - p,
                    "iterations": iteration, "evaluations": len(points),
                    "seconds": perf_counter() - start}
    raise RuntimeError(f"Точность не достигнута за {max_iterations} итераций.")


def broken_line(points, lipschitz):
    xs, ys = [points[0][0]], [points[0][1]]
    for corner, upper in zip(corners(points, lipschitz), points[1:]):
        p, x, _, _ = corner
        xs.extend([x, upper[0]])
        ys.extend([p, upper[1]])
    return xs, ys


def plot_results(function, a, b, lipschitz, result, output):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    # Эта сетка используется только для изображения исходной функции.
    grid = [a + (b - a) * i / 2000 for i in range(2001)]
    values = [function(x) for x in grid]

    def draw(ax, points):
        ax.plot(grid, values, color="#253b67", label="Исходная функция", linewidth=1.6)
        ax.plot(*broken_line(points, lipschitz), color="#d16a21",
                label="Ломаная (миноранта)", linewidth=1)
        ax.scatter(*zip(*points), color="#253b67", s=14, zorder=3,
                   label="Вычисленные точки")
        ax.set(xlabel="x", ylabel="f(x)", xlim=(a, b))
        ax.grid(alpha=0.22)

    fig, ax = plt.subplots(figsize=(11, 6), constrained_layout=True)
    draw(ax, result["points"])
    ax.scatter([result["x"]], [result["f"]], color="#26834b", marker="*",
               s=180, zorder=5, label="Найденный минимум")
    ax.set_title(f"Метод Пиявского: {result['iterations']} итераций, L = {lipschitz:g}")
    ax.legend()
    fig.savefig(output / "result.png", dpi=160)
    plt.close(fig)

    fig, axes = plt.subplots(2, 3, figsize=(14, 8), constrained_layout=True)
    for i, (ax, points) in enumerate(zip(axes.flat, result["snapshots"])):
        draw(ax, points)
        ax.set_title("Начальная ломаная" if i == 0 else f"После шага {i}")
    for ax in list(axes.flat)[len(result["snapshots"]):]:
        ax.set_visible(False)
    handles, labels = axes.flat[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncol=3)
    fig.savefig(output / "first_steps.png", dpi=140)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--function", default=FUNCTION)
    parser.add_argument("--a", type=float, default=-2)
    parser.add_argument("--b", type=float, default=2)
    parser.add_argument("--eps", type=float, default=0.01)
    parser.add_argument("--L", type=float, default=None,
                        help="Обоснованная константа Липшица; для своей функции обязательна")
    parser.add_argument("--output", type=Path, default=Path(__file__).parent / "output")
    args = parser.parse_args()
    lipschitz = args.L
    if lipschitz is None:
        if args.function != FUNCTION or args.a != -2 or args.b != 2:
            parser.error("Для изменённой задачи укажите обоснованное --L.")
        # f'(x) = 2x + 20*pi*sin(2*pi*x)
        # На [-2, 2]: |f'| <= 4 + 20*pi < 67, поэтому берем L=67.
        lipschitz = 67.0
    function = parse_function(args.function)
    result = solve(function, args.a, args.b, args.eps, lipschitz)
    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output / "iterations.csv").open("w", newline="", encoding="utf-8-sig") as file:
        writer = csv.DictWriter(file, fieldnames=list(result["history"][0]))
        writer.writeheader()
        writer.writerows(result["history"])
    summary = (
        f"f(x) = {args.function}\nОтрезок: [{args.a:g}, {args.b:g}]\n"
        f"eps = {args.eps:g}; L = {lipschitz:g}\n"
        f"x ≈ {result['x']:.10f}\nf(x) ≈ {result['f']:.10f}\n"
        f"Нижняя оценка минимума: {result['lower_bound']:.10f}\n"
        f"Гарантированный зазор по значению функции: {result['gap']:.10f}\n"
        f"Итераций после двух начальных проб: {result['iterations']}\n"
        f"Вычислений функции в методе: {result['evaluations']}\n"
        f"Время метода (без графиков и записи файлов): {result['seconds']:.6f} с\n"
    )
    (args.output / "result.txt").write_text(summary, encoding="utf-8")
    print(summary)
    plot_results(function, args.a, args.b, lipschitz, result, args.output)

if __name__ == "__main__":
    main()
