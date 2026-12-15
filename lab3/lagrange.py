from pathlib import Path
import sympy as sp


def solve_problem(f, constraints, variables):
    multipliers = sp.symbols(f"lam0:{len(constraints)}", real=True)
    lagrangian = f + sum(lam * h for lam, h in zip(multipliers, constraints))
    unknowns = (*variables, *multipliers)
    equations = [sp.diff(lagrangian, v) for v in unknowns]
    roots = sp.nonlinsolve(equations, unknowns)
    if not isinstance(roots, sp.FiniteSet):
        raise ValueError(f"Множество решений требует исследования: {roots}")
    candidates = []
    for root in sorted(roots, key=sp.default_sort_key):
        if any(value.is_real is not True for value in root):
            raise ValueError(f"Нужна отдельная проверка корня: {root}")
        substitution = dict(zip(unknowns, root))
        residuals = [sp.simplify(eq.subs(substitution)) for eq in equations]
        if any(r != 0 for r in residuals):
            raise ValueError(f"Ненулевая невязка системы: {residuals}")
        candidates.append((root, residuals, sp.simplify(f.subs(substitution))))
    return lagrangian, unknowns, equations, candidates


def main():
    x, y = sp.symbols("x y", real=True)
    f = x**2 + y**2
    constraints = [2*x - y - 5]
    L, unknowns, equations, candidates = solve_problem(f, constraints, (x, y))
    lines = ["Вариант 10", f"f = {f}", f"h = {constraints[0]}", f"L = {L}"]
    for variable, equation in zip(unknowns, equations):
        lines.append(f"dL/d{variable} = {equation} = 0")
    lines.append(f"Число действительных решений: {len(candidates)}")
    for index, (root, residuals, value) in enumerate(candidates, 1):
        lines += [f"Решение {index}: {dict(zip(unknowns, root))}",
                  f"Невязки стационарности: {residuals[:2]}",
                  f"Невязка ограничения: {residuals[2:]}", f"f = {value}"]
    y_on_line = sp.solve(constraints[0], y)[0]
    phi = sp.expand(f.subs(y, y_on_line))
    lines += [f"На прямой y = {y_on_line}: phi(x) = {phi}",
              f"phi'(x) = {sp.diff(phi, x)}",
              f"phi''(x) = {sp.diff(phi, x, 2)}",
              f"Предел при x -> +oo: {sp.limit(phi, x, sp.oo)}",
              f"Предел при x -> -oo: {sp.limit(phi, x, -sp.oo)}"]
    result = "\n".join(lines) + "\n"
    print(result, end="")
    destination = Path(__file__).parent / "output"
    destination.mkdir(exist_ok=True)
    (destination / "result.txt").write_text(result, encoding="utf-8")


if __name__ == "__main__":
    main()
