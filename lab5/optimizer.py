"""Вариант 10: ACO на сетке + последовательное сгущение.
Иванова Аайа Гаврильевна, К3341. Только NumPy, без готового оптимизатора.
"""
from __future__ import annotations
import numpy as np

DEFAULTS = dict(mode="hybrid", grid_size=41, local_grid_size=21,
                ants=40, evaporation=0.2, exploration=0.25,
                elite=8, global_share=0.4, levels=4, radius_steps=2.0)

class Budget:
    """Учёт вычислений, лучшей точки и истории. Используйте self.eval вместо f."""

    def __init__(self, f, bounds, max_nfe, constraints=None, penalty=1e6):
        self.f, self.max_nfe = f, max_nfe
        self.lo = np.array([b[0] for b in bounds], dtype=float)
        self.hi = np.array([b[1] for b in bounds], dtype=float)
        self.constraints = list(constraints or [])
        self.penalty = penalty
        self.nfe = 0
        self.best_x, self.best_f = None, np.inf
        self.history, self.switches, self.snapshots = [], [], []
        self.trajectory = []

    @property
    def left(self) -> int:
        return self.max_nfe - self.nfe

    def clip(self, x):
        return np.clip(x, self.lo, self.hi)

    def violation(self, x):
        return sum(max(0.0, g(x)) for g in self.constraints)

    def eval(self, x) -> float:
        """Значение со штрафом за нарушение ограничений; inf, если бюджет исчерпан."""
        if self.nfe >= self.max_nfe:
            return np.inf
        x = self.clip(np.asarray(x, dtype=float))
        self.nfe += 1
        fx = float(self.f(x))
        v = self.violation(x)
        val = fx + self.penalty * v
        if v == 0 and fx < self.best_f:
            self.best_f, self.best_x = fx, x.copy()
            self.trajectory.append((self.nfe, x.copy()))
        self.history.append(self.best_f)
        return val

    def stage(self, name):
        self.switches.append((self.nfe, name))

    def snap(self, name, points):
        self.snapshots.append((self.nfe, name, np.array(points, dtype=float).copy()))

    def result(self):
        x = self.best_x if self.best_x is not None else (self.lo + self.hi) / 2
        return {"x": x, "f": self.best_f, "nfe": self.nfe, "history": self.history,
                "switches": self.switches, "snapshots": self.snapshots,
                "trajectory": self.trajectory}



def _aco(B, rng, lo, hi, size, allowance, p):
    """Граф: старт -> i (x1) -> j (x2). Феромоны на обоих рёбрах."""
    axes = [np.linspace(lo[d], hi[d], size) for d in range(2)]
    tau1 = np.ones(size)
    tau2 = np.ones((size, size))
    stop = min(B.max_nfe, B.nfe + allowance)
    first = True
    while B.nfe < stop:
        count = min(p["ants"], stop - B.nfe)
        q1 = (1-p["exploration"]) * tau1/tau1.sum() + p["exploration"]/size
        ii = rng.choice(size, size=count, p=q1)
        jj = np.empty(count, dtype=int)
        values = np.empty(count)
        points = np.empty((count, 2))
        for k, i in enumerate(ii):
            q2 = (1-p["exploration"]) * tau2[i]/tau2[i].sum() + p["exploration"]/size
            jj[k] = rng.choice(size, p=q2)
            points[k] = (axes[0][i], axes[1][jj[k]])
            values[k] = B.eval(points[k])
        if first:
            if not B.snapshots:
                B.snap("начальная колония", points)
            first = False
        tau1 *= 1-p["evaporation"]
        tau2 *= 1-p["evaporation"]
        # Ранговые отложения не зависят от знака и масштаба функции.
        order = np.argsort(values, kind="stable")[:p["elite"]]
        for rank, k in enumerate(order):
            weight = (len(order)-rank)/len(order)
            tau1[ii[k]] += weight
            tau2[ii[k], jj[k]] += weight
        np.maximum(tau1, 1e-12, out=tau1)
        np.maximum(tau2, 1e-12, out=tau2)
    return points


def _region(B, step, radius):
    center = B.best_x if B.best_x is not None else (B.lo+B.hi)/2
    return np.maximum(B.lo, center-radius*step), np.minimum(B.hi, center+radius*step)


def optimize(f, bounds, max_nfe=10_000, seed=None, constraints=None, **params):
    """Возвращает x, f, nfe, history, switches, snapshots и trajectory.

    mode: hybrid, aco (фиксированная сетка), refinement (перебор сеток).
    Все обращения к f, включая повторные узлы, учитываются Budget.eval.
    """
    p = {**DEFAULTS, **params}
    bounds = np.asarray(bounds, dtype=float)
    if bounds.shape != (2, 2) or not np.isfinite(bounds).all() or np.any(bounds[:,0] >= bounds[:,1]):
        raise ValueError("bounds: два конечных интервала a < b")
    if not isinstance(max_nfe, (int, np.integer)) or max_nfe < 1:
        raise ValueError("max_nfe должен быть положительным целым")
    if p["mode"] not in ("hybrid", "aco", "refinement"):
        raise ValueError("Неизвестный mode")
    for key in ("grid_size", "local_grid_size", "ants", "elite", "levels"):
        if not isinstance(p[key], int) or p[key] < (3 if 'grid_size' in key else 1):
            raise ValueError(key)
    if not 0 < p["evaporation"] < 1 or not 0 < p["exploration"] <= 1:
        raise ValueError("Вероятности должны принадлежать (0, 1), exploration <= 1")
    if not 0 < p["global_share"] < 1 or p["radius_steps"] <= 0:
        raise ValueError("Некорректное распределение бюджета или радиус")
    B = Budget(f, bounds, max_nfe, constraints)
    rng = np.random.default_rng(seed)
    lo, hi = B.lo.copy(), B.hi.copy()
    size = p["grid_size"]
    if p["mode"] == "refinement":
        level = 0
        while B.left:
            B.stage(f"перебор сетки {level}")
            axes = [np.linspace(lo[d], hi[d], size) for d in range(2)]
            points = np.array(np.meshgrid(*axes)).reshape(2, -1).T
            # Случайный порядок делает частичный последний уровень независимым от направления обхода.
            rng.shuffle(points)
            for x in points[:B.left]:
                B.eval(x)
            if level == 0:
                B.snap("начальная сетка", points)
            step = (hi-lo)/(size-1)
            lo, hi = _region(B, step, p["radius_steps"])
            size = p["local_grid_size"]
            level += 1
            if np.max(hi-lo) < 1e-14:
                break
        B.snap("финальная сетка", points)
    else:
        B.stage("ACO: исходная сетка")
        allowance = max_nfe if p["mode"] == "aco" else max(1, int(max_nfe*p["global_share"]))
        points = _aco(B, rng, lo, hi, size, allowance, p)
        B.snap("перед сгущением" if p["mode"] == "hybrid" else "финальная колония", points)
        for level in range(p["levels"] if p["mode"] == "hybrid" else 0):
            if not B.left:
                break
            step = (hi-lo)/(size-1)
            lo, hi = _region(B, step, p["radius_steps"])
            size = p["local_grid_size"]
            B.stage(f"сгущение {level+1}")
            allowance = max(1, B.left//(p["levels"]-level))
            points = _aco(B, rng, lo, hi, size, allowance, p)
            if level == 1:
                B.snap("после второго сгущения", points)
        if p["mode"] == "hybrid":
            B.snap("финальная колония", points)
    return B.result()
