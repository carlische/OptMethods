"""Проверки внешнего бюджета, воспроизводимости и произвольных границ."""
import unittest
import numpy as np
from optimizer import optimize


class OptimizerContract(unittest.TestCase):
    def test_external_budget_and_history(self):
        for mode in ('hybrid', 'aco', 'refinement'):
            for budget in (1, 17, 81):
                calls = []
                def f(x):
                    self.assertTrue(np.all(x >= [-3, 5]) and np.all(x <= [-1, 9]))
                    calls.append(x.copy())
                    self.assertLessEqual(len(calls), budget)
                    return float((x[0]+1.2)**2 + (x[1]-8.7)**2)
                r = optimize(f, [(-3,-1),(5,9)], budget, seed=10, mode=mode)
                self.assertEqual(len(calls), r['nfe'])
                self.assertEqual(len(r['history']), r['nfe'])
                self.assertEqual(r['f'], min((x[0]+1.2)**2+(x[1]-8.7)**2 for x in calls))
                self.assertTrue(np.all(np.diff(r['history']) <= 0))
                self.assertTrue(any(np.array_equal(r['x'], x) for x in calls))

    def test_reproducibility(self):
        f = lambda x: float(np.sum((x-[0.3,-0.7])**2))
        a = optimize(f, [(-2,1),(-1,4)], 401, seed=77)
        b = optimize(f, [(-2,1),(-1,4)], 401, seed=77)
        np.testing.assert_array_equal(a['x'], b['x'])
        np.testing.assert_array_equal(a['history'], b['history'])
        self.assertEqual(a['switches'], b['switches'])

    def test_boundary_and_shifted_minimum(self):
        r = optimize(lambda x: float((x[0]-7)**2+(x[1]+4)**2),
                     [(3,7),(-4,-2)], 2000, seed=3)
        self.assertLess(r['f'], 1e-4)

    def test_invalid_inputs(self):
        for budget in (0,-1,1.2):
            with self.assertRaises(ValueError):
                optimize(lambda x: 0, [(0,1),(0,1)], budget)
        with self.assertRaises(ValueError):
            optimize(lambda x: 0, [(1,0),(0,1)])


if __name__ == '__main__':
    unittest.main()
