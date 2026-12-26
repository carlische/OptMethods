"""Независимая проверка решения перебором допустимых вложений."""

import itertools
import unittest

from dynamic_programming import BUDGET, RETURNS, solve


class DynamicProgrammingTests(unittest.TestCase):
    def test_against_exhaustive_search(self):
        for budget in range(4, 19):
            with self.subTest(budget=budget):
                feasible = [p for p in itertools.product(*RETURNS) if sum(p) == budget]
                best = max(sum(r[x] for r, x in zip(RETURNS, p)) for p in feasible)
                expected = {p for p in feasible if sum(r[x] for r, x in zip(RETURNS, p)) == best}
                actual, plans, _, _ = solve(RETURNS, budget)
                self.assertEqual(actual, best)
                self.assertEqual(set(plans), expected)
                self.assertEqual(len(plans), len(expected))

    def test_variant_10(self):
        best, plans, _, _ = solve(RETURNS, BUDGET)
        self.assertEqual(best, 47)
        self.assertEqual(set(plans), {(2, 3, 3), (3, 2, 3), (3, 3, 2)})

    def test_forbidden_payment_changes_answer(self):
        relaxed = (*RETURNS[:2], {1: 18, **RETURNS[2]})
        best, plans, _, _ = solve(relaxed, BUDGET)
        self.assertEqual(best, 62)
        self.assertTrue(all(p[2] == 1 for p in plans))

    def test_infeasible_budget(self):
        with self.assertRaises(ValueError):
            solve(RETURNS, 3)

    def test_intermediate_tables(self):
        _, _, values, choices = solve(RETURNS, BUDGET)
        self.assertEqual([values[2][s] for s in range(2, 7)], [6, 11, 15, 18, 20])
        self.assertEqual([values[1][s] for s in range(3, 8)], [15, 21, 26, 31, 35])
        self.assertEqual(choices[1][5], [2, 3])

    def test_control_examples(self):
        cases = [
            (({0: 0}, {0: 0}), 0, 0, {(0, 0)}),
            (({0: 0, 1: 4, 2: 7},), 2, 7, {(2,)}),
            (({0: 0, 1: 0}, {0: 0, 1: 0}), 1, 0, {(0, 1), (1, 0)}),
            (({0: 0, 1: 1, 2: 10}, {0: 0, 1: 1, 2: 2}), 2, 10, {(2, 0)}),
        ]
        for data, budget, expected, allocations in cases:
            with self.subTest(data=data, budget=budget):
                best, plans, _, _ = solve(data, budget)
                self.assertEqual(best, expected)
                self.assertEqual(set(plans), allocations)

    def test_invalid_input(self):
        for data, budget in [(RETURNS, -1), (RETURNS, 1.5), ((), 0), (({},), 2)]:
            with self.subTest(data=data, budget=budget):
                with self.assertRaises(ValueError):
                    solve(data, budget)


if __name__ == "__main__":
    unittest.main()
