"""合成二分类实验的边界条件与结果核对。"""

import unittest
from fractions import Fraction

import demo


class ScreeningTests(unittest.TestCase):
    # 用逐阈值直接计数核对增量扫描，包含验证集和有同分的留出集。
    def test_scan_matches_direct_counts(self):
        for rows in (demo.VALIDATION, demo.HOLDOUT):
            for model, col in demo.SCORE_COLUMNS.items():
                thresholds = sorted({row[col] for row in rows}, reverse=True)
                expected = [demo.evaluate(rows, model, t) for t in thresholds]
                self.assertEqual(list(demo.candidates(rows, model)), expected)

    # 同分样本必须一起通过，禁止按记录顺序拆分同分组。
    def test_equal_scores(self):
        rows = ((1, 5, 2), (0, 5, 3), (1, 1, 4))
        scored = list(demo.candidates(rows, "A"))
        self.assertEqual(scored[0], demo.Result("A", 5, 1, 1, 1))
        self.assertEqual(scored, list(demo.candidates(rows[::-1], "A")))

    # 召回率恰好等于下限时也应接受该候选。
    def test_inclusive_constraint(self):
        rows = ((1, 3, 3), (0, 2, 2), (0, 2, 2), (0, 2, 2), (1, 1, 1))
        self.assertEqual(demo.select(rows, Fraction(1, 2)).threshold, 3)
        self.assertEqual(demo.select(rows, Fraction(3, 4)).threshold, 1)

    # 收紧召回约束后，最佳评分器或阈值可能随之变化。
    def test_sensitivity(self):
        for floor, model, threshold in ((50, "A", 16), (75, "B", 12), (90, "B", 8)):
            result = demo.select(demo.VALIDATION, Fraction(floor, 100))
            self.assertEqual((result.model, result.threshold), (model, threshold))

    # 固定验证集选出的阈值，检查留出集上的实际计数和指标。
    def test_fixed_holdout(self):
        chosen = demo.select(demo.VALIDATION)
        held = demo.evaluate(demo.HOLDOUT, chosen.model, chosen.threshold)
        self.assertEqual(held, demo.Result("B", 12, 3, 5, 3))
        self.assertEqual(held.recall, Fraction(1, 2))
        self.assertEqual(held.f1, Fraction(3, 7))
        self.assertLess(held.recall, demo.DEFAULT_FLOOR)

    # 缺少正类、标签无效或下限越界时明确报错。
    def test_bad_inputs(self):
        for rows in ((), ((0, 1, 1),), ((2, 2, 2),)):
            with self.assertRaises(ValueError):
                demo.select(rows)
        for floor in (0, -1, 2):
            with self.assertRaises(ValueError):
                demo.select(demo.VALIDATION, floor)

    # 留出集上无预测正类时，召回率和 F1 都应为零。
    def test_no_predictions(self):
        result = demo.evaluate(demo.HOLDOUT, "B", 99)
        self.assertEqual((result.recall, result.f1), (0, 0))


if __name__ == "__main__":
    unittest.main()
