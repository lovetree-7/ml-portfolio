"""Checks for the synthetic classification evaluation."""

import unittest
from demo import Case, aggregate, auc, evaluate, example, metrics


class TestEvaluation(unittest.TestCase):
    def test_group_unit(self):
        # 同一对象有两张视图，合并后不会重复计数。
        cases = aggregate(example()[1])
        self.assertEqual(len(cases), 8)
        self.assertAlmostEqual(cases[0].score, .20)

    def test_group_leakage(self):
        # 即使两条记录分数不同，也不可重复使用一个对象。
        val, test = example()
        with self.assertRaisesRegex(ValueError, "leakage"):
            evaluate(val, test + [Case("v1", 0, .95)])

    def test_conflicting_labels(self):
        # 相同对象不同标签必须先查明原因。
        with self.assertRaisesRegex(ValueError, "conflicting"):
            aggregate([Case("a", 0, .3), Case("a", 1, .1)])

    def test_invalid_values(self):
        # 非有限值与不合法的分数不能静默进入指标。
        for bad in [float("nan"), float("inf"), -.5, 1.1]:
            with self.assertRaises(ValueError):
                aggregate([Case("a", 1, bad)])

    def test_auc_ties(self):
        # 所有正负样本分数相同的排序分为 0.5。
        self.assertEqual(auc([Case("a", 0, .4), Case("b", 1, .4)]), .5)

    def test_one_class(self):
        # 样本只有一类时显式报错。
        with self.assertRaises(ValueError):
            auc([Case("a", 1, .5)])

    def test_holdout_does_not_tune(self):
        # 替换全部留出集分数仍应选出同样的阈值。
        val, test = example()
        flipped = [Case(c.group, c.label, 1 - c.score) for c in test]
        self.assertEqual(evaluate(val, flipped)["threshold"], .4)
        self.assertEqual(evaluate(val, test)["threshold"], .4)

    def test_counts(self):
        # 对照手工核算的八个对象及阈值等号约定。
        stats = evaluate(*example())
        self.assertEqual([stats[k] for k in ("tp", "fn", "tn", "fp")], [2, 1, 4, 1])
        self.assertAlmostEqual(stats["auc"], 12 / 15)
        self.assertEqual(metrics([Case("a", 0, .2), Case("b", 1, .4)], .4)["tp"], 1)


if __name__ == "__main__":
    unittest.main()
