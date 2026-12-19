"""数值算子、固定预算约束和汇总指标核算测试。"""

import unittest
from itertools import combinations

import demo


class DarcyTests(unittest.TestCase):
    # 边界外取零，同时排除行尾与下一行行首错误相连。
    def test_boundary(self):
        result = demo.apply([1.0] * demo.SIDE**2)
        self.assertEqual(result[0], 2.0)
        self.assertEqual(result[demo.SIDE - 1], 2.0)
        self.assertEqual(result[1], 1.0)
        self.assertEqual(result[demo.SIDE + 1], 0.0)

    # 单步更新只应影响非零残差所在的节点。
    def test_synchronous_jacobi(self):
        r = [0.0] * demo.SIDE**2
        r[0] = 1.0
        z = demo.local_action(r, demo.blocks()[0], steps=1)
        self.assertAlmostEqual(z[0], 0.2)
        self.assertEqual(demo.squared(z[1:]), 0.0)

    # 预算为零时保留整个初始场，预算越界时拒绝执行。
    def test_budget(self):
        initial, rhs, _ = demo.synthetic_case()
        self.assertEqual(demo.correct(initial, rhs, 0), (initial, ()))
        for invalid in (-1, len(demo.blocks()) + 1):
            with self.assertRaises(ValueError):
                demo.correct(initial, rhs, invalid)

    # 用直接重算的全域残差核对每个可行方案及选块结果。
    def test_exact_choice(self):
        initial, rhs, _ = demo.synthetic_case()
        updated, selected = demo.correct(initial, rhs, 2)
        self.assertEqual(len(set(selected)), 2)
        r = demo.subtract(rhs, demo.apply(initial))
        actions = [demo.local_action(r, block) for block in demo.blocks()]
        obtained = demo.squared(demo.subtract(rhs, demo.apply(updated)))
        for a, b in combinations(actions, 2):
            trial = [x + y + z for x, y, z in zip(initial, a, b, strict=True)]
            cost = demo.squared(demo.subtract(rhs, demo.apply(trial)))
            self.assertLessEqual(obtained, cost + 1e-12)

    # 本例中两项指标同时改善，未选区域保持原值。
    def test_locality_and_metrics(self):
        initial, rhs, reference = demo.synthetic_case()
        updated, selected = demo.correct(initial, rhs, 2)
        for j, block in enumerate(demo.blocks()):
            if j not in selected:
                for i in block:
                    self.assertEqual(initial[i], updated[i])
        before = demo.metrics(initial, rhs, reference)
        after = demo.metrics(updated, rhs, reference)
        self.assertLess(after[0], before[0])
        self.assertLess(after[1], before[1])

    # 独立检查报告的 L 形域均值及降幅口径。
    def test_report_reduction(self):
        self.assertEqual(demo.REPORTED[-1], ("L 形", 0.0735, 0.0500))
        self.assertAlmostEqual(demo.reduction(*demo.REPORTED[-1][1:]), 31.97, places=2)
        with self.assertRaises(ValueError):
            demo.reduction(0.0, 0.0)


if __name__ == "__main__":
    unittest.main()
