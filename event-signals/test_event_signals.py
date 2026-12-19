"""事件传播与标签计算的离线回归测试。"""

import unittest

from demo import abnormal_return, build_graph, features, propagate, synthetic_panel


class EventStudyTests(unittest.TestCase):
    # 负相关、自环和常量列都不应产生有效传播边。
    def test_positive_edges_only(self):
        panel = {"A": [1, 2, 3], "B": [2, 4, 6], "C": [3, 2, 1], "D": [0, 0, 0]}
        graph = build_graph(panel)
        self.assertEqual(graph, {"A": {"B": 1.0}, "B": {"A": 1.0}, "C": {}, "D": {}})

    # 对 A→B、B 无出边的图，稳态有 p(B) = 0.85 p(A)。
    def test_mass_conserved_with_dangling_node(self):
        scores = propagate({"A": {"B": 1.0}, "B": {}}, {"A"})
        self.assertAlmostEqual(scores["A"], 1 / 1.85, places=10)
        self.assertAlmostEqual(sum(scores.values()), 1.0)

    # 重启时对同一事件直接涉及的主体等权分配。
    def test_multiple_seeds(self):
        scores = propagate({"A": {}, "B": {}, "C": {}}, {"A", "B"})
        self.assertEqual(scores, {"A": 0.5, "B": 0.5, "C": 0.0})

    # 无法在图中匹配主体时不应生成看似有效的分数。
    def test_missing_seed(self):
        with self.assertRaises(ValueError):
            propagate({"A": {}}, {"X"})

    # D 不在 A 的直接邻接表中，仍能接收经 C 传播的分数。
    def test_multihop(self):
        graph = build_graph({k: v[:120] for k, v in synthetic_panel().items()})
        self.assertNotIn("D", graph["A"])
        self.assertGreater(propagate(graph, {"A"})["D"], 0)
        for row in graph.values():
            self.assertLessEqual(len(row), 2)
            self.assertAlmostEqual(sum(row.values()), 1.0)

    # 直接移除事件日及以后的所有观测，三个特征必须保持一致。
    def test_no_future_returns_in_features(self):
        panel = synthetic_panel()
        cutoff = {name: row[:120] for name, row in panel.items()}
        self.assertEqual(features(panel, 120, {"A"}), features(cutoff, 120, {"A"}))

    # 可解析样本检验估计期、间隔期与 6 个事件日的窗口边界。
    def test_market_model_and_gap(self):
        market = [0.01, -0.01] * 63
        stock = [0.001 + 1.5 * daily for daily in market]
        stock[100:120] = [0.8] * 20
        stock[120] += 0.01
        stock[125] -= 0.004
        self.assertAlmostEqual(abnormal_return(stock, market, 120), 0.006)

    # 市场基准无波动时采用历史均值模型，避免除以零。
    def test_flat_market(self):
        self.assertAlmostEqual(abnormal_return([0.02] * 126, [0.0] * 126, 120), 0.0)

    # 事件窗口未结束时拒绝计算不完整的标签。
    def test_truncated_window(self):
        with self.assertRaises(ValueError):
            abnormal_return([0.0] * 125, [0.0] * 126, 120)


if __name__ == "__main__":
    unittest.main()
