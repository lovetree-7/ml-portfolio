"""泰迪杯方法节选。离线演示事件传播特征和事后标签如何分开计算。"""

from math import fsum, sqrt
from random import Random
from statistics import correlation, fmean, pstdev

Panel = dict[str, list[float]]
Graph = dict[str, dict[str, float]]


# 创建六条虚构序列，邻近节点共享部分因子，事件日后单独加入扰动。
def synthetic_panel(seed: int = 42) -> Panel:
    rng = Random(seed)
    panel = {code: [] for code in "ABCDEF"}
    for day in range(126):
        market = rng.gauss(0.0, 0.002)
        factors = [rng.gauss(0.0, 0.008) for _ in range(7)]
        for i, code in enumerate(panel):
            shock = {"A": 0.025, "B": -0.012, "C": 0.005}.get(code, 0.0) if day == 120 else 0.0
            noise = rng.gauss(0.0, 0.002)
            panel[code].append(market + factors[i] + factors[i + 1] + noise + shock)
    return panel


# 用历史序列的正相关系数建有向近邻图，逐行归一化为转移概率。
def build_graph(history: Panel, k: int = 2) -> Graph:
    if k < 1 or not history or len({len(row) for row in history.values()}) != 1:
        raise ValueError("需要正整数 k 和按日期对齐的非空面板")
    if len(next(iter(history.values()))) < 2:
        raise ValueError("至少需要两个观察日")
    active = {name for name, row in history.items() if pstdev(row) > 0}
    graph = {}
    for source, x in history.items():
        candidates = []
        if source in active:
            for target in sorted(active - {source}):
                weight = correlation(x, history[target])
                if weight > 0:
                    candidates.append((target, weight))
        top = sorted(candidates, key=lambda pair: -pair[1])[:k]
        total = fsum(weight for _, weight in top)
        graph[source] = {name: weight / total for name, weight in top}
    return graph


# 以直接关联企业为重启分布，零出度节点的质量也按该分布回流。
def propagate(graph: Graph, seeds: set[str], damping: float = 0.85) -> dict[str, float]:
    if not seeds or not seeds.issubset(graph) or not 0 <= damping < 1:
        raise ValueError("需要图内的种子节点和 [0, 1) 范围内的阻尼系数")
    restart = {node: float(node in seeds) / len(seeds) for node in graph}
    scores = restart.copy()
    for _ in range(500):
        dangling = fsum(scores[node] for node, row in graph.items() if not row)
        updated = {node: (1 - damping + damping * dangling) * p for node, p in restart.items()}
        for node, row in graph.items():
            for other, weight in row.items():
                updated[other] += damping * scores[node] * weight
        if fsum(abs(updated[node] - scores[node]) for node in graph) < 1e-12:
            return updated
        scores = updated
    raise RuntimeError("传播分数未收敛")


# 先截断到事件日前一日，避免构图、动量和波动率读入标签窗口。
def features(panel: Panel, day: int, seeds: set[str]) -> dict[str, tuple[float, float, float]]:
    if day < 120 or any(len(row) < day for row in panel.values()):
        raise ValueError("需要完整的 120 日历史")
    history = {name: row[day - 120:day] for name, row in panel.items()}
    scores = propagate(build_graph(history), seeds)
    return {
        name: (scores[name], fsum(row[-20:]), pstdev(row[-20:]) * sqrt(252))
        for name, row in history.items()
    }


# 用事件前 100 个估计样本拟合市场模型，在 T 至 T+5 累加实际值与拟合值之差。
def abnormal_return(stock: list[float], market: list[float], day: int) -> float:
    if day < 120 or min(len(stock), len(market)) < day + 6:
        raise ValueError("估计窗口或六个事件日不完整")
    x, y = market[day - 120:day - 20], stock[day - 120:day - 20]
    mx, my = fmean(x), fmean(y)
    variance_sum = fsum((xi - mx) ** 2 for xi in x)
    covariance_sum = fsum((xi - mx) * (yi - my) for xi, yi in zip(x, y))
    beta = covariance_sum / variance_sum if variance_sum else 0.0
    alpha = my - beta * mx
    return fsum(stock[t] - alpha - beta * market[t] for t in range(day, day + 6))


# 按虚构节点标识展示特征和事后标签，便于对照两者的含义。
def main() -> None:
    panel = synthetic_panel()
    day = 120
    rows = features(panel, day, {"A"})
    market = [fmean(values) for values in zip(*panel.values(), strict=True)]
    print("Synthetic event at A | features as of T-1 | label observed through T+5")
    print("Node      PPR    Momentum20    Vol20(ann.)     CAR[0,5]")
    for name, (score, momentum, volatility) in rows.items():
        label = abnormal_return(panel[name], market, day)
        print(f"{name:4} {score:8.4f} {momentum:13.2%} {volatility:14.2%} {label:12.2%}")


if __name__ == "__main__":
    main()
