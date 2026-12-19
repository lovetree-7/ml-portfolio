"""Darcy 局部校正教学示例。只使用合成数据和 Python 标准库。"""

import argparse
from itertools import combinations
from math import fsum, pi, sin, sqrt


# 团队报告表 5-1、5-2 已舍入的平均相对 L2 误差，独立于合成实验。
REPORTED = (
    ("矩形", 0.0372, 0.0337),
    ("圆形", 0.0371, 0.0334),
    ("三角形", 0.0514, 0.0448),
    ("L 形", 0.0735, 0.0500),
)
SIDE = 12
WIDTH = 4


# 计算降幅，保留负值以显示指标恶化的情形。
def reduction(before, after):
    if before <= 0:
        raise ValueError("基线必须为正数")
    return 100 * (before - after) / before


# 计算向量差并检查维数，避免静默截断。
def subtract(a, b):
    return [x - y for x, y in zip(a, b, strict=True)]


# 计算平方范数，用于比较不同选块方案。
def squared(v):
    return fsum(x * x for x in v)


# 构造零 Dirichlet 边界下每个内点的有效邻居索引。
def neighbors(i):
    row, col = divmod(i, SIDE)
    for r, c in ((row - 1, col), (row + 1, col), (row, col - 1), (row, col + 1)):
        if 0 <= r < SIDE and 0 <= c < SIDE:
            yield r * SIDE + c


ADJACENT = tuple(tuple(neighbors(i)) for i in range(SIDE**2))


# 应用常渗透率下的五点格式，方程两侧均已乘以网格步长平方。
def apply(v):
    return [4 * x - fsum(v[j] for j in ADJACENT[i]) for i, x in enumerate(v)]


# 用已知离散解生成右端项，并向初始场加入局部扰动。
def synthetic_case():
    axis = [sin(pi * (i + 1) / (SIDE + 1)) for i in range(SIDE)]
    reference = [y * x for y in axis for x in axis]
    initial = reference.copy()
    for row, col, value in ((2, 2, 0.30), (2, 3, -0.18), (8, 7, 0.24), (6, 9, 0.06)):
        initial[row * SIDE + col] += value
    return initial, apply(reference), reference


# 将内部网格按行优先顺序划分为九个互不重叠的方块。
def blocks():
    return [
        tuple(r * SIDE + c for r in range(y, y + WIDTH) for c in range(x, x + WIDTH))
        for y in range(0, SIDE, WIDTH)
        for x in range(0, SIDE, WIDTH)
    ]


# 在单个块上同步执行加权 Jacobi，块外修正始终为零。
def local_action(residual, block, steps=5, omega=0.8):
    z = [0.0] * len(residual)
    for _ in range(steps):
        # 先计算整块的增量，再统一应用，避免读到本轮已更新的邻居。
        changes = [
            omega * (residual[i] - 4 * z[i] + fsum(z[j] for j in ADJACENT[i])) / 4
            for i in block
        ]
        for i, delta in zip(block, changes, strict=True):
            z[i] += delta
    return z


# 将选中块的修正或残差贡献叠加到同一个向量。
def combine(vectors, selected):
    return [fsum(vectors[j][i] for j in selected) for i in range(len(vectors[0]))]


# 枚举满足预算的组合，最小化更新后全域残差的平方范数。
def select(residual, effects, budget):
    if not 0 <= budget <= len(effects):
        raise ValueError("预算超出候选块数量")
    options = combinations(range(len(effects)), budget)
    return min(options, key=lambda ids: squared(subtract(residual, combine(effects, ids))))


# 仅用当前场和右端项选择校正区域，不读取参考解。
def correct(initial, rhs, budget):
    residual = subtract(rhs, apply(initial))
    actions = [local_action(residual, block) for block in blocks()]
    effects = [apply(z) for z in actions]
    chosen = select(residual, effects, budget)
    delta = combine(actions, chosen)
    return [u + z for u, z in zip(initial, delta, strict=True)], chosen


# 在选块完成后分别评价解误差和方程残差。
def metrics(field, rhs, reference):
    error = sqrt(squared(subtract(field, reference)) / squared(reference))
    residual = sqrt(squared(subtract(rhs, apply(field))) / squared(rhs))
    return error, residual


# 从报告中的汇总均值核算相对降幅，不启动任何模型或硬件任务。
def show_report():
    print("团队实验汇总 | 几何 | FNO | 校正后 | 按展示均值计算的相对降幅")
    for shape, before, after in REPORTED:
        print(f"{shape} | {before:.4f} | {after:.4f} | {reduction(before, after):.2f}%")


# 运行合成实验或单独核算既有实验结果。
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--report", action="store_true", help="只核算团队报告中的汇总结果")
    modes.add_argument("--budget", type=int, choices=range(len(blocks()) + 1), default=2)
    args = parser.parse_args()
    if args.report:
        show_report()
        return
    initial, rhs, reference = synthetic_case()
    updated, chosen = correct(initial, rhs, args.budget)
    print(f"合成实验 | 预算 {args.budget}/{len(blocks())} | 选中块编号（从 0 开始）{chosen}")
    for label, field in (("校正前", initial), ("校正后", updated)):
        error, residual = metrics(field, rhs, reference)
        print(f"{label} | 相对 L2 误差 {error:.6f} | 相对离散残差 {residual:.6f}")


if __name__ == "__main__":
    main()
