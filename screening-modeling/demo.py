"""用手工构造的二分类评分演示带召回约束的模型和阈值选择。"""

from dataclasses import dataclass
from fractions import Fraction
from itertools import groupby


# 每行依次为抽象标签、评分器 A 的分数和评分器 B 的分数。
# 分数只表示排序，不是概率。验证集和留出集独立编写。
VALIDATION = (
    (1, 20, 20), (1, 19, 18), (1, 18, 16), (1, 16, 13), (1, 11, 12),
    (1, 4, 8), (0, 17, 19), (0, 15, 17), (0, 14, 15), (0, 13, 14),
    (0, 12, 11), (0, 10, 10), (0, 9, 9), (0, 8, 7), (0, 7, 6),
    (0, 6, 5), (0, 5, 4), (0, 3, 3), (0, 2, 2), (0, 1, 1),
)
HOLDOUT = (
    (1, 19, 18), (1, 16, 15), (1, 11, 12), (1, 10, 11), (1, 9, 8),
    (1, 3, 4), (0, 20, 20), (0, 18, 17), (0, 16, 14), (0, 14, 13),
    (0, 12, 12), (0, 10, 11), (0, 10, 10), (0, 8, 8), (0, 8, 7),
    (0, 7, 7), (0, 6, 6), (0, 5, 5), (0, 4, 2), (0, 2, 1),
)
SCORE_COLUMNS = {"A": 1, "B": 2}
DEFAULT_FLOOR = Fraction(3, 4)


@dataclass(frozen=True)
class Result:
    model: str
    threshold: int
    tp: int
    fp: int
    fn: int

    # 采用精确分数比较召回率下限，避免小数舍入影响边界判断。
    @property
    def recall(self):
        return Fraction(self.tp, self.tp + self.fn)

    # 直接从混淆计数计算 F1，未选中任何样本时返回零。
    @property
    def f1(self):
        return Fraction(2 * self.tp, 2 * self.tp + self.fp + self.fn)


# 检查标签并统计实际正类数量，缺少正类时无法评估召回率。
def positives(rows):
    if any(row[0] not in (0, 1) for row in rows):
        raise ValueError("标签必须是 0 或 1")
    total = sum(row[0] for row in rows)
    if total == 0:
        raise ValueError("样本中没有正类，召回率无定义")
    return total


# 按分数降序累加混淆计数，并在相同得分的整组样本加入后评估。
def candidates(rows, model):
    total = positives(rows)
    column = SCORE_COLUMNS[model]
    ordered = sorted(rows, key=lambda row: row[column], reverse=True)
    tp = fp = 0
    for score, tied in groupby(ordered, key=lambda row: row[column]):
        for row in tied:
            tp += row[0]
            fp += 1 - row[0]
        yield Result(model, score, tp, fp, total - tp)


# 先按召回率过滤，再按 F1、误报数和固定顺序选择一个方案。
def select(validation, floor=DEFAULT_FLOOR):
    if not 0 < floor <= 1:
        raise ValueError("召回下限必须在 (0, 1] 内")
    feasible = (
        result
        for model in SCORE_COLUMNS
        for result in candidates(validation, model)
        if result.recall >= floor
    )
    return min(feasible, key=lambda x: (-x.f1, x.fp, x.model, -x.threshold))


# 在留出集上只执行一次固定决策，分数等于阈值时判为正类。
def evaluate(rows, model, threshold):
    total = positives(rows)
    column = SCORE_COLUMNS[model]
    predicted = [row[0] for row in rows if row[column] >= threshold]
    tp = sum(predicted)
    return Result(model, threshold, tp, len(predicted) - tp, total - tp)


# 输出原始计数，让读者可以直接复算两项指标。
def display(label, result):
    print(
        f"{label} | {result.model} | {result.threshold:2d} | "
        f"{result.tp}/{result.fp}/{result.fn} | "
        f"{float(result.recall):.2%} | {float(result.f1):.4f}"
    )


# 在验证集上比较不同约束，再用预先指定的主方案评估留出集。
def main():
    print("纯合成评分 | 评分器 | 阈值 | TP/FP/FN | 召回率 | F1")
    primary = select(VALIDATION, DEFAULT_FLOOR)
    for floor in (Fraction(1, 2), DEFAULT_FLOOR, Fraction(9, 10)):
        result = primary if floor == DEFAULT_FLOOR else select(VALIDATION, floor)
        display(f"验证集下限 {float(floor):.0%}", result)
    held = evaluate(HOLDOUT, primary.model, primary.threshold)
    display("留出集固定方案", held)


if __name__ == "__main__":
    main()
