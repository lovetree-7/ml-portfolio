"""离线验证二分类评估流程。所有记录都是人为构造的无量纲分数。"""

from collections import defaultdict
from dataclasses import dataclass
from math import isfinite
from statistics import mean


@dataclass(frozen=True)
class Case:
    group: str
    label: int
    score: float


def aggregate(rows):
    # 同一对象的不同视图只投一票，并拒绝矛盾的标签。
    by_group = defaultdict(list)
    for row in rows:
        if not row.group or row.label not in (0, 1):
            raise ValueError("invalid group or label")
        if not isfinite(row.score) or not 0 <= row.score <= 1:
            raise ValueError("score outside [0, 1]")
        by_group[row.group].append(row)
    cases = []
    for name, views in by_group.items():
        if len({v.label for v in views}) != 1:
            raise ValueError("conflicting labels within a group")
        cases.append(Case(name, views[0].label, mean(v.score for v in views)))
    return cases


def classes(cases):
    # 正负类都必须存在，否则无法定义两类的排序或平衡准确率。
    positive = [c.score for c in cases if c.label == 1]
    negative = [c.score for c in cases if c.label == 0]
    if not positive or not negative:
        raise ValueError("both classes required")
    return positive, negative


def auc(cases):
    # 枚举小样本正负对，分数相同的对按半分计入 ROC AUC。
    positive, negative = classes(cases)
    return mean((p > n) + 0.5 * (p == n) for p in positive for n in negative)


def metrics(cases, threshold):
    # 用同一分界点统计混淆矩阵和两类的平均召回率。
    positive, negative = classes(cases)
    tp = sum(s >= threshold for s in positive)
    tn = sum(s < threshold for s in negative)
    fn, fp = len(positive) - tp, len(negative) - tn
    return {
        "tp": tp, "fn": fn, "tn": tn, "fp": fp,
        "accuracy": (tp + tn) / len(cases),
        "balanced_accuracy": (tp / len(positive) + tn / len(negative)) / 2,
    }


def evaluate(validation, holdout):
    # 验证集确定阈值后才评估留出集，阻止同一对象跨集合出现。
    val, test = aggregate(validation), aggregate(holdout)
    if {c.group for c in val} & {c.group for c in test}:
        raise ValueError("group leakage across splits")
    grid = (0.3, 0.4, 0.5, 0.6, 0.7)
    # 同分时依次偏好靠近 0.5 的阈值、较小的阈值。
    threshold = max(grid, key=lambda t: (
        metrics(val, t)["balanced_accuracy"], -abs(t - 0.5), -t
    ))
    return {"threshold": threshold, "groups": len(test), "auc": auc(test),
            **metrics(test, threshold)}


def example():
    # 用两套虚构分数演示多视图聚合，留出集包含难分的正负样例。
    validation = [Case(f"v{i}", int(i >= 4), score)
                  for i, score in enumerate([.12, .19, .35, .38, .43, .61, .65, .72])]
    holdout = [
        Case("a", 0, .14), Case("a", 0, .26), Case("b", 0, .32),
        Case("c", 0, .61), Case("d", 0, .12), Case("e", 0, .23),
        Case("f", 1, .34), Case("f", 1, .56), Case("g", 1, .77),
        Case("h", 1, .31),
    ]
    return validation, holdout


if __name__ == "__main__":
    result = evaluate(*example())
    print("Synthetic scores only | group-level evaluation")
    print("Threshold: {threshold:.2f} | Holdout groups: {groups}".format(**result))
    print("TP={tp} FN={fn} TN={tn} FP={fp}".format(**result))
    print("Accuracy={accuracy:.3f} | Balanced accuracy={balanced_accuracy:.3f} | "
          "ROC AUC={auc:.3f}".format(**result))
