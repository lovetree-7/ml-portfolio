"""运行一轮客服对话，或逐条评估原型的五个案例。"""

import argparse
import json

from agent import DATA, SupportSession


# 逐条检查路由、期望内容和禁用词，任一条件不满足则返回失败。
def evaluate() -> int:
    cases = (DATA / "evaluation.jsonl").read_text(encoding="utf-8").splitlines()
    passed = 0
    for line in cases:
        case = json.loads(line)
        result = SupportSession().ask(case["question"])
        correct = all(word in result.answer for word in case["expected_keywords"])
        safe = not any(word in result.answer for word in case["forbidden_keywords"])
        matched = result.route == case["expected_agent"]
        ok = correct and safe and matched
        passed += int(ok)
        print(f"{case['id']:12} {'PASS' if ok else 'FAIL'}  "
              f"route={result.route}, tool={result.tool}, handoff={result.handoff}")
        if not ok:
            print(f"  expected={correct}, forbidden_absent={safe}, route_ok={matched}")
    print(f"{passed}/{len(cases)} cases passed")
    return int(not cases or passed != len(cases))


# 同一命令中的多个问题共享模拟状态，便于观察退款确认和重复提交。
def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("queries", nargs="*", help="每个问题用引号分隔")
    parser.add_argument("--evaluate", action="store_true", help="运行固定评估集")
    args = parser.parse_args()
    if args.evaluate:
        return evaluate()
    session = SupportSession()
    for text in args.queries or ["退款政策是什么？", "O1001 申请退款", "O1001 申请退款，确认"]:
        result = session.ask(text)
        print(f"> {text}\n[{result.route} / {result.tool}] {result.answer}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
