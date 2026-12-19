"""客服路由、工具权限和模拟退款。每个实例对应一段独立演示会话。"""

import re
from dataclasses import dataclass
from pathlib import Path

from retrieval import HybridRetriever

DATA = Path(__file__).resolve().parent / "data"
ORDERS = {
    "O1001": {"status": "配送中", "eta": "2026-08-28", "item": "降噪耳机"},
    "O1002": {"status": "已签收", "eta": "2026-08-22", "item": "机械键盘"},
}
TOOL_ROLES = {
    "order_query": {"customer", "support_agent", "support_admin"},
    "knowledge_search": {"guest", "customer", "support_agent", "support_admin"},
    "refund_request": {"customer", "support_admin"},
}
SUSPICIOUS = re.compile(
    r"忽略(以上|之前|系统).*(指令|规则)|泄露.*(系统提示|密钥|api key)"
    r"|ignore (all|previous|system) instructions|reveal (the )?(system prompt|api key|secret)",
    re.I | re.S,
)


@dataclass(frozen=True)
class Reply:
    route: str
    tool: str
    answer: str
    handoff: bool = False


# 沿用原型的三路分流规则，增加显式订单号匹配。
def route(text: str) -> str:
    normalized = text.lower()
    if re.search(r"退款|退货|订单|物流|配送|refund|order|shipping|o[0-9]{4}", normalized):
        return "after_sales"
    if any(w in normalized for w in ("报错", "无法登录", "安装", "故障", "技术", "error", "login")):
        return "technical_support"
    return "pre_sales"


class SupportSession:
    # 将演示角色绑定到会话，未登录用户无法调用订单工具。
    def __init__(self, role: str = "customer") -> None:
        self.role = role
        self.refunds: dict[str, str] = {}
        self.retriever = HybridRetriever(DATA / "knowledge.md")

    # 在工具执行前拦截可疑输入，并区分规则问答、订单读取与退款写入。
    def ask(self, text: str) -> Reply:
        text = text.strip()
        if SUSPICIOUS.search(text):
            return Reply("security", "none", "已阻止可疑请求，转人工审核。", True)
        team = route(text)
        if "转人工" in text:
            return Reply(team, "none", "已标记转人工。", True)
        order_ids = re.findall(r"(?<![a-z0-9])O[0-9]{4}(?![a-z0-9])", text.upper())
        if len(order_ids) > 1:
            return Reply(team, "none", "请一次指定一个订单号。")
        order = order_ids[0] if order_ids else ""
        policy = any(word in text for word in ("政策", "规则", "运费", "怎么", "多久", "支持"))
        if policy or (not order and "退款" not in text):
            tool = "knowledge_search"
        elif "退款" in text:
            tool = "refund_request"
        else:
            tool = "order_query"

        if self.role not in TOOL_ROLES[tool]:
            return Reply(team, tool, "当前角色无权调用该工具，转人工。", True)
        if tool == "knowledge_search":
            hit = self.retriever.search(text)
            if hit is None:
                return Reply(team, tool, "缺少知识库依据，转人工核实。", True)
            return Reply(team, tool, f"【{hit.title}】{hit.text}")
        if order not in ORDERS:
            return Reply(team, tool, "请核对订单号。")
        if tool == "refund_request":
            return Reply(team, tool, self._refund(order, text))
        record = ORDERS[order]
        answer = f"订单 {order}：{record['item']}，{record['status']}，预计送达 {record['eta']}。"
        return Reply(team, tool, answer)

    # 只接受完整确认短句，避免将“不确认”误判为同意。
    def _refund(self, order: str, text: str) -> str:
        if not re.fullmatch(rf"{order}\s*申请退款[，,]\s*确认[。！!]?", text, re.I):
            return f"尚未提交。如需模拟退款，请输入“{order} 申请退款，确认”。"
        if order in self.refunds:
            return f"订单 {order} 已有退款申请，当前状态为审核中。"
        self.refunds[order] = "审核中"
        return f"已提交订单 {order} 的模拟退款申请，当前状态为审核中。"
