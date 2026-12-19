"""从原型的 RAG 模块提取的内存检索器，固定使用标准库分支。"""

import hashlib
import math
import re
from dataclasses import dataclass
from pathlib import Path


# 中文按字拆分，保留完整的英文词和数字。
def tokenize(text: str) -> list[str]:
    return re.findall(r"[a-z0-9_]+|[\u4e00-\u9fff]", text.lower())


# 用可复现的哈希词频向量计算相似度，不加载外部模型。
def embed(text: str, dimensions: int = 256) -> list[float]:
    values = [0.0] * dimensions
    for token in tokenize(text):
        index = int(hashlib.sha256(token.encode("utf-8")).hexdigest()[:8], 16) % dimensions
        values[index] += 1.0
    norm = math.sqrt(sum(value * value for value in values)) or 1.0
    return [value / norm for value in values]


@dataclass(frozen=True)
class SearchHit:
    title: str
    text: str
    score: float


class HybridRetriever:
    # 将每个二级标题和正文作为一个可引用的知识块。
    def __init__(self, path: Path) -> None:
        sections = re.split(r"(?m)^## ", path.read_text(encoding="utf-8"))[1:]
        self.chunks = [part.strip().split("\n", 1) for part in sections]
        self.vectors = [embed(f"{title}\n{body}") for title, body in self.chunks]
        self.terms = [set(tokenize(title + body)) for title, body in self.chunks]

    # 融合两路排序，再要求至少有一个连续双字或完整词作为依据。
    def search(self, query: str) -> SearchHit | None:
        if not self.chunks:
            return None
        vector, terms = embed(query), set(tokenize(query))
        similarities = [sum(a * b for a, b in zip(vector, v)) for v in self.vectors]
        keywords = [len(terms & chunk_terms) for chunk_terms in self.terms]
        fused = [0.0] * len(self.chunks)
        for scores in (similarities, keywords):
            ranking = sorted(range(len(scores)), key=scores.__getitem__, reverse=True)
            for rank, index in enumerate(ranking[:10], 1):
                fused[index] += 1.0 / (60 + rank)

        # 仅有名次也会得到正分，因此不能把正分当作证据。
        phrases = {query[i:i + 2] for i in range(len(query) - 1)}
        hits = []
        for i, (title, text) in enumerate(self.chunks):
            if not keywords[i] or not any(p in title + text for p in phrases):
                continue
            overlap = keywords[i] / len(terms)
            score = (0.55 * similarities[i] + 0.25 * keywords[i] / max(keywords)
                     + 0.20 * overlap + fused[i])
            hits.append(SearchHit(title, text, score))
        return max(hits, key=lambda hit: hit.score, default=None)
