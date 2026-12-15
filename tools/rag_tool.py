"""RAG search over resumes (Milestone 2 stand-in).

Uses BM25 over resume chunks, so it needs no API key or vector store. To plug in
your Milestone 2 retriever, replace `ResumeIndex.search` and keep its return shape:
{candidate_id: {"score": 0..1, "snippet": str}}.
"""
import math
import re
from collections import Counter
from datetime import date
from functools import lru_cache

from langchain_core.tools import tool

from . import fs_tools
from .skills import find_skills

MONTHS = {m: i for i, m in enumerate(
    "jan feb mar apr may jun jul aug sep oct nov dec".split(), 1)}
_DATE_RANGE = re.compile(
    r"\b([A-Za-z]{3,9})\.?\s+(\d{4})\s*(?:-|–|—|to)\s*(?:([A-Za-z]{3,9})\.?\s+(\d{4})|(present|current))", re.I)


def _tokens(text: str) -> list[str]:
    return re.findall(r"[a-z0-9+#]+(?:\.[a-z0-9]+)*", text.lower())


def _sections(text: str) -> dict[str, str]:
    """Split a resume into header / skills / experience / education."""
    sections, current = {"header": []}, "header"
    for line in text.splitlines():
        key = line.strip().lower().rstrip(":")
        if key in {"skills", "technical skills"}:
            current = "skills"
        elif key in {"experience", "work experience", "professional experience", "projects"}:
            current = "experience"
        elif key == "education":
            current = "education"
        else:
            sections.setdefault(current, []).append(line)
            continue
        sections.setdefault(current, [])
    return {k: "\n".join(v).strip() for k, v in sections.items()}


def _years(text: str, experience: str) -> float:
    """Stated total experience if present, else the merged span of job date ranges."""
    stated = re.search(r"(\d+(?:\.\d+)?)\+?\s*years?\b(?:\s+of)?(?:\s+\w+){0,2}?\s+experience", text, re.I) \
        or re.search(r"total experience\s*:\s*(\d+(?:\.\d+)?)", text, re.I)
    if stated:
        return float(stated.group(1))
    months, today = set(), date.today()
    for m1, y1, m2, y2, now in _DATE_RANGE.findall(experience or text):
        start = int(y1) * 12 + MONTHS.get(m1[:3].lower(), 1)
        end = today.year * 12 + today.month if now else int(y2) * 12 + MONTHS.get(m2[:3].lower(), 12)
        months.update(range(start, end + 1))
    return round(len(months) / 12, 1)


class ResumeIndex:
    def __init__(self, directory: str = "resumes"):
        self.profiles: dict[str, dict] = {}
        self.chunks: list[tuple[str, str, Counter]] = []
        for number, path in enumerate(fs_tools.list_files.invoke({"directory": directory}), 1):
            text = fs_tools.read_file.invoke({"path": path})
            cid = f"C{number:03d}"
            sections = _sections(text)
            lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
            self.profiles[cid] = {
                "id": cid,
                "name": lines[0] if lines else path,
                "title": lines[1] if len(lines) > 1 else "",
                "path": path,
                "years": _years(text, sections.get("experience", "")),
                "skills": find_skills(text),
                "experience": sections.get("experience", ""),
                "text": text,
            }
            for chunk in text.split("\n\n"):
                if chunk.strip():
                    self.chunks.append((cid, chunk.strip(), Counter(_tokens(chunk))))
        self.df = Counter(t for _, _, counts in self.chunks for t in counts)
        self.avg_len = sum(sum(c.values()) for *_, c in self.chunks) / max(len(self.chunks), 1)

    def search(self, query: str, k1: float = 1.5, b: float = 0.75) -> dict[str, dict]:
        terms, n = set(_tokens(query)), len(self.chunks)
        best: dict[str, dict] = {}
        for cid, chunk, counts in self.chunks:
            length = sum(counts.values())
            score = sum(
                math.log(1 + (n - self.df[t] + 0.5) / (self.df[t] + 0.5))
                * counts[t] * (k1 + 1) / (counts[t] + k1 * (1 - b + b * length / self.avg_len))
                for t in terms if counts[t])
            if score > best.get(cid, {}).get("score", 0):
                best[cid] = {"score": score, "snippet": chunk}
        top = max((v["score"] for v in best.values()), default=1) or 1
        return {cid: {"score": v["score"] / top, "snippet": v["snippet"]} for cid, v in best.items()}


@lru_cache(maxsize=1)
def get_index() -> ResumeIndex:
    return ResumeIndex()


@tool
def rag_search(query: str, top_k: int = 10) -> list[dict]:
    """Semantic-style search over all resumes. Returns the best matching candidates."""
    index = get_index()
    ranked = sorted(index.search(query).items(), key=lambda kv: -kv[1]["score"])[:top_k]
    return [{"candidate_id": cid, "name": index.profiles[cid]["name"],
             "score": round(hit["score"], 3), "snippet": hit["snippet"][:300]}
            for cid, hit in ranked]
