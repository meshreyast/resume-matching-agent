"""File system tools (Milestone 1 stand-in).

Swap in your own Milestone 1 functions by keeping these tool names and arguments.
All paths are confined to WORKSPACE so a chat message cannot read arbitrary files.
"""
from pathlib import Path

from langchain_core.tools import tool

WORKSPACE = Path(__file__).resolve().parent.parent / "data"
SUPPORTED = {".txt", ".md", ".pdf", ".docx"}


def _safe(path: str) -> Path:
    target = (WORKSPACE / path).resolve()
    if not target.is_relative_to(WORKSPACE.resolve()):
        raise ValueError(f"Path '{path}' is outside the workspace")
    return target


def extract_text(path: Path) -> str:
    suffix = path.suffix.lower()
    if suffix == ".pdf":
        from pypdf import PdfReader
        return "\n".join(page.extract_text() or "" for page in PdfReader(path).pages)
    if suffix == ".docx":
        from docx import Document
        return "\n".join(p.text for p in Document(str(path)).paragraphs)
    return path.read_text(encoding="utf-8", errors="replace")


@tool
def list_files(directory: str = "resumes") -> list[str]:
    """List supported documents in a workspace directory."""
    folder = _safe(directory)
    if not folder.is_dir():
        return []
    return sorted(str(p.relative_to(WORKSPACE)) for p in folder.iterdir()
                  if p.suffix.lower() in SUPPORTED)


@tool
def read_file(path: str) -> str:
    """Read a TXT, MD, PDF or DOCX file from the workspace."""
    return extract_text(_safe(path))


@tool
def write_file(path: str, content: str) -> str:
    """Write a text file inside the workspace."""
    target = _safe(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(content, encoding="utf-8")
    return str(target)


@tool
def search_in_files(keyword: str, directory: str = "resumes") -> list[dict]:
    """Case-insensitive keyword search across documents."""
    hits = []
    for rel in list_files.invoke({"directory": directory}):
        for line in extract_text(_safe(rel)).splitlines():
            if keyword.lower() in line.lower():
                hits.append({"file": rel, "line": line.strip()})
                break
    return hits
