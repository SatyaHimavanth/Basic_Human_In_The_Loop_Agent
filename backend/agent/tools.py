from __future__ import annotations

from pathlib import Path

from langchain_core.tools import tool

DOCS_DIR = Path(__file__).resolve().parents[1] / "docs"
DOCS_DIR.mkdir(parents=True, exist_ok=True)


def _resolve_docs_path(relative_path: str) -> Path:
    candidate = (DOCS_DIR / relative_path).resolve()
    if DOCS_DIR not in candidate.parents and candidate != DOCS_DIR:
        raise ValueError("Path must stay inside /docs")
    return candidate


@tool
def create_doc(path: str, content: str) -> str:
    """Create a new file in /docs with the provided content."""
    file_path = _resolve_docs_path(path)
    if file_path.exists():
        raise ValueError(f"File already exists: {path}")
    file_path.parent.mkdir(parents=True, exist_ok=True)
    file_path.write_text(content, encoding="utf-8")
    return f"Created {path}"


@tool
def read_doc(path: str) -> str:
    """Read and return file content from /docs."""
    file_path = _resolve_docs_path(path)
    if not file_path.exists() or not file_path.is_file():
        raise ValueError(f"File not found: {path}")
    return file_path.read_text(encoding="utf-8")


@tool
def edit_doc(path: str, content: str) -> str:
    """Edit an existing file in /docs by replacing its full content."""
    file_path = _resolve_docs_path(path)
    if not file_path.exists() or not file_path.is_file():
        raise ValueError(f"File not found: {path}")
    file_path.write_text(content, encoding="utf-8")
    return f"Updated {path}"


@tool
def delete_doc(path: str) -> str:
    """Delete a file from /docs."""
    file_path = _resolve_docs_path(path)
    if not file_path.exists() or not file_path.is_file():
        raise ValueError(f"File not found: {path}")
    file_path.unlink()
    return f"Deleted {path}"


TOOLS = [create_doc, read_doc, edit_doc, delete_doc]
