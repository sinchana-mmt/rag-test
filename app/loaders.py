import json
import os
import re
from pathlib import Path

import openpyxl
import pandas as pd
from PyPDF2 import PdfReader

from app.models import Chunk


def load_sources(sources_dir: str) -> list[Chunk]:
    chunks: list[Chunk] = []
    path = Path(sources_dir)
    if not path.exists():
        return chunks

    for file in sorted(path.iterdir()):
        ext = file.suffix.lower()
        if ext == ".json":
            chunks.extend(_load_json(file))
        elif ext in (".xlsx", ".xls"):
            chunks.extend(_load_excel(file))
        elif ext == ".csv":
            chunks.extend(_load_csv(file))
        elif ext == ".pdf":
            chunks.extend(_load_pdf(file))
        elif ext == ".docx":
            chunks.extend(_load_docx(file))
        elif ext == ".md":
            chunks.extend(_load_markdown(file))
        elif ext == ".txt":
            chunks.extend(_load_txt(file))
    return chunks


def _load_json(path: Path) -> list[Chunk]:
    with open(path, encoding="utf-8") as f:
        data = json.load(f)
    if isinstance(data, list):
        return [_faq_record_to_chunk(r, path.name, i) for i, r in enumerate(data)]
    return []


def _load_excel(path: Path) -> list[Chunk]:
    df = pd.read_excel(path, engine="openpyxl")
    return _dataframe_to_chunks(df, path.name)


def _load_csv(path: Path) -> list[Chunk]:
    df = pd.read_csv(path, encoding="utf-8")
    return _dataframe_to_chunks(df, path.name)


def _dataframe_to_chunks(df: pd.DataFrame, source: str) -> list[Chunk]:
    cols_lower = {c: c.lower().strip() for c in df.columns}
    df = df.rename(columns=cols_lower)
    chunks = []

    has_faq_fields = {"screen", "scenario"}.issubset(set(df.columns)) or {
        "what you see",
        "what to do",
    }.issubset(set(df.columns))

    if has_faq_fields:
        for i, row in df.iterrows():
            record = {k: str(v) for k, v in row.to_dict().items() if pd.notna(v)}
            chunks.append(_faq_record_to_chunk(record, source, i))
    else:
        has_question = any("question" in c for c in df.columns)
        has_resolution = any(
            c in df.columns for c in ["resolution", "answer", "solution"]
        )
        if has_question and has_resolution:
            q_col = next(c for c in df.columns if "question" in c)
            r_col = next(
                c for c in df.columns if c in ["resolution", "answer", "solution"]
            )
            for i, row in df.iterrows():
                if pd.notna(row[q_col]) and pd.notna(row[r_col]):
                    text = f"Question: {row[q_col]}\nAnswer: {row[r_col]}"
                    chunks.append(
                        Chunk(
                            id=f"{source}:ticket:{i}",
                            text=text,
                            source=source,
                            source_type="ticket",
                            section=f"Ticket {i}",
                        )
                    )
        else:
            for i, row in df.iterrows():
                text = "\n".join(
                    f"{k}: {v}" for k, v in row.to_dict().items() if pd.notna(v)
                )
                chunks.append(
                    Chunk(
                        id=f"{source}:row:{i}",
                        text=text,
                        source=source,
                        source_type="table",
                        section=f"Row {i}",
                    )
                )
    return chunks


def _faq_record_to_chunk(record: dict, source: str, index: int) -> Chunk:
    case_num = record.get("case", record.get("case_number", record.get("#", str(index + 1))))
    screen = record.get("screen", "")
    scenario = record.get("scenario", "")
    what_you_see = record.get("what you see", record.get("what_you_see", ""))
    what_it_means = record.get("what it means", record.get("what_it_means", ""))
    what_to_do = record.get("what to do", record.get("what_to_do", ""))
    pass_when = record.get("pass when", record.get("pass_when", ""))
    escalate_when = record.get("escalate when", record.get("escalate_when", ""))

    parts = []
    if screen:
        parts.append(f"Screen: {screen}")
    if scenario:
        parts.append(f"Scenario: {scenario}")
    if what_you_see:
        parts.append(f"What you see: {what_you_see}")
    if what_it_means:
        parts.append(f"What it means: {what_it_means}")
    if what_to_do:
        parts.append(f"What to do:\n{what_to_do}")
    if pass_when:
        parts.append(f"Pass when: {pass_when}")
    if escalate_when:
        parts.append(f"Escalate when: {escalate_when}")

    text = "\n".join(parts) if parts else "\n".join(
        f"{k}: {v}" for k, v in record.items()
    )

    return Chunk(
        id=f"{source}:faq:{case_num}",
        text=text,
        source=source,
        source_type="faq",
        section=f"FAQ case {case_num}",
        screen=screen,
        message=what_you_see,
    )


def _load_pdf(path: Path) -> list[Chunk]:
    reader = PdfReader(str(path))
    full_text = ""
    for page in reader.pages:
        t = page.extract_text()
        if t:
            full_text += t + "\n"
    return _split_text_into_chunks(full_text, path.name, "pdf")


def _load_docx(path: Path) -> list[Chunk]:
    from docx import Document

    doc = Document(str(path))
    sections: list[tuple[str, str]] = []
    current_heading = "Introduction"
    current_text = []

    for para in doc.paragraphs:
        if para.style and para.style.name and para.style.name.startswith("Heading"):
            if current_text:
                sections.append((current_heading, "\n".join(current_text)))
                current_text = []
            current_heading = para.text.strip()
        else:
            if para.text.strip():
                current_text.append(para.text.strip())

    if current_text:
        sections.append((current_heading, "\n".join(current_text)))

    for table in doc.tables:
        rows = []
        for row in table.rows:
            cells = [cell.text.strip() for cell in row.cells]
            rows.append(" | ".join(cells))
        if rows:
            header = rows[0] if rows else "Table"
            sections.append((f"Table: {header[:60]}", "\n".join(rows)))

    chunks = []
    for i, (heading, text) in enumerate(sections):
        if len(text.strip()) < 20:
            continue
        chunks.append(
            Chunk(
                id=f"{path.name}:section:{i}",
                text=f"{heading}\n\n{text}",
                source=path.name,
                source_type="manual",
                section=heading,
            )
        )
    return chunks


def _load_markdown(path: Path) -> list[Chunk]:
    with open(path, encoding="utf-8") as f:
        text = f.read()
    return _split_text_into_chunks(text, path.name, "manual")


def _load_txt(path: Path) -> list[Chunk]:
    with open(path, encoding="utf-8") as f:
        text = f.read()
    return _split_text_into_chunks(text, path.name, "manual")


def _split_text_into_chunks(
    text: str, source: str, source_type: str
) -> list[Chunk]:
    sections = re.split(r"\n(?=#{1,3}\s|\d+\.\s+[A-Z])", text)
    chunks = []
    for i, section in enumerate(sections):
        section = section.strip()
        if len(section) < 20:
            continue
        first_line = section.split("\n")[0].strip().lstrip("#").strip()
        heading = first_line[:80] if first_line else f"Section {i + 1}"

        if len(section) > 1500:
            paragraphs = section.split("\n\n")
            sub_chunks = []
            current = ""
            for p in paragraphs:
                if len(current) + len(p) > 1200:
                    if current:
                        sub_chunks.append(current)
                    current = p
                else:
                    current = current + "\n\n" + p if current else p
            if current:
                sub_chunks.append(current)
            for j, sc in enumerate(sub_chunks):
                chunks.append(
                    Chunk(
                        id=f"{source}:section:{i}:{j}",
                        text=sc.strip(),
                        source=source,
                        source_type=source_type,
                        section=f"{heading} (part {j + 1})",
                    )
                )
        else:
            chunks.append(
                Chunk(
                    id=f"{source}:section:{i}",
                    text=section,
                    source=source,
                    source_type=source_type,
                    section=heading,
                )
            )
    return chunks
