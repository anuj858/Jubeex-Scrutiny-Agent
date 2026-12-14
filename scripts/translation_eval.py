"""Run the reference documents through TranslationWorkflow and score them.

uv run python scripts/translation_eval.py [--tier low|high] [--only habc,defect,slp]

Each document is uploaded to translation-input/{name}.pdf, translated
in-process with the cache cleared, and compared with its reference: page
count, word recall and order similarity, key facts, and side-by-side PNGs in
/tmp/jx_eval.
"""

from __future__ import annotations

import argparse
import asyncio
import difflib
import io
import json
import re
from collections import Counter
from pathlib import Path

import httpx
import pymupdf
from docx import Document

from extraction_review.s3_artifacts import put_object_bytes
from extraction_review.translation import workflow as translation_workflow
from extraction_review.translation.workflow import (
    TranslationEvent,
    clear_translation_cache,
    workflow,
)

OUT = Path("/tmp/jx_eval")
DOWNLOADS = Path.home() / "Downloads"
SOURCES = Path.home() / "Documents/Translate"
ATTACHMENTS = Path.home() / (
    ".cursor/projects/Users-laptopbazaar-Documents-Jubeex-Parse/attachments/"
    "2cbc7013-b157-4750-a9d9-0c831cb789ac"
)

CASES = {
    "habc": {
        "source": SOURCES / "HABC_266_2021_Allahabad_dtd-23-07-2021.pdf",
        "reference": DOWNLOADS / "HABC_266_2021_Allahabad_dtd-23-07-2021.pdf",
        "scanned": False,
        "facts": ["2021:AHC:98208", "A.F.R.", "266 of 2021", "498A", "7408/2020", "Shamim Ahmed"],
    },
    "defect": {
        "source": SOURCES / "Defect File 017 (2).pdf",
        "reference": DOWNLOADS / "Defect File 017 (2).pdf",
        "scanned": False,
        "facts": ["N251548246", "12.11.2025", "114", "139.52", "2725342", "Shorena Khaindrava"],
    },
    "slp": {
        "source": SOURCES / "SLP FINL - Girish Gupta 31.08.2024 final-pages-5.pdf",
        "reference": ATTACHMENTS / "SLP_FINL_-_Girish_Gupta_31.08.2024_final-pages-5-2.pdf",
        "scanned": True,
        "facts": ["42/2021", "420", "406", "34", "9763558219", "411001", "Ratna Sapkale"],
    },
    "pawan": {
        "source": SOURCES / "SLP Pawan Vernacular.pdf",
        "reference": DOWNLOADS / "SLP Pawan Translated .pdf",
        "scanned": True,
        "facts": ["578/2009", "Aurangabad", "Jadhav", "12 (1)", "10 (1)", "Housing Society", "Office Seal", "True Translated Copy"],
    },
}

_WORD = re.compile(r"[a-z0-9]+(?:[.:/'-][a-z0-9]+)*")


def pdf_pages_text(pdf: bytes) -> list[str]:
    with pymupdf.open(stream=pdf, filetype="pdf") as document:
        return [page.get_text("text") for page in document]


def words(text: str) -> list[str]:
    return _WORD.findall(text.lower().replace("\u2019", "'"))


def score(reference: list[str], output: list[str], facts: list[str]) -> dict:
    ref_words = words(" ".join(reference))
    out_words = words(" ".join(output))
    ref_count, out_count = Counter(ref_words), Counter(out_words)
    overlap = sum((ref_count & out_count).values())
    joined = " ".join(output)
    squashed = re.sub(r"\s+", "", joined).lower()
    return {
        "pages": [len(reference), len(output)],
        "word_recall": round(overlap / max(len(ref_words), 1), 3),
        "word_precision": round(overlap / max(len(out_words), 1), 3),
        "order_similarity": round(difflib.SequenceMatcher(None, ref_words, out_words, autojunk=False).ratio(), 3),
        "missing_facts": [fact for fact in facts if re.sub(r"\s+", "", fact).lower() not in squashed],
        "missing_words": [word for word, _ in (ref_count - out_count).most_common(25)],
    }


def side_by_side(reference: bytes, output: bytes, name: str) -> list[str]:
    paths: list[str] = []
    with pymupdf.open(stream=reference, filetype="pdf") as ref, pymupdf.open(stream=output, filetype="pdf") as out:
        for index in range(max(len(ref), len(out))):
            sheet = pymupdf.open()
            page = sheet.new_page(width=1200, height=842)
            for column, document in enumerate((ref, out)):
                if index < len(document):
                    page.show_pdf_page(pymupdf.Rect(600 * column, 0, 600 * column + 596, 842), document, index)
            page.draw_line((600, 0), (600, 842), color=(1, 0, 0), width=1)
            path = OUT / f"{name}_p{index + 1}.png"
            page.get_pixmap(dpi=90).save(path)
            sheet.close()
            paths.append(str(path))
    return paths


async def run_case(name: str, case: dict, tier: str) -> dict:
    url = put_object_bytes(
        f"translation-input/{name}.pdf",
        Path(case["source"]).read_bytes(),
        content_type="application/pdf",
        download_name=f"{name}.pdf",
    )
    if not url:
        raise RuntimeError("Could not upload the source PDF; is the artifact bucket set?")
    handler = workflow.run(
        start_event=TranslationEvent(
            model_tier=tier,
            handwritten_or_scanned=case["scanned"],
            download_url=url,
        )
    )
    async for event in handler.stream_events():
        message = getattr(event, "message", None)
        if message:
            print(f"  [{name}] {message}", flush=True)
    result = await handler
    async with httpx.AsyncClient(timeout=120) as client:
        pdf = (await client.get(result.pdf_url)).content
        docx = (await client.get(result.docx_url)).content if result.docx_url else b""
    (OUT / f"{name}.pdf").write_bytes(pdf)
    (OUT / f"{name}.docx").write_bytes(docx)
    reference = Path(case["reference"]).read_bytes()
    report = score(pdf_pages_text(reference), pdf_pages_text(pdf), case["facts"])
    if docx:
        document = Document(io.BytesIO(docx))
        cells = [cell.text for table in document.tables for row in table.rows for cell in row.cells]
        docx_text = "\n".join([paragraph.text for paragraph in document.paragraphs] + cells)
        report["docx_missing_facts"] = score(pdf_pages_text(reference), [docx_text], case["facts"])["missing_facts"]
    report.update(
        reader=result.reader,
        translator=result.translator,
        renderer=result.renderer,
        flagged=[(item.id, item.reason) for item in result.flagged_blocks],
        cost_usd=result.usage.get("cost_usd"),
        images=side_by_side(reference, pdf, name),
        pdf_url=result.pdf_url,
        docx_url=result.docx_url,
    )
    return report


async def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--tier", default="low", choices=["low", "high"])
    parser.add_argument("--only", default=",".join(CASES))
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    clear_translation_cache()
    # Every eval run must exercise the pipeline, not the S3 cache.
    translation_workflow.load_cached_translation = lambda *_args, **_kwargs: None
    names = [name.strip() for name in args.only.split(",") if name.strip()]
    reports = await asyncio.gather(*(run_case(name, CASES[name], args.tier) for name in names), return_exceptions=True)
    summary = {}
    for name, report in zip(names, reports, strict=True):
        if isinstance(report, BaseException):
            summary[name] = {"error": f"{type(report).__name__}: {report}"}
            continue
        summary[name] = {key: value for key, value in report.items() if key not in {"pdf_url", "docx_url"}}
        (OUT / f"{name}_urls.json").write_text(json.dumps({"pdf_url": report["pdf_url"], "docx_url": report["docx_url"]}))
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False))
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    asyncio.run(main())
