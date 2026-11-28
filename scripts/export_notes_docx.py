"""Export the speaker notes to printable Word (.docx) and plain-text (.txt) files,
with every {fact} dynamically populated from results/tables.

Uses only the standard library to write both files, so it runs wherever the deck builds.
"""

from __future__ import annotations

import re
import sys
import zipfile
from pathlib import Path
from xml.sax.saxutils import escape

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import build_pptx  # noqa: E402

OUT_DOCX = ROOT / "presentation" / "speaker_notes.docx"
OUT_TXT = ROOT / "presentation" / "speaker_notes.txt"
OUT = OUT_DOCX  # backward-compatible alias
CHARS_PER_MIN = 235

CONTENT_TYPES = """<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">
  <Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>
  <Default Extension="xml" ContentType="application/xml"/>
  <Override PartName="/word/document.xml" ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.document.main+xml"/>
</Types>"""

RELS = """<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">
  <Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument" Target="word/document.xml"/>
</Relationships>"""


def _para(text: str, *, size: int = 22, bold: bool = False, color: str = "17171A", before: int = 60,
          after: int = 120) -> str:
    return (
        f'<w:p><w:pPr><w:spacing w:before="{before}" w:after="{after}" w:line="340" w:lineRule="auto"/></w:pPr>'
        f'<w:r><w:rPr><w:rFonts w:ascii="Microsoft YaHei" w:hAnsi="Microsoft YaHei" w:eastAsia="Microsoft YaHei"/>'
        f'{"<w:b/>" if bold else ""}<w:color w:val="{color}"/><w:sz w:val="{size}"/><w:szCs w:val="{size}"/></w:rPr>'
        f'<w:t xml:space="preserve">{escape(text)}</w:t></w:r></w:p>'
    )


def export_all(
    notes_path: Path = build_pptx.NOTES_MD,
    tables_dir: Path = build_pptx.TABLES,
    out_docx: Path = OUT_DOCX,
    out_txt: Path = OUT_TXT,
) -> tuple[Path, Path]:
    raw = Path(notes_path).read_text(encoding="utf-8")
    titles = dict(re.findall(r"^## \[([A-Za-z0-9_]+)\]\s*([^\n]*)$", raw, flags=re.MULTILINE))
    notes = build_pptx.parse_speaker_notes(raw)
    facts = build_pptx.Facts(build_pptx.compute_facts(build_pptx.load_tables(Path(tables_dir))))
    fmt = build_pptx.NotesFormatter(facts)

    blocks, txt_sections, main_chars, app_chars = [], [], 0, 0
    for page, (sid, body) in enumerate(notes, start=1):
        text = fmt.format(body)
        n_chars = len(re.sub(r"\s+", "", text))
        sec = round(n_chars / CHARS_PER_MIN * 60)
        is_main = sid.startswith("S")
        label = f"第 {page} 页" if is_main else f"第 {page} 页（附录 {sid[:3]}）"
        docx_label = f"第 {page} 页" if is_main else sid[:3]
        if is_main:
            main_chars += n_chars
        else:
            app_chars += n_chars

        title = titles.get(sid, "")
        blocks.append(_para(f"{docx_label}　{title}（约 {sec} 秒）", size=26, bold=True, before=260, after=80))
        paras = [line.strip() for line in text.split("\n\n") if line.strip()]
        for p in paras:
            blocks.append(_para(p))

        sep = "=" * 72
        txt_sections.append(
            f"{sep}\n"
            f"【{label}】{title}（约 {n_chars} 字 · 建议时长约 {sec} 秒）\n"
            f"{sep}\n\n"
            + "\n\n".join(paras)
            + "\n"
        )

    n_main = sum(1 for sid, _ in notes if sid.startswith("S"))
    n_app = len(notes) - n_main
    summary_line = (
        f"第九组 · 正文 {n_main} 页约 {main_chars} 字（按每分钟 {CHARS_PER_MIN} 字约 "
        f"{main_chars / CHARS_PER_MIN:.0f} 分钟）；附录 {n_app} 页（A01–A06，约 {app_chars} 字）用于答疑。"
        "全稿自包含，不依赖听众提前阅读论文或仓库，数字与幻灯片同源。"
    )

    # 1) Write Word (.docx)
    head = [
        _para("深度聚类：范式演进、对照实验与方法选择 — 逐页讲稿", size=34, bold=True, before=0, after=120),
        _para(summary_line, size=20, color="6B6B73", before=0, after=240),
    ]
    doc = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main"><w:body>'
        + "".join(head + blocks)
        + '<w:sectPr><w:pgSz w:w="11906" w:h="16838"/><w:pgMar w:top="1134" w:right="1134" w:bottom="1134" '
          'w:left="1134"/></w:sectPr></w:body></w:document>'
    )
    out_docx = Path(out_docx)
    out_docx.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(out_docx, "w", zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("[Content_Types].xml", CONTENT_TYPES)
        zf.writestr("_rels/.rels", RELS)
        zf.writestr("word/document.xml", doc.encode("utf-8"))

    # 2) Write plain-text (.txt)
    txt_header = (
        "深度聚类：范式演进、对照实验与方法选择 —— 逐页口语讲稿（完整版）\n"
        + "-" * 72 + "\n"
        + summary_line + "\n"
        + f"总计：{len(notes)} 页（正文第 1–{n_main} 页 + 附录第 {n_main + 1}–{len(notes)} 页）\n\n"
    )
    out_txt = Path(out_txt)
    out_txt.parent.mkdir(parents=True, exist_ok=True)
    out_txt.write_text(txt_header + "\n".join(txt_sections), encoding="utf-8")

    print(f"Exported {len(notes)} slide notes ({main_chars} main chars) -> {out_docx} & {out_txt}")
    return out_docx, out_txt


def main() -> None:
    export_all()


if __name__ == "__main__":
    main()
