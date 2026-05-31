from __future__ import annotations

import argparse
import zipfile
from pathlib import Path
from xml.etree import ElementTree as ET


NS = {
    "w": "http://schemas.openxmlformats.org/wordprocessingml/2006/main",
}


def _text_from_run_container(node: ET.Element) -> str:
    parts: list[str] = []
    for elem in node.iter():
        tag = elem.tag
        if tag == f"{{{NS['w']}}}t" and elem.text:
            parts.append(elem.text)
        elif tag == f"{{{NS['w']}}}tab":
            parts.append("\t")
        elif tag == f"{{{NS['w']}}}br":
            parts.append("\n")
    return "".join(parts)


def _paragraph_style(p: ET.Element) -> str:
    p_style = p.find("w:pPr/w:pStyle", NS)
    if p_style is None:
        return ""
    return p_style.attrib.get(f"{{{NS['w']}}}val", "")


def _paragraph_text(p: ET.Element) -> str:
    return _text_from_run_container(p).strip()


def extract_docx(path: Path) -> str:
    lines: list[str] = []
    with zipfile.ZipFile(path) as zf:
        xml = zf.read("word/document.xml")
    root = ET.fromstring(xml)
    body = root.find("w:body", NS)
    if body is None:
        return ""

    para_no = 0
    table_no = 0
    for child in body:
        if child.tag == f"{{{NS['w']}}}p":
            text = _paragraph_text(child)
            if text:
                para_no += 1
                style = _paragraph_style(child)
                prefix = f"[P{para_no:04d}]"
                if style:
                    prefix += f"[{style}]"
                lines.append(f"{prefix} {text}")
        elif child.tag == f"{{{NS['w']}}}tbl":
            table_no += 1
            lines.append(f"[TABLE {table_no:02d} BEGIN]")
            for row in child.findall("w:tr", NS):
                cells = []
                for cell in row.findall("w:tc", NS):
                    ps = [
                        _paragraph_text(p)
                        for p in cell.findall(".//w:p", NS)
                        if _paragraph_text(p)
                    ]
                    cells.append(" / ".join(ps))
                lines.append(" | ".join(cells))
            lines.append(f"[TABLE {table_no:02d} END]")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("docx", type=Path)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    text = extract_docx(args.docx)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text, encoding="utf-8")
    else:
        print(text)


if __name__ == "__main__":
    main()
