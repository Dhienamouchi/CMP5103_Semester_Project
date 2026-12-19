"""Render docs/REPORT_FINAL.md to docs/REPORT_FINAL.pdf with headless Edge (or Chrome). Offline.

    python scripts/make_pdf.py

shortcut: converts only the Markdown this report uses (headings, paragraphs, pipe tables, flat
lists, fenced code, images, bold, italic, code, links); use pandoc if the report outgrows that."""
import os
import re
import shutil
import subprocess
import sys
import tempfile
from html import escape
from pathlib import Path

SOURCE = Path("docs/REPORT_FINAL.md")
CSS = """@page{size:A4;margin:18mm 16mm}
body{font-family:Calibri,Arial,sans-serif;font-size:10.5pt;line-height:1.4;color:#111}
h1{font-size:18pt;margin:0 0 6pt}h2{font-size:14pt;border-bottom:1px solid #999;margin:16pt 0 6pt}
h3{font-size:11.5pt;margin:12pt 0 4pt}h2,h3{break-after:avoid}
table{border-collapse:collapse;width:100%;font-size:8.5pt;margin:6pt 0}
th,td{border:1px solid #999;padding:2pt 3pt;text-align:left;vertical-align:top;overflow-wrap:break-word}
td code{overflow-wrap:break-word}
th{background:#eee}table.short{break-inside:avoid}p:has(+ table.short){break-after:avoid}tr,figure{break-inside:avoid}
figure{margin:8pt 0;text-align:center}figure img{max-width:100%}figcaption{font-size:9pt;color:#333}
pre{background:#f4f4f4;padding:6pt;font-size:8.5pt;white-space:pre-wrap;break-inside:avoid}
code{font-family:Consolas,monospace;font-size:.92em;overflow-wrap:anywhere}a{color:#0645ad;overflow-wrap:anywhere}
.refs p{padding-left:24pt;text-indent:-24pt}"""


def inline(text: str) -> str:
    codes: list[str] = []

    def keep(m):
        codes.append(f"<code>{escape(m.group(1))}</code>")
        return f"\0{len(codes) - 1}\0"

    text = re.sub(r"(?<!`)``(?!`)", "", text)  # an empty answer in the generated tables
    text = escape(re.sub(r"`([^`]+)`", keep, text), quote=False)
    text = re.sub(r"\[([^\]]+)\]\(([^)]+)\)", r'<a href="\2">\1</a>', text)
    text = re.sub(r'(?<![">])(https?://[^\s<)]+[^\s<).,])', r'<a href="\1">\1</a>', text)
    text = re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", text)
    text = re.sub(r"(?<![\w*])\*(?!\s)([^*]+?)(?<!\s)\*(?![\w*])", r"<i>\1</i>", text)
    return re.sub("\0(\\d+)\0", lambda m: codes[int(m.group(1))], text)


def cells(line: str) -> list[str]:
    return [c.strip().replace("\\|", "|") for c in re.split(r"(?<!\\)\|", line.strip())[1:-1]]


def to_html(md: str) -> str:
    md = re.sub(r"<!--.*?-->", "", md, flags=re.S)
    lines, out, i = md.split("\n"), [], 0
    start = re.compile(r"(#{1,3} |\||[-] |\d+\. |```|!\[|:::)")
    while i < len(lines):
        line = lines[i]
        if not line.strip():
            i += 1
        elif line.startswith("```"):
            end = next(j for j in range(i + 1, len(lines)) if lines[j].startswith("```"))
            out.append(f"<pre>{escape(chr(10).join(lines[i + 1:end]))}</pre>")
            i = end + 1
        elif line.startswith(":::"):  # ':::refs' opens a hanging-indent block, ':::' closes it
            out.append('<div class="refs">' if line != ":::" else "</div>")
            i += 1
        elif m := re.match(r"(#{1,3}) (.*)", line):
            out.append(f"<h{len(m[1])}>{inline(m[2])}</h{len(m[1])}>")
            i += 1
        elif m := re.match(r"!\[(.*)\]\((.*)\)$", line):
            out.append(f'<figure><img src="{m[2]}" alt=""><figcaption>{inline(m[1])}</figcaption></figure>')
            i += 1
        elif line.startswith("|"):
            end = i
            while end < len(lines) and lines[end].startswith("|"):
                end += 1
            head, rows = cells(lines[i]), [cells(r) for r in lines[i + 2:end]]
            out.append(("<table class='short'>" if len(rows) <= 12 else "<table>") + "<thead><tr>" + "".join(f"<th>{inline(c)}</th>" for c in head) + "</tr></thead>"
                       + "".join("<tr>" + "".join(f"<td>{inline(c)}</td>" for c in r) + "</tr>" for r in rows)
                       + "</table>")
            i = end
        elif m := re.match(r"(-|\d+\.) ", line):
            tag, marker = ("ul", r"- ") if m[1] == "-" else ("ol", r"\d+\. ")
            items = []
            while i < len(lines) and (re.match(marker, lines[i]) or (items and lines[i].startswith("  "))):
                if re.match(marker, lines[i]):
                    items.append(re.sub("^" + marker, "", lines[i]))
                else:
                    items[-1] += " " + lines[i].strip()
                i += 1
            out.append(f"<{tag}>" + "".join(f"<li>{inline(t)}</li>" for t in items) + f"</{tag}>")
        else:
            para = [line]
            i += 1
            while i < len(lines) and lines[i].strip() and not start.match(lines[i]):
                para.append(lines[i])
                i += 1
            out.append(f"<p>{inline(' '.join(para))}</p>")
    return f'<!doctype html><meta charset="utf-8"><title>Tree of Thoughts on the Game of 24</title><style>{CSS}</style>{"".join(out)}'


def browser() -> str:
    roots = [os.environ.get(v, "") for v in ("ProgramFiles(x86)", "ProgramFiles", "LOCALAPPDATA")]
    for root in roots:
        for rel in ("Microsoft/Edge/Application/msedge.exe", "Google/Chrome/Application/chrome.exe"):
            if root and (path := Path(root) / rel).exists():
                return str(path)
    found = shutil.which("chromium") or shutil.which("google-chrome")
    if not found:
        sys.exit("Edge or Chrome is needed to print the PDF")
    return found


def main() -> None:
    page = SOURCE.with_suffix(".tmp.html").resolve()  # beside the source, so figure paths resolve
    pdf = SOURCE.with_suffix(".pdf").resolve()
    page.write_text(to_html(SOURCE.read_text(encoding="utf-8")), encoding="utf-8")
    pdf.unlink(missing_ok=True)
    try:
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as profile:
            subprocess.run([browser(), "--headless", "--disable-gpu", f"--user-data-dir={profile}",
                            "--no-pdf-header-footer", f"--print-to-pdf={pdf}", page.as_uri()],
                           check=True, capture_output=True, timeout=120)
    finally:
        page.unlink()
    if not pdf.exists():
        sys.exit("the browser did not write the PDF")
    print(f"wrote {pdf.name} ({pdf.stat().st_size // 1024} KiB)")


if __name__ == "__main__":
    main()
