#!/usr/bin/env python3
"""Render a Markdown academic paper or technical doc with MathJax 3 + Mermaid SVG + GFM Footnotes to PDF via headless Chrome/Chromium.

Usage:
    python3 docs/render_paper_pdf.py docs/es/paper-detector-epistemico-sueno-codi.md
    python3 docs/render_paper_pdf.py docs/es/historia-matematica-codi.md docs/es/historia-matematica-codi.pdf
    python3 docs/render_paper_pdf.py input.md output.pdf --lang en --budget-ms 20000
"""
from __future__ import annotations

import argparse
import json
import re
import shutil
import subprocess
import sys
from pathlib import Path


def find_chrome(explicit: str | None) -> str:
    if explicit:
        return explicit
    for cand in (
        "google-chrome",
        "google-chrome-stable",
        "chromium",
        "chromium-browser",
        "/usr/bin/google-chrome",
        "/usr/bin/chromium",
        "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
    ):
        found = shutil.which(cand) or (cand if Path(cand).is_file() else None)
        if found:
            return found
    raise SystemExit(
        "Error: could not find Google Chrome or Chromium. Pass --chrome /path/to/chrome."
    )


def preprocess_footnotes(md_text: str) -> str:
    """Convert GFM footnote definitions `[^N]: ...` and inline refs `[^N]` to clean HTML."""
    fn_def_re = re.compile(r"^\[\^(\d+)\]:\s*(.+)$", re.M)
    lines_out: list[str] = []
    in_fn_list = False
    for line in md_text.splitlines():
        m = fn_def_re.match(line)
        if m:
            num, body = m.group(1), m.group(2)
            if not in_fn_list:
                lines_out.append('<div class="footnotes-block">')
                in_fn_list = True
            lines_out.append(f'<p class="fn-item"><sup class="fn-num">{num}</sup> {body}</p>')
        else:
            if in_fn_list and line.strip() == "":
                continue
            if in_fn_list:
                lines_out.append("</div>")
                in_fn_list = False
            lines_out.append(line)
    if in_fn_list:
        lines_out.append("</div>")
    md_processed = "\n".join(lines_out)
    return re.sub(r"\[\^(\d+)\]", r'<sup class="fn-ref">\1</sup>', md_processed)


def build_html(md_text: str, default_title: str, lang: str = "es") -> str:
    md_processed = preprocess_footnotes(md_text)
    h1_match = re.search(r"^#\s+(.+)$", md_text, re.M)
    doc_title = (
        (h1_match.group(1).strip() if h1_match else default_title)
        .replace("<", "&lt;")
        .replace(">", "&gt;")
    )
    page_footer = (
        '"Page " counter(page) " of " counter(pages)'
        if lang.lower().startswith("en")
        else '"Página " counter(page) " de " counter(pages)'
    )
    return f"""<!DOCTYPE html>
<html lang="{lang}">
<head>
<meta charset="utf-8" />
<title>{doc_title}</title>
<style>
  @page {{
    size: A4;
    margin: 18mm 17mm 19mm 17mm;
    @bottom-center {{
      content: {page_footer};
      font-family: "Liberation Serif", Georgia, serif;
      font-size: 9pt;
      color: #64748b;
    }}
  }}
  * {{ box-sizing: border-box; }}
  body {{
    font-family: "Liberation Serif", "DejaVu Serif", Georgia, "Times New Roman", serif;
    font-size: 10.3pt;
    line-height: 1.50;
    color: #0f172a;
    margin: 0;
    padding: 0;
    text-align: justify;
    hyphens: auto;
  }}
  h1 {{
    font-size: 18pt;
    line-height: 1.22;
    text-align: center;
    color: #0f172a;
    margin: 0 0 10px 0;
    padding-bottom: 10px;
    border-bottom: 2px solid #1e293b;
  }}
  h1 + p {{
    text-align: center;
    font-size: 9.3pt;
    color: #334155;
    margin: 6px 0 14px 0;
  }}
  h2 {{
    font-size: 12.8pt;
    color: #0f172a;
    margin: 18px 0 8px 0;
    padding-bottom: 3px;
    border-bottom: 1px solid #cbd5e1;
    page-break-after: avoid;
    break-after: avoid;
    text-align: left;
  }}
  h3 {{
    font-size: 11pt;
    color: #1e293b;
    margin: 13px 0 6px 0;
    page-break-after: avoid;
    break-after: avoid;
    text-align: left;
  }}
  h4 {{
    font-size: 10.3pt;
    color: #1e3a8a;
    background: #eff6ff;
    border-left: 3.5px solid #2563eb;
    padding: 6px 10px;
    margin: 13px 0 6px 0;
    page-break-after: avoid;
    break-after: avoid;
    text-align: left;
  }}
  p {{ margin: 0 0 8px 0; }}
  ul, ol {{ margin: 4px 0 10px 0; padding-left: 20px; }}
  li {{ margin-bottom: 4px; }}
  hr {{ border: none; border-top: 1px solid #e2e8f0; margin: 14px 0; }}
  blockquote {{
    margin: 10px 0;
    padding: 9px 14px;
    background: #f8fafc;
    border-left: 3.5px solid #475569;
    color: #1e293b;
    font-size: 9.8pt;
    break-inside: avoid;
  }}
  code {{
    font-family: "DejaVu Sans Mono", "Liberation Mono", monospace;
    font-size: 8.5pt;
    background: #f1f5f9;
    padding: 1px 4px;
    border-radius: 3px;
    color: #0f172a;
  }}
  pre {{
    background: #f8fafc;
    border: 1px solid #cbd5e1;
    border-radius: 5px;
    padding: 9px 11px;
    margin: 9px 0 12px 0;
    overflow-x: hidden;
    white-space: pre-wrap;
    word-break: break-word;
    text-align: left;
    break-inside: avoid;
  }}
  pre code {{
    background: transparent;
    padding: 0;
    font-size: 8.1pt;
    line-height: 1.42;
  }}
  sup.fn-ref {{
    font-size: 7.5pt;
    color: #1d4ed8;
    font-weight: 600;
    margin-left: 1px;
  }}
  .footnotes-block {{
    font-size: 8.8pt;
    line-height: 1.42;
    color: #334155;
    border-top: 1px solid #cbd5e1;
    padding-top: 8px;
  }}
  .fn-item {{
    margin: 0 0 6px 0;
    padding-left: 18px;
    text-indent: -18px;
  }}
  sup.fn-num {{
    font-size: 7.5pt;
    color: #1d4ed8;
    font-weight: 700;
    margin-right: 4px;
  }}
  table {{
    width: 100%;
    border-collapse: collapse;
    margin: 10px 0 14px 0;
    font-size: 8.5pt;
    line-height: 1.36;
    text-align: left;
    break-inside: avoid;
  }}
  th {{
    background: #1e293b;
    color: #ffffff;
    font-weight: 600;
    padding: 5.5px 6.5px;
    border: 1px solid #1e293b;
  }}
  td {{
    padding: 5px 6.5px;
    border: 1px solid #cbd5e1;
    vertical-align: top;
  }}
  tr:nth-child(even) td {{
    background: #f8fafc;
  }}
  .math-block {{
    margin: 9px 0;
    text-align: center;
    overflow-x: visible;
    break-inside: avoid;
  }}
  .mermaid-wrap {{
    margin: 12px 0;
    padding: 10px;
    border: 1px solid #e2e8f0;
    border-radius: 6px;
    background: #ffffff;
    text-align: center;
    break-inside: avoid;
  }}
  .mermaid-wrap svg {{
    max-width: 100% !important;
    height: auto !important;
  }}
  mjx-container {{
    font-size: 100% !important;
  }}
</style>
<script>
  window.MathJax = {{
    tex: {{
      inlineMath: [['$', '$']],
      displayMath: [['$$', '$$']],
      processEscapes: true
    }},
    svg: {{ fontCache: 'global' }},
    startup: {{ typeset: false }}
  }};
</script>
<script src="https://cdn.jsdelivr.net/npm/marked@12.0.2/marked.min.js"></script>
<script src="https://cdn.jsdelivr.net/npm/mathjax@3/es5/tex-svg.js"></script>
<script src="https://cdn.jsdelivr.net/npm/mermaid@10.9.1/dist/mermaid.min.js"></script>
</head>
<body>
<div id="content"></div>
<script>
  const rawMd = {json.dumps(md_processed)};

  const mathBlocks = [];
  const mathInlines = [];
  const mermaidBlocks = [];

  let safeMd = rawMd.replace(/```mermaid\\n([\\s\\S]*?)```/g, (_, code) => {{
    const idx = mermaidBlocks.length;
    mermaidBlocks.push(code.trim());
    return `\\n\\n<div class="mermaid-wrap"><div class="mermaid" id="mmd-${{idx}}"></div></div>\\n\\n`;
  }});

  function escHtml(s) {{
    return s.replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;');
  }}

  const codeBlocks = [];
  safeMd = safeMd.replace(/```[\\s\\S]*?```/g, (m) => {{
    const idx = codeBlocks.length;
    codeBlocks.push(m);
    return `CODEBLOCKX${{idx}}X`;
  }});

  safeMd = safeMd.replace(/([ \\t]*)\\$\\$([\\s\\S]*?)\\$\\$/g, (_, indent, eq) => {{
    const idx = mathBlocks.length;
    mathBlocks.push(eq.trim());
    if (indent && indent.length > 0) {{
      return `${{indent}}MATHBLOCKX${{idx}}X`;
    }}
    return `\\n\\nMATHBLOCKX${{idx}}X\\n\\n`;
  }});

  const codeSpans = [];
  safeMd = safeMd.replace(/`([^`\\n]+)`/g, (m) => {{
    const idx = codeSpans.length;
    codeSpans.push(m);
    return `CODESPANX${{idx}}X`;
  }});

  safeMd = safeMd.replace(/\\$([^$\\n]+?)\\$/g, (_, eq) => {{
    const idx = mathInlines.length;
    mathInlines.push(eq);
    return `MATHINLINEX${{idx}}X`;
  }});

  // Prevent GFM single-tilde (~60 ... ~0.08) from triggering accidental <del> strikethrough; keep ~~strike~~ intact.
  safeMd = safeMd.replace(/(?<!~)~(?!~)/g, '&#126;');

  safeMd = safeMd.replace(/CODESPANX(\\d+)X/g, (_, i) => codeSpans[Number(i)]);
  safeMd = safeMd.replace(/CODEBLOCKX(\\d+)X/g, (_, i) => codeBlocks[Number(i)]);

  marked.setOptions({{ gfm: true, breaks: false }});
  let rendered = marked.parse(safeMd);

  // Also parse inline markdown (bold/italic/code) inside footnote HTML paragraphs
  rendered = rendered.replace(/<p class="fn-item">([\\s\\S]*?)<\\/p>/g, (_, inner) => {{
    return `<p class="fn-item">${{marked.parseInline(inner)}}</p>`;
  }});

  rendered = rendered.replace(/MATHBLOCKX(\\d+)X/g, (_, i) => {{
    return `<div class="math-block">$$${{escHtml(mathBlocks[Number(i)])}}$$</div>`;
  }});
  rendered = rendered.replace(/MATHINLINEX(\\d+)X/g, (_, i) => {{
    return `$${{escHtml(mathInlines[Number(i)])}}$`;
  }});

  document.getElementById('content').innerHTML = rendered;

  async function finalize() {{
    mermaid.initialize({{
      startOnLoad: false,
      theme: 'neutral',
      flowchart: {{ useMaxWidth: true, htmlLabels: true, curve: 'basis' }},
      themeVariables: {{ fontSize: '12px', fontFamily: 'Liberation Sans, Arial, sans-serif' }}
    }});
    for (let i = 0; i < mermaidBlocks.length; i++) {{
      try {{
        const {{ svg }} = await mermaid.render(`mmd-svg-${{i}}`, mermaidBlocks[i]);
        document.getElementById(`mmd-${{i}}`).innerHTML = svg;
      }} catch (e) {{
        document.getElementById(`mmd-${{i}}`).innerText = mermaidBlocks[i];
      }}
    }}
    if (window.MathJax && window.MathJax.typesetPromise) {{
      await window.MathJax.typesetPromise();
    }}
    document.body.setAttribute('data-render-done', '1');
  }}
  finalize();
</script>
</body>
</html>
"""


def main() -> int:
    ap = argparse.ArgumentParser(
        description="Render a Markdown paper/doc (MathJax 3 + Mermaid SVG + GFM footnotes) to A4 PDF via headless Chrome."
    )
    ap.add_argument("input_md", help="Source Markdown file (.md)")
    ap.add_argument(
        "output_pdf",
        nargs="?",
        default=None,
        help="Destination PDF path (default: same path as input_md with .pdf extension)",
    )
    ap.add_argument("--lang", default="es", help="Document language for HTML/footer (es or en, default: es)")
    ap.add_argument("--chrome", default=None, help="Explicit Chrome/Chromium binary path")
    ap.add_argument(
        "--budget-ms",
        type=int,
        default=15000,
        help="Chrome --virtual-time-budget in ms for MathJax/Mermaid typesetting (default: 15000)",
    )
    ap.add_argument("--keep-html", action="store_true", help="Keep intermediate .render.html for debugging")
    args = ap.parse_args()

    md_path = Path(args.input_md).resolve()
    if not md_path.is_file():
        raise SystemExit(f"Error: Markdown file not found: {md_path}")
    pdf_path = Path(args.output_pdf).resolve() if args.output_pdf else md_path.with_suffix(".pdf")
    html_path = pdf_path.with_suffix(".render.html")

    chrome_bin = find_chrome(args.chrome)
    md_text = md_path.read_text(encoding="utf-8")
    html = build_html(md_text, default_title=md_path.stem, lang=args.lang)
    html_path.write_text(html, encoding="utf-8")

    cmd = [
        chrome_bin,
        "--headless=new",
        "--disable-gpu",
        "--no-sandbox",
        f"--virtual-time-budget={args.budget_ms}",
        "--no-pdf-header-footer",
        f"--print-to-pdf={pdf_path}",
        f"file://{html_path}",
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if not args.keep_html:
        html_path.unlink(missing_ok=True)
    if proc.returncode != 0 or not pdf_path.is_file():
        sys.stderr.write(proc.stderr or proc.stdout)
        return proc.returncode or 1
    print(f"OK PDF written: {pdf_path} ({pdf_path.stat().st_size / 1024:.1f} KB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
