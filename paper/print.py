"""Render the paper. Requires markdown-it-py, Node, Playwright and Chromium."""
from pathlib import Path
import subprocess
from markdown_it import MarkdownIt

ROOT = Path(__file__).resolve().parents[1]
md = MarkdownIt().enable('table')
source = (ROOT/'paper/TRACE_OPT.md').read_text(encoding='utf-8')
pages = source.split('<!-- page -->')
labels = ['Overview','Cache transport','Sparse retrieval','Validation','Model capacity','Discussion']
assert len(pages)==len(labels)
style = """
@page{size:A4;margin:0}
*{box-sizing:border-box}
html,body{padding:0;margin:0;color:#193241;font:15px/1.46 Arial,sans-serif}
section{position:relative;width:210mm;height:297mm;padding:14mm 17mm 13mm;break-after:page}
section:last-child{break-after:auto}
header,footer{display:flex;justify-content:space-between;align-items:center;font:700 11px/1.2 Consolas,monospace;letter-spacing:1.35px;text-transform:uppercase}
header{padding-bottom:11px;border-bottom:2px solid #008277;margin-bottom:26px}
footer{position:absolute;bottom:12mm;left:17mm;right:17mm;border-top:1px solid #95c7c3;padding-top:10px;color:#40626d}
header b, a, h3{color:#006e68}
h1,h2,h3{margin:0;line-height:1.13}
h1{font-size:44px;letter-spacing:-1.6px;max-width:615px}
h2{font-size:30px;letter-spacing:-.85px;margin-bottom:22px}
h3{font-size:19px;letter-spacing:-.35px;margin:22px 0 9px}
p{margin:11px 0}
article>:last-child{margin-bottom:0}
table{border-collapse:collapse;width:100%;font:14px/1.24 Arial;font-variant-numeric:tabular-nums;margin:17px 0}
th,td{padding:7px 9px;text-align:right}
th{color:white;background:#1a3c50;font-size:13px}
td{border-bottom:1px solid #cee0e2}
tr:nth-child(even){background:#eff6f6}
blockquote{background:#e6f5f1;border-left:4px solid #008277;margin:17px 0;padding:12px 16px}
blockquote p{margin:0}
code{font:14px Consolas,monospace}
ul{padding-left:1.2em} li{margin:8px 0}
section:first-child article,section:nth-child(4) article,section:nth-child(5) article{font-size:14.4px;line-height:1.41}
section:first-child h1{font-size:40px}
section:nth-child(2) article{font-size:14.6px}
section:nth-child(2) th,section:nth-child(2) td{padding:5px 8px}
section:nth-child(3) article{font-size:14.65px}
section:nth-child(3) th,section:nth-child(3) td{padding:6px 8px}
"""
html = ['<!doctype html><html lang="en"><meta charset="utf-8"><title>TRACE_OPT | How much context fits on a GTX 1660?</title><style>'+style+'</style><body>']
for i, page in enumerate(pages,1):
    html.append(f'<section><header><b>TRACE_OPT &nbsp; / &nbsp; Research</b><span>{labels[i-1]}</span></header><article>')
    html.append(md.render(page))
    html.append(f'</article><footer><span>GTX 1660 &nbsp; / &nbsp; Systems study</span><span>28 DEC 2026 &nbsp; &nbsp; {i:02d} / {len(pages):02d}</span></footer></section>')
subprocess.run(['node','paper/print.cjs'],input=(''.join(html)+'</body></html>').encode(),cwd=ROOT,check=True)
