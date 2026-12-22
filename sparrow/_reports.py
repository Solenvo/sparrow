"""Small offline reports. No remote assets, telemetry or local file references."""
from html import escape
from pathlib import Path
from tempfile import NamedTemporaryFile


def write_report(path, section, title, subtitle, body, *, css="", script=""):
    path = Path(path).expanduser()
    if path.suffix.lower() != ".html":
        raise ValueError("Choose an .html file for the report.")
    path.parent.mkdir(parents=True, exist_ok=True)
    doc = f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; img-src data:; style-src 'unsafe-inline'; script-src 'unsafe-inline'">
<title>{escape(title)} · Sparrow {escape(section)}</title><style>{_BASE}{css}</style></head>
<body><main><header><b>Sparrow</b> <span>{escape(section)}</span></header>
<h1>{escape(title)}</h1><p>{escape(subtitle)}</p>{body}
<footer>Generated locally by Sparrow</footer></main><script>{script}</script></body></html>"""
    with NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False) as tmp:
        temp = Path(tmp.name)
        try:
            tmp.write(doc)
            tmp.close()
            temp.replace(path)
        finally:
            temp.unlink(missing_ok=True)
    return str(path)


_BASE = """
*{box-sizing:border-box}
body{margin:0;color:#14243b;background:#fff;font:15px/1.5 system-ui,sans-serif;
 -webkit-font-smoothing:antialiased;font-variant-numeric:tabular-nums;overflow-wrap:anywhere}
main{width:min(1120px,91%);margin:auto;padding:28px 0}
header,footer,.tools{display:flex;gap:14px;align-items:center;flex-wrap:wrap}
header{border-bottom:1px solid #dfe4ec;padding-bottom:18px}
header b{font-size:21px;letter-spacing:-.05em}
header span,footer,p,small{color:#54637a}
footer{padding:18px 0;border-top:1px solid #dfe4ec;font-size:13px;margin-top:44px}
h1,h2,h3,p{margin:0}h1{font-size:clamp(30px,5vw,46px);line-height:1.13;letter-spacing:-.045em;margin:36px 0 10px}
h1+p{max-width:none;text-wrap:pretty}h2{font-size:23px;line-height:1.2;letter-spacing:-.035em;margin:36px 0 12px}
h3{font-size:16px;margin:12px 0 4px}p{max-width:82ch}
.scroll{overflow:auto;margin:14px 0}table{width:100%;border-collapse:collapse;white-space:nowrap}
th,td{text-align:right;padding:11px 14px;border-bottom:1px solid #e5e9f0}
th{background:#f4f6fa;font-size:13px;font-weight:600;color:#495970}
th:first-child,td:first-child{text-align:left}
tbody tr:hover{background:#f7f9fc}
a{color:#244fae}label{cursor:pointer}
select,button{background:#fff;font:inherit;color:inherit;cursor:pointer;border:1px solid #ccd4df;
 border-radius:7px;min-height:44px;padding:7px 12px}
select:hover,button:hover{border-color:#7487a2}
:focus-visible{outline:3px solid #3465c9;outline-offset:3px}
pre{overflow:auto;border-radius:8px;padding:20px;background:#152139;color:white;font-size:14px;line-height:1.65}
.note{margin:24px 0;color:#465469}
[hidden]{display:none!important}
@media(max-width:600px){body{font-size:14px}th,td{padding:10px}main{padding-top:17px}.tools{gap:8px}}
"""
