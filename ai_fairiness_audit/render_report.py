"""Render the Jinja2 bias-audit template to a standalone HTML file (and optionally PDF).

Usage:
    pip install jinja2
    python render_report.py                       # uses sample_data.json -> report.html
    python render_report.py my_data.json out.html
Then open the .html in Chrome / Edge / Firefox, and use Print > Save as PDF.
"""
import json, sys
from pathlib import Path
from jinja2 import Environment, FileSystemLoader, select_autoescape

data_file = sys.argv[1] if len(sys.argv) > 1 else "sample_data.json"
out_file = sys.argv[2] if len(sys.argv) > 2 else "report.html"

env = Environment(loader=FileSystemLoader(Path(__file__).parent), autoescape=select_autoescape(["html", "j2"]))
context = json.loads(Path(data_file).read_text(encoding="utf-8"))
Path(out_file).write_text(env.get_template("bias_audit_model_card.html.j2").render(**context), encoding="utf-8")
print(f"Wrote {out_file}")
