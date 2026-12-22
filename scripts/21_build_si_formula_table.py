"""Build the formula-table rows for the supporting documentation from the formula catalog.
"""
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import importlib
catalog = importlib.import_module("13_formula_table_catalog")

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "35th - MOFDrugLoading-GeneralizationAudit-ML-project", "si_formula_rows.tex")


def escape(s):
    s = s.replace("_", "\\_").replace("%", "\\%").replace("&", "\\&")
    s = s.replace("^2", "\\textsuperscript{2}").replace("^", "\\textasciicircum{}")
    s = s.replace("#", "\\#")
    return s


def tex_eq(eq):
    return f"${eq}$"


lines = []
for row in catalog.FORMULA_TABLE:
    name = escape(row["name"])
    eq = tex_eq(row["equation"])
    terms = escape(row["terms"])
    lines.append(f"{name} & {eq} & {terms} \\\\")
    lines.append(r"\addlinespace")

with open(OUT, "w") as f:
    f.write("\n".join(lines))

print(f"Wrote {len(catalog.FORMULA_TABLE)} rows -> {OUT}")
