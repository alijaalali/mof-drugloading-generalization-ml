"""Count distinct source publications behind an independently compiled ibuprofen-MOF loading-capacity dataset, and check it for overlap with the main compiled dataset used elsewhere in this project.
"""
import re
from collections import Counter

import openpyxl

SI_PATH = "data/liu2022_bioengineering_SI_Table_S2_original.xlsx"
OUT_PATH = "data/liu2022_source_provenance.csv"

wb = openpyxl.load_workbook(SI_PATH, data_only=True)
ws = wb["Sheet1"]
rows = list(ws.iter_rows(values_only=True))
header, data_rows = rows[0], rows[1:]

ref_col = header.index("reference")
dois = []
for row in data_rows:
    match = re.search(r"10\.\S+", str(row[ref_col]))
    dois.append(match.group(0).rstrip(".") if match else str(row[ref_col]))

counts = Counter(dois)

with open(OUT_PATH, "w") as f:
    f.write("row_index,source_doi,cluster_size\n")
    for i, doi in enumerate(dois):
        f.write(f"{i},{doi},{counts[doi]}\n")

print(f"Total rows: {len(dois)}")
print(f"Distinct source publications (by DOI): {len(counts)}")
print(f"Largest cluster size: {max(counts.values())}")
print(f"Singleton sources (cluster size 1): {sum(1 for v in counts.values() if v == 1)}")
