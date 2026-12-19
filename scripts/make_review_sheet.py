"""Build review/Transliteration_review.xlsx from the v2 transliteration tables and change logs, for the team's
native-speaker check. Changed entries come first. CPU only."""
import csv, os
from openpyxl import Workbook
from openpyxl.styles import Font, PatternFill, Alignment
from openpyxl.worksheet.datavalidation import DataValidation
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
rd = lambda f: list(csv.DictReader(open(f"{ROOT}/outputs/{f}", encoding="utf-8"), delimiter="\t"))
wb = Workbook()
info = wb.active; info.title = "How to review"
for line in [
    "Transliteration check: Urdu BMLAMA-53 strings in Devanagari and Roman Urdu (v2, used in the final report)",
    "",
    "Each sheet lists all 849 unique strings (subjects, answer candidates and template pieces).",
    "Rows changed during the v2 review come first (yellow); 'Earlier version' and 'Why it was changed' show what changed.",
    "",
    "Policy the strings follow: write the Urdu words in the target script, changing only the script.",
    "  - Borrowed foreign names: use their usual Latin or Devanagari spelling (Iceland / आइसलैंड).",
    "  - Urdu exonyms are kept (مصر → मिस्र / Misr, not Egypt).",
    "  - Nothing is added or dropped.",
    "",
    "For each row: set 'OK?' to Y or N. If N, write the correct form in 'Correction' and add a short note.",
    "Put your name in 'Reviewer'. Suggested split: one person per sheet, or split each sheet by row ranges.",
    "Priority: the yellow (changed) rows first, then the rest if time allows.",
    "",
    "Send the file back filled in; corrections can then be applied and the affected rows re-scored.",
]:
    info.append([line])
info["A1"].font = Font(bold=True, size=13); info.column_dimensions["A"].width = 120
HEAD = ["#", "Urdu (original)", "Final version", "Changed in review?", "Earlier version", "Why it was changed",
        "OK? (Y/N)", "Correction", "Note", "Reviewer"]
for title, table, changes in [("Devanagari", "translit_deva_v2.tsv", "translit_deva_v2_changes.tsv"),
                              ("Roman Urdu", "translit_latn_v2.tsv", "translit_latn_v2_changes.tsv")]:
    ch = {r["urdu"]: r for r in rd(changes)}
    rows = rd(table)
    rows.sort(key=lambda r: (r["urdu"] not in ch, r["urdu"]))
    ws = wb.create_sheet(title); ws.append(HEAD)
    for c in ws[1]:
        c.font = Font(bold=True, color="FFFFFF"); c.fill = PatternFill("solid", fgColor="2A78D6")
    yellow = PatternFill("solid", fgColor="FFF4C2")
    for i, r in enumerate(rows, 1):
        c = ch.get(r["urdu"])
        ws.append([i, r["urdu"], r["out"], "yes" if c else "", c["old"] if c else "", c["reason"] if c else "", "", "", "", ""])
        if c:
            for cell in ws[ws.max_row][:6]:
                cell.fill = yellow
    for col, w in zip("ABCDEFGHIJ", [6, 34, 34, 10, 30, 34, 10, 30, 30, 14]):
        ws.column_dimensions[col].width = w
    for row in ws.iter_rows(min_row=2, min_col=2, max_col=3):
        for cell in row:
            cell.font = Font(size=13)
    ws["B1"].alignment = Alignment(horizontal="right")
    for cell in ws["B"][1:]:
        cell.alignment = Alignment(horizontal="right")
    dv = DataValidation(type="list", formula1='"Y,N"', allow_blank=True); ws.add_data_validation(dv)
    dv.add(f"G2:G{ws.max_row}")
    ws.freeze_panes = "C2"; ws.auto_filter.ref = ws.dimensions
    print(title, len(rows), "rows,", len(ch), "changed")
wb.save(f"{ROOT}/review/Transliteration_review.xlsx")
