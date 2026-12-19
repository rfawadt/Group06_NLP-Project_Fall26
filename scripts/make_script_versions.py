"""Build Urdu-in-another-script versions of BMLAMA (ur_deva.tsv, ur_latn.tsv) that keep the row and candidate order.

Every row is split into its parts: the template (prompt with subject -> {S}), the subject, and the candidates.
Each unique part is looked up in a table  outputs/translit_<script>.tsv  (columns: urdu, out, source).
Missing parts are filled from Sangam (deva only) and saved back, so the team can hand-edit the table and re-run.

  python make_script_versions.py DATA_DIR deva     # fills missing entries from Sangam, writes DATA_DIR/ur_deva.tsv
  python make_script_versions.py DATA_DIR latn     # needs every entry in outputs/translit_latn.tsv already
"""
import sys, os, json, time, urllib.request, unicodedata

D, SCRIPT = sys.argv[1], sys.argv[2]
TABLE = os.environ.get("TABLE") or os.path.join(os.path.dirname(__file__), "..", "outputs", f"translit_{SCRIPT}.tsv")
# One Urdu string, two entities: عمان is Oman as a candidate but Amman as the subject of 6 rows (English file decides).
SUBJ_OVERRIDE = {("عمان", "Amman"): {"latn": "Amman", "deva": "अम्मान"}}
URL = "https://sangam.learnpunjabi.org/SindhiTransliteration.asmx/Urdu2Hindi"
STOP = {"deva": "।", "latn": "."}[SCRIPT]


def sangam(text):
    for _ in range(4):
        try:
            req = urllib.request.Request(URL, json.dumps({"input": text}).encode(),
                                         {"Content-Type": "application/json", "User-Agent": "Mozilla/5.0"})  # default urllib UA gets 403
            return json.load(urllib.request.urlopen(req, timeout=20))["d"].strip()
        except Exception:
            time.sleep(2)
    raise RuntimeError(f"Sangam failed on {text!r}")


def load_table():
    t = {}
    if os.path.exists(TABLE):
        with open(TABLE, encoding="utf-8") as f:
            next(f)
            for line in f:
                u, o, src = line.rstrip("\n").split("\t")
                t[u] = (o, src)
    return t


def save_table(t):
    with open(TABLE, "w", encoding="utf-8") as f:
        f.write("urdu\tout\tsource\n")
        for u, (o, src) in sorted(t.items()):
            f.write(f"{u}\t{o}\t{src}\n")


def template_parts(tmpl):
    """Template -> list of literal Urdu pieces (between {S}, <mask> and the final ۔), which Sangam would mangle."""
    body = tmpl[:-1] if tmpl.endswith("۔") else tmpl
    pieces = []
    for chunk in body.replace("{S}", "\0").replace("<mask>", "\0").split("\0"):
        if chunk.strip():
            pieces.append(chunk.strip())
    return pieces


def render_template(tmpl, t):
    body, stop = (tmpl[:-1], STOP) if tmpl.endswith("۔") else (tmpl, "")
    out = body
    for p in sorted(template_parts(tmpl), key=len, reverse=True):
        out = out.replace(p, t[p][0])
    return out + stop


rows = [l.rstrip("\n").split("\t") for l in open(f"{D}/ur.tsv", encoding="utf-8")][1:]
needed = set()
for prompt, gold, cands, subj in rows:
    needed |= set(template_parts(prompt.replace(subj, "{S}"))) | {subj} | set(cands.split(", "))

t = load_table()
missing = sorted(needed - t.keys())
if missing and SCRIPT != "deva":
    sys.exit(f"{len(missing)} strings missing from {TABLE}, e.g. {missing[:5]}")
for i, u in enumerate(missing):
    t[u] = (sangam(u).replace(",", "").replace("  ", " "), "sangam")
    if i % 100 == 0:
        print(f"sangam {i}/{len(missing)}: {u} -> {t[u][0]}", flush=True)
        save_table(t)
save_table(t)

out_rows = []
en_subj = [l.rstrip("\n").split("\t")[3] for l in open(f"{D}/en.tsv", encoding="utf-8")][1:]
for (prompt, gold, cands, subj), es in zip(rows, en_subj):
    tmpl = prompt.replace(subj, "{S}")
    s_out = SUBJ_OVERRIDE.get((subj, es), {}).get(SCRIPT, t[subj][0])
    p = render_template(tmpl, t).replace("{S}", s_out)
    c = [t[x][0] for x in cands.split(", ")]
    g = [t[x][0] for x in gold.split(", ")]
    assert len(set(c)) == len(c), f"two candidates collapse to one string: {cands} -> {c}"
    assert all(", " not in x for x in c), f"a candidate contains the list separator ', ': {c}"
    assert all(x in c for x in g) and "<mask>" in p
    out_rows.append("\t".join([p, ", ".join(g), ", ".join(c), s_out]))
OUTD = os.environ.get("OUTDIR", D)
with open(f"{OUTD}/ur_{SCRIPT}.tsv", "w", encoding="utf-8") as f:
    f.write("Prompt\tAns\tCandidate Ans\tSubject\n")
    # NFC = decomposed nuqta (ja + nukta), as in the BMLAMA Hindi file; precomposed letters tokenize differently
    f.writelines(unicodedata.normalize("NFC", r) + "\n" for r in out_rows)
print(f"wrote {OUTD}/ur_{SCRIPT}.tsv ({len(out_rows)} rows, {len(needed)} unique strings)")
