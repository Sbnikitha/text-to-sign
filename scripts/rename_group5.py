import shutil
from pathlib import Path

root = Path(r"C:\Users\ADS-Research-001\Desktop\LipSign")
sub = root / "submission"

# 1) edit text in tex files: Group 2 -> Group 5
for name in ["Group 2.tex", "Group_2.tex", "Group_2_v2.tex"]:
    p = sub / name
    if p.exists():
        t = p.read_text(encoding="utf-8", errors="ignore")
        t2 = t.replace("Group 2", "Group 5")
        if t != t2:
            p.write_text(t2, encoding="utf-8")
            print(f"edited {name}")

# 2) edit scripts referencing Group_2 / Group 2
for rel in ["scripts/finalize_report.py", "scripts/build_ieee_docx.py"]:
    p = root / rel
    if p.exists():
        t = p.read_text(encoding="utf-8", errors="ignore")
        t2 = t.replace("Group_2", "Group_5").replace("Group 2", "Group 5")
        if t != t2:
            p.write_text(t2, encoding="utf-8")
            print(f"edited {rel}")

# 3) rename files on disk
renames = [
    ("Group 2.tex", "Group 5.tex"),
    ("Group_2.tex", "Group_5.tex"),
    ("Group_2_v2.tex", "Group_5_v2.tex"),
    ("Group 2.pdf", "Group 5.pdf"),
    ("Group_2.pdf", "Group_5.pdf"),
    ("Group_2_v2.pdf", "Group_5_v2.pdf"),
    ("Group 2.docx", "Group 5.docx"),
]
for old, new in renames:
    o, n = sub / old, sub / new
    if o.exists():
        if n.exists():
            n.unlink()
        o.rename(n)
        print(f"renamed {old} -> {new}")

# 4) clean old aux/log (untracked build artifacts)
for name in ["Group_2.aux", "Group_2.log", "Group_2_v2.aux", "Group_2_v2.log"]:
    p = sub / name
    if p.exists():
        p.unlink()
        print(f"removed {name}")

# 5) also copy to Desktop if old copies exist there
desk = Path(r"C:\Users\ADS-Research-001\Desktop")
for old, new in [("Group 2.pdf", "Group 5.pdf"), ("Group 2.tex", "Group 5.tex")]:
    o, n = desk / old, desk / new
    if o.exists():
        if n.exists():
            n.unlink()
        shutil.copy2(o, n)
        o.unlink()
        print(f"desktop {old} -> {new}")

print("done")
