import shutil
from pathlib import Path

root = Path(r"C:\Users\ADS-Research-001\Desktop\LipSign")
sub = root / "submission"
pdf = sub / "Group_5_v2.pdf"
tex = sub / "Group_5_v2.tex"
for dst in [sub / "Group 5.pdf", sub / "Group_5.pdf"]:
    shutil.copy2(pdf, dst)
    print(dst, dst.stat().st_size)
for dst in [sub / "Group 5.tex", sub / "Group_5.tex"]:
    shutil.copy2(tex, dst)
    print(dst, dst.stat().st_size)

desk = Path(r"C:\Users\ADS-Research-001\Desktop")
if desk.exists():
    for name in ["Group 5.pdf", "Group 5.tex"]:
        src = sub / name
        dst = desk / name
        shutil.copy2(src, dst)
        print(dst, dst.stat().st_size)
print("done")
