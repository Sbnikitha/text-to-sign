import shutil
from pathlib import Path

root = Path(r"C:\Users\ADS-Research-001\Desktop\LipSign")
sub = root / "submission"
pdf = sub / "Group_2_v2.pdf"
tex = sub / "Group_2_v2.tex"
for dst in [sub / "Group 2.pdf", sub / "Group_2.pdf"]:
    shutil.copy2(pdf, dst)
    print(dst, dst.stat().st_size)
for dst in [sub / "Group 2.tex", sub / "Group_2.tex"]:
    shutil.copy2(tex, dst)
    print(dst, dst.stat().st_size)

desk = Path(r"C:\Users\ADS-Research-001\Desktop")
if desk.exists():
    for name in ["Group 2.pdf", "Group 2.tex"]:
        src = sub / name
        dst = desk / name
        shutil.copy2(src, dst)
        print(dst, dst.stat().st_size)
print("done")
