import subprocess
from pathlib import Path

ROOT = Path(r"C:\Users\ADS-Research-001\Desktop\LipSign")

def run(args):
    r = subprocess.run(args, cwd=ROOT, capture_output=True, text=True)
    print(">", " ".join(args))
    print(r.stdout[:3000])
    if r.returncode != 0:
        print("STDERR:", r.stderr[:3000])
    return r

# Stage tracked modifications first
run(["git", "add", "-u"])

# Stage new code/report files by extension and folder, excluding large/data
include_dirs = ["src", "scripts", "data/lexical", "submission/figures"]
for d in include_dirs:
    p = ROOT / d
    if p.exists():
        run(["git", "add", str(p)])

root_files = [
    "pipeline_flow_app.py", "generate_photoreal.py", "generate_photoreal_retrieve.py",
    "inference_app.py", "generate_pipeline.py", "run_complete_models.py",
    "run_generative_clear.py", "run_gloss_keypoints_infer.py", "run_one_person.py",
    "run_photoreal.py", "run_photoreal_match.py", "run_photoreal_proper.py",
    "LipSign_Final_Report.pdf", "LipSign_Final_Report.md", "LipSign_Final_Report.html",
]
for f in root_files:
    if (ROOT / f).exists():
        run(["git", "add", f])

# npu_package: only code/text/json (no onnx/mxq)
for p in (ROOT / "npu_package").rglob("*"):
    if p.is_file() and p.suffix in (".py", ".txt", ".json", ".md") and "_maccel_extract" not in str(p):
        run(["git", "add", str(p.relative_to(ROOT))])

# submission report files (pdf/tex/txt, no node_modules/pptx)
for p in (ROOT / "submission").rglob("*"):
    if p.is_file() and p.suffix in (".pdf", ".tex", ".txt", ".md") and "node_modules" not in str(p):
        run(["git", "add", str(p.relative_to(ROOT))])

# Verify staged sizes
r = run(["git", "diff", "--cached", "--numstat"])
r2 = run(["git", "diff", "--cached", "--name-only"])
print("STAGED FILES:")
print(r2.stdout)
