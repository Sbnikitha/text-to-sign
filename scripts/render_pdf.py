import sys
import fitz
doc = fitz.open(sys.argv[1])
for i, page in enumerate(doc):
    pix = page.get_pixmap(dpi=130)
    out = f"outputs/report_page{i+1}.png"
    pix.save(out)
    print(out, pix.w, pix.h)
print("pages", len(doc))
