import sys
try:
    import fitz
    print("pages", len(fitz.open(sys.argv[1])))
except Exception as e:
    print("err", e)
    import PyPDF2
    print("pages", len(PyPDF2.PdfReader(sys.argv[1]).pages))
