import sys, glob
from pypdf import PdfReader
for p in sorted(glob.glob(sys.argv[1] if len(sys.argv) > 1 else "*/report/*.pdf")):
    r = PdfReader(p); last = r.pages[-1].extract_text()
    print(p, len(r.pages), "pages; last page starts:", last[:60].replace("\n", " "))
