import sys

from pypdf import PdfReader


reader = PdfReader(sys.argv[1])
print(f"PAGES {len(reader.pages)}")
for index, page in enumerate(reader.pages, start=1):
    print(f"\n===== PAGE {index} =====\n")
    print(page.extract_text() or "")
