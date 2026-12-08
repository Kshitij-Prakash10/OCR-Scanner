import sys, time; sys.path.insert(0, "/home/user/OCR-Scanner/src")
from PIL import Image
from ocr_scanner.scanner import Scanner
sc = Scanner(page_scanner=True)
im = Image.open("/home/user/OCR-Scanner/src/ocr_scanner/samples/photo_page.jpg").convert("RGB")
for ang in (0, 90, 180, 270):
    r = sc.run(im.rotate(ang, expand=True))
    print(ang, "input", im.rotate(ang, expand=True).size, "pre", r["preprocessing"]["quarter_turns"], r["preprocessing"].get("flip_check"),
          "source", r["source"], "| corners", r["scanner"]["corners"][:2], "|", r["text"].replace("\n", " | "), flush=True)
