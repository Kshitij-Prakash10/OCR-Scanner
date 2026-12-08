import sys, time; sys.path.insert(0, "/home/user/OCR-Scanner/src")
from ocr_scanner import common as c
for tok in ["1." * 20000 + "x", "l" * 40000 + "!", "O,"*20000 + "mgx", "S"*40000 + "unitsx", ("Il " * 20000)]:
    t = time.time()
    c.line_confirm_numbers({"text": tok, "script": "handwritten", "handwriting_text": tok}, flag_misread_digits=True)
    print(len(tok), f"{time.time()-t:.3f}s")
