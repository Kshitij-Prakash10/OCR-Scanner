import sys; sys.path.insert(0, "/home/user/OCR-Scanner/src")
from ocr_scanner import common as c
print("micro chars in _UNIT_WORDS:", [hex(ord(w[0])) for w in c._UNIT_WORDS if not w.isascii()])
cases = ["Vitamin D μg daily", "Vitamin D µg daily", "Heparin IU", "Vitamin D IU daily", "METFORMIN MG",
         "Omeprazole mg", "Insulin glargine IU", "Ferritin ng/mL", "Paracetamol MG BD",
         "Insulin units bd", "Morphine mcg", "Warfarin ½ tab", "Dose: 2.5 mg", "5Omg", "Take as directed"]
for t in cases:
    print(f"{t!r:30} has_num={c.has_number_or_unit(t)!s:5} lost={c.number_lost(t)!s:5} misread={c.has_misread_number(t) or c.has_misread_unit(t)!s:5} "
          f"confirm_printed={c.line_confirm_numbers({'text': t, 'script': 'printed'}, flag_misread_digits=True)}")
