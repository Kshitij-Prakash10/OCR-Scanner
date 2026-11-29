"""The page scanner: finds the page in a photo (a per-cell page classifier and a quadrilateral fit),
corrects the perspective and enhances it. Used by ocr_scanner.pipeline as its first stage.

Entry point: `ocr_scanner.page.infer.scan(image, mode)`. Inference only; the training code stays in the
original project (scanner/ there).
"""
