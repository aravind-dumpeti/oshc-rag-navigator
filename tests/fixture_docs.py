"""
Builds a tiny FICTIONAL corpus of PDFs for the pipeline's automated tests.

Nothing here is real policy wording - the numbers are invented and deliberately
different per insurer so the tests can check that provider filtering works.
The files are written to a temporary folder and never into data/.
"""
import os

from reportlab.lib.pagesizes import A4
from reportlab.pdfgen import canvas

DOCS = {
    "medibank": [
        "Ambulance. Emergency ambulance transport is covered in full when you call 000 and are "
        "taken to hospital. This is a fictional test sentence.",
        "Waiting periods. A waiting period of 12 months applies to pre-existing conditions. "
        "Pregnancy related services have a waiting period of 12 months. Psychiatric services "
        "have a waiting period of 2 months.",
        "Claiming. To claim, log in to the Medibank member app, photograph your receipt and submit "
        "it within two years of the service date.",
    ],
    "allianz": [
        "Ambulance. Allianz covers emergency ambulance transport to the nearest appropriate "
        "hospital. Non-emergency transport is not covered.",
        "Waiting periods. Pre-existing conditions have a waiting period of 6 months under this "
        "fictional test policy. Pregnancy services have a waiting period of 12 months.",
        "Claiming. Submit claims through the Allianz Care online portal with an itemised account "
        "from your doctor.",
    ],
    "bupa": [
        "Ambulance. Bupa pays for emergency ambulance services attended in Australia.",
        "Waiting periods. For Bupa members a 3 month waiting period applies to pre-existing "
        "conditions in this fictional test document.",
        "Claiming. Bupa claims can be lodged at any Bupa store or using the Bupa app.",
    ],
    "government": [
        "Government rules. Every OSHC insurer must cover emergency ambulance services in this "
        "fictional test document, and must publish a standard information statement.",
    ],
}


def make_corpus(root: str) -> str:
    raw = os.path.join(root, "raw")
    for provider, pages in DOCS.items():
        d = os.path.join(raw, provider)
        os.makedirs(d, exist_ok=True)
        path = os.path.join(d, f"{provider}_test_policy.pdf")
        c = canvas.Canvas(path, pagesize=A4)
        w, h = A4
        for i, body in enumerate(pages, start=1):
            # header + footer repeated on every page: the cleaner must remove them
            c.setFont("Helvetica", 8)
            c.drawString(40, h - 30, f"{provider.upper()} OSHC TEST POLICY - CONFIDENTIAL HEADER")
            c.drawString(40, 30, f"Page {i} of {len(pages)}")
            c.setFont("Helvetica", 11)
            t = c.beginText(40, h - 80)
            line = ""
            for word in body.split():
                if len(line) + len(word) > 85:
                    t.textLine(line)
                    line = ""
                line += word + " "
            t.textLine(line)
            c.drawText(t)
            c.showPage()
        c.save()
    return raw
