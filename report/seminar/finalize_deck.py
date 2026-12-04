"""Post-process the generated deck: drop ZIP folder entries and set the description
that the website's slide manifest shows. Run after build_meeting_deck.js.
Usage: python report/seminar/finalize_deck.py [deck.pptx ...]"""
import re
import shutil
import sys
import zipfile

DECKS = sys.argv[1:] or ["templates/MIS_seminar_literature_review.pptx",
                        "templates/MIS_seminar_literature_review_editorial.pptx"]
DESC = ("Summary of the paper reading and the seminar report draft: four paper families, "
        "comparison, key findings, D-R-C for a latent kept set, Praktikum blueprint and open questions.")

def finalize(src: str) -> None:
    tmp = src + ".tmp"
    with zipfile.ZipFile(src) as zin, zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED) as zout:
        for info in zin.infolist():
            if info.filename.endswith("/"):
                continue
            data = zin.read(info.filename)
            if info.filename == "docProps/core.xml":
                xml = re.sub(r"<dc:description>.*?</dc:description>|<dc:description/>", "", data.decode())
                xml = xml.replace("</cp:coreProperties>", f"<dc:description>{DESC}</dc:description></cp:coreProperties>")
                data = xml.encode()
            zout.writestr(info, data)
    shutil.move(tmp, src)
    print("finalized", src)


for deck in DECKS:
    finalize(deck)
