"""Optional Edge smoke test against the running React dashboard."""
import csv
import io
import os
from pathlib import Path
import sys

sys.path.append(str(Path(os.environ["LOCALAPPDATA"])/"GWSD-AI/qa"))
from playwright.sync_api import sync_playwright, expect

def test():
    with sync_playwright() as playwright:
        browser = playwright.chromium.launch(channel="msedge",headless=True)
        for width in (1280,390):
            page = browser.new_page(viewport={"width":width,"height":900},accept_downloads=True)
            errors = []
            page.on("pageerror",lambda error:errors.append(str(error)))
            page.goto("http://127.0.0.1:8517/")
            expect(page.get_by_role("heading",name="Model comparison")).to_be_visible()
            expect(page.get_by_role("rowheader",name="IndicBERT v2 weighted")).to_be_visible()
            page.get_by_label("Language",exact=True).select_option("Hindi")
            page.get_by_role("button",name="Dataset").click()
            expect(page.get_by_role("heading",name="Split checks")).to_be_visible()
            page.get_by_label("Dataset language").select_option("Hindi")
            page.get_by_label("Stance",exact=True).select_option("Favour")
            expect(page.get_by_text("454 matching rows · 30 shown")).to_be_visible()
            page.get_by_role("button",name="Live prediction").click()
            page.get_by_label("Model",exact=True).select_option("character-svm")
            page.get_by_label("Hindi or Bengali text").fill("जलवायु परिवर्तन गंभीर है।")
            page.get_by_role("button",name="Classify stance").click()
            expect(page.get_by_role("status")).to_be_visible()
            page.get_by_role("button",name="Evaluation CSV").click()
            page.get_by_label("Group ID").fill("QA_02")
            content = "Id,text\n001,জলবায়ু পরিবর্তন গুরুতর।\n২,जलवायु परिवर्तन गंभीर है।"
            page.get_by_label("Evaluation CSV",exact=True).set_input_files(
                dict(name="input.csv",mimeType="text/csv",buffer=content.encode()))
            expect(page.get_by_text("2 input rows validated.")).to_be_visible()
            with page.expect_download() as event:
                page.get_by_role("button",name="Download validated CSV").click()
            download = event.value
            rows = list(csv.reader(io.StringIO(download.path().read_text(encoding="utf-8"))))
            assert download.suggested_filename=="output_QA_02.csv"
            assert rows[0]==["Id","label"] and [row[0] for row in rows[1:]]==["001","২"]
            assert not errors,errors
            print(width,"passed",flush=True)

if __name__ == "__main__":
    test()
