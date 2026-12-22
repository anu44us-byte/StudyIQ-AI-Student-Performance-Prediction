"""Capture genuine screenshots of the running StudyIQ app (dev helper, not part of the app)."""
from playwright.sync_api import sync_playwright

URL = "http://localhost:8501"

with sync_playwright() as p:
    browser = p.chromium.launch()

    # Dashboard (tall viewport so the whole page is visible, including charts)
    page = browser.new_page(viewport={"width": 1400, "height": 1900})
    page.goto(URL)
    page.get_by_text("StudyIQ Dashboard").first.wait_for(timeout=30000)
    page.wait_for_selector("img", timeout=30000)
    page.wait_for_timeout(6000)
    page.screenshot(path="screenshots/dashboard.png")
    page.close()

    # Prediction page with a valid input and the result displayed
    page = browser.new_page(viewport={"width": 1400, "height": 1700})
    page.goto(URL)
    page.get_by_text("StudyIQ Dashboard").first.wait_for(timeout=30000)
    page.locator("[data-testid=stSidebar]").get_by_text("Student Performance Prediction", exact=True).click()
    page.get_by_label("Hours Studied per week *").wait_for(timeout=30000)
    page.get_by_label("Hours Studied per week *").fill("22")
    page.get_by_label("Attendance (%) *").fill("92")
    page.get_by_label("Previous Scores (0-100) *").fill("80")
    page.get_by_label("Sleep Hours per day *").fill("7")
    page.get_by_label("Tutoring Sessions per month *").fill("2")
    page.get_by_label("Physical Activity (hrs/week) *").fill("3")
    page.keyboard.press("Tab")
    page.get_by_role("button", name="Predict Performance").click()
    page.get_by_text("Predicted Exam Score").wait_for(timeout=30000)
    page.get_by_text("Typical error (MAE)").wait_for(timeout=30000)
    page.wait_for_timeout(2500)
    assert page.get_by_text("Failed to fetch").count() == 0, "frontend module failed to load - retry"
    page.screenshot(path="screenshots/prediction.png")
    browser.close()
print("done")
