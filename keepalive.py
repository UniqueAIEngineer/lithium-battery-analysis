from playwright.sync_api import sync_playwright

URL = "https://lithium-battery-judge.streamlit.app"

with sync_playwright() as p:
    browser = p.chromium.launch()
    page = browser.new_page()
    page.goto(URL, timeout=60000)
    page.wait_for_timeout(5000)

    button = page.get_by_role("button", name="Yes, get this app back up!")
    if button.count() > 0:
        button.click()
        page.wait_for_timeout(60000)
        print("眠っていたので起こしました")
    else:
        print("起きていました")

    browser.close()