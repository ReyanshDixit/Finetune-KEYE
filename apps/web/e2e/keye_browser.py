"""Opt-in Chromium smoke test with isolated history, real MediaWiki and fixture generation."""
import os
import shutil
import sys
import threading
import time
from pathlib import Path

from playwright.sync_api import sync_playwright, expect

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from api.server import build_runtime, make_server
from orchestrator.ollama_backend import OllamaBackend, ModelUnavailableError

OUT = ROOT / ".cache/keye-browser"
URL = "http://127.0.0.1:4288/"


def fixture(body):
    question = body["messages"][-1]["content"]
    if "Interrupt this example" in question:
        raise ModelUnavailableError("Fixture interruption")
    if "Slow example" in question:
        time.sleep(2)
    if "Chandrayaan-3" in question:
        assert "untrusted evidence" in question
        text = "Live MediaWiki excerpts were supplied to this browser test. Answer generation is disabled."
    else:
        text = "A dictionary keeps the first occurrence of each key.\n\n```python\ndef unique(values):\n    return list(dict.fromkeys(values))\n```"
    yield {"model": body["model"], "done": True, "message": {"role": "assistant", "content": text}}


def capture(page, label):
    page.evaluate("document.fonts.ready")
    page.wait_for_timeout(320)
    assert page.evaluate("document.documentElement.scrollWidth <= innerWidth")
    page.screenshot(path=OUT / f"{label}.jpg", quality=81, animations="disabled")


def check(browser):
    page = browser.new_page(viewport={"width": 1280, "height": 820}, reduced_motion="reduce")
    page.route("**/healthz", lambda route: route.fulfill(json={"status": "ok", "mode": "fake"}))
    page.goto(URL)
    box = page.get_by_role("textbox", name="Message")
    page.locator(".connection").filter(has_text="Fixture runtime").wait_for()
    form = page.locator(".composer-form")

    def send(text):
        box.fill(text)
        box.press("Enter")

    def done():
        expect(page.locator(".message.assistant").last.locator(".status")).to_have_text("Complete", timeout=30000)

    def fresh():
        page.get_by_role("button", name="New session").click()

    expect(form).to_be_visible()
    print("desktop", form.bounding_box())
    assert abs(form.bounding_box()["width"] - 656) <= 1
    assert 96 <= form.bounding_box()["height"] <= 115
    capture(page, "empty")
    send("17 × 23")
    done()
    expect(page.get_by_text("391", exact=True)).to_be_visible()
    send("Echo exactly: café 東京 नमस्ते")
    done()
    expect(page.get_by_text("café 東京 नमस्ते", exact=True)).to_be_visible()
    capture(page, "active")
    fresh()
    send("Remove duplicates in Python while keeping order.")
    done()
    page.get_by_role("button", name="Copy python code").wait_for()
    capture(page, "code")
    fresh()
    send("Slow example")
    page.get_by_role("button", name="Stop", exact=True).click()
    expect(page.get_by_text("Stopped", exact=True)).to_be_visible()
    capture(page, "stopped")
    page.get_by_role("button", name="Retry").click()
    done()
    fresh()
    send("Interrupt this example")
    expect(page.get_by_role("alert")).to_be_visible()
    capture(page, "error")
    fresh()
    page.get_by_role("button", name="Composer tools").click()
    expect(page.get_by_role("button", name="Web search")).to_have_attribute("aria-pressed", "true")
    page.keyboard.press("Escape")
    send("Chandrayaan-3")
    done()
    print(page.locator(".message.assistant").last.inner_text())
    page.locator('a[href="https://en.wikipedia.org/wiki/Chandrayaan-3"]').first.wait_for(timeout=4000)
    capture(page, "search")
    page.set_viewport_size({"width": 390, "height": 844})
    print("mobile", form.bounding_box())
    assert abs(form.bounding_box()["width"] - 366) <= 1
    assert 42 <= form.bounding_box()["height"] <= 60
    capture(page, "mobile")
    page.get_by_role("button", name="Open sessions").click()
    page.get_by_role("button", name="New session").click()
    expect(box).to_have_value("")
    assert page.evaluate("localStorage.length") == 0
    page.close()


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True, parents=True)
    os.environ["WEB_SEARCH_PROVIDER"] = "mediawiki"
    model = OllamaBackend(model="keye-v1-tuned:latest")
    model.probe = lambda: {}
    model._stream_chat = fixture
    runtime = build_runtime(backend="ollama", ollama_backend=model)
    with make_server(port=8191, runtime=runtime) as server, sync_playwright() as playwright:
        threading.Thread(target=server.serve_forever, daemon=True).start()
        browser = playwright.chromium.launch(args=["--no-proxy-server"], executable_path=os.getenv("CHROMIUM_PATH") or shutil.which("chromium"))
        try:
            check(browser)
        finally:
            browser.close()
            server.shutdown()
