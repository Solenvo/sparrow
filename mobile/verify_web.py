"""Exercise the unpacked web starter at phone size, without contacting another host."""

from __future__ import annotations

import argparse
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
import threading
from urllib.parse import urlparse

from playwright.sync_api import sync_playwright


def verify(url, example, browser):
    page = browser.new_page(viewport={"width": 375, "height": 812}, is_mobile=True, has_touch=True)
    errors = []
    external = []
    page.on("pageerror", lambda e: errors.append(str(e)))

    def local(route):
        path = urlparse(route.request.url)
        if path.scheme in ("http", "https") and path.hostname != "127.0.0.1":
            external.append(path.hostname)
            route.abort()
        else:
            route.continue_()

    page.route("**/*", local)
    page.goto(url)
    page.wait_for_selector("#choose:enabled", timeout=60000)
    print(page.locator("#status").inner_text())
    assert page.get_by_role("button", name="person", exact=False).count() >= 1
    page.locator("#choices button", has_text="skateboard").first.tap()
    page.wait_for_selector('#result a[href][download^="skateboard"]')
    with page.expect_download() as save:
        page.locator("#result a").click()
    assert save.value.path().read_bytes().startswith(b"\x89PNG")
    assert page.evaluate("document.documentElement.scrollWidth <= innerWidth")
    page.locator("#input").set_input_files(example)
    page.wait_for_selector("#choose:enabled", timeout=60000)
    assert page.locator("#choices button", has_text="bird").count()
    print(page.locator("#choices").inner_text())
    check = page.evaluate("""async () => {
        const {Sparrow} = await import("./sparrow.js");
        const model = new Sparrow(), source = document.querySelector('#scene');
        const req = model.detect(source, {confidence: 1});
        const busy = await model.detect(source).then(() => false, () => true);
        const prediction = await req;
        const empty = prediction.objects.length === 0;
        model.close();
        const closed = await model.detect(source).then(() => false, () => true);
        return busy && empty && closed && ["webgpu", "wasm"].includes(prediction.backend);
    }""")
    assert check and not errors and not external, (errors, external)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    folder = parser.parse_args().folder.resolve()
    example = Path(__file__).resolve().parents[1] / "docs/media/scene_sparrow_raw.jpg"
    handler = partial(SimpleHTTPRequestHandler, directory=folder)
    with ThreadingHTTPServer(("127.0.0.1", 0), handler) as server:
        threading.Thread(target=server.serve_forever, daemon=True).start()
        try:
            with sync_playwright() as pw:
                browser = pw.chromium.launch()
                verify(f"http://127.0.0.1:{server.server_port}/", example, browser)
                browser.close()
        finally:
            server.shutdown()
    print("Web starter passed")


if __name__ == "__main__":
    main()
