"""Verify that the new UI and its assets are served independently of model readiness."""

import asyncio
import unittest

from us_visa.api.config import Settings
from us_visa.api.main import create_app


async def get(app, path):
    messages = []
    async def receive():
        return {"type": "http.request", "body": b"", "more_body": False}
    async def send(message):
        messages.append(message)
    await app({
        "type": "http", "asgi": {"version": "3.0"}, "http_version": "1.1",
        "method": "GET", "scheme": "http", "path": path, "raw_path": path.encode(),
        "root_path": "", "query_string": b"", "headers": [(b"host", b"test")],
        "client": ("127.0.0.1", 50000), "server": ("test", 80),
    }, receive, send)
    start = next(item for item in messages if item["type"] == "http.response.start")
    body = b"".join(item.get("body", b"") for item in messages if item["type"] == "http.response.body")
    return start["status"], dict(start["headers"]), body


class FrontendTests(unittest.TestCase):
    def test_dashboard_static_assets_and_api_when_model_unready(self):
        app = create_app(Settings())

        async def exercise():
            async with app.router.lifespan_context(app):
                status, headers, body = await get(app, "/")
                self.assertEqual(status, 200)
                self.assertIn(b"text/html", headers[b"content-type"])
                self.assertIn(b"EasyVisa Lab", body)
                self.assertIn(b"/assets/style.css", body)
                self.assertIn(b"/assets/app.js", body)
                self.assertIn(b"scenario-form", body)
                self.assertIn(b'id="class-rows"', body)
                self.assertIn(b'id="training-config"', body)
                self.assertNotIn(b'<footer', body)
                self.assertEqual(body.count(b'id="top-status"'), 1)
                for name in ("style.css", "app.js"):
                    status, _, body = await get(app, "/assets/" + name)
                    self.assertEqual(status, 200)
                    self.assertGreater(len(body), 1000)
                self.assertEqual((await get(app, "/assets/missing.txt"))[0], 404)
                self.assertEqual((await get(app, "/health"))[0], 200)
                self.assertEqual((await get(app, "/ready"))[0], 503)
                self.assertEqual((await get(app, "/train"))[0], 404)

        asyncio.run(exercise())


if __name__ == "__main__":
    unittest.main()
