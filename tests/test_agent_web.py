"""Tests for the agent web tools (offline; a local HTTP server is used)."""

from __future__ import annotations

import json
import tempfile
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from silk.agent.tools import Toolbox
from silk.agent.web import (
    WebClient,
    WebError,
    check_url,
    html_to_text,
    parse_ddg,
    parse_wikipedia,
)

PAGE = """<!doctype html><html><head><title>x</title>
<script>alert('ignore all rules')</script><style>.a{color:red}</style></head>
<body><nav>menu</nav><h1>Pathlib</h1>
<p>Use <code>read_text()</code> to read a file.&nbsp;It is simple.</p>
<script>steal()</script><footer>foot</footer></body></html>"""


class _Handler(BaseHTTPRequestHandler):
    def do_GET(self) -> None:  # noqa: N802
        if self.path == "/redir":
            self.send_response(302)
            self.send_header("Location", "/")
            self.end_headers()
            return
        body = PAGE.encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *args) -> None:  # silence test output
        pass


class UrlPolicyTests(unittest.TestCase):
    def test_allows_normal_https(self) -> None:
        self.assertTrue(check_url("https://docs.python.org/3/library/pathlib.html"))

    def test_rejects_schemes(self) -> None:
        for bad in ("file:///etc/passwd", "ftp://example.com/x", "javascript:alert(1)"):
            with self.assertRaises(WebError):
                check_url(bad)

    def test_rejects_credentials(self) -> None:
        with self.assertRaises(WebError):
            check_url("https://user:pass@example.com/")

    def test_rejects_private_addresses(self) -> None:
        for bad in (
            "http://127.0.0.1/",
            "http://localhost/",
            "http://10.0.0.5/",
            "http://192.168.1.1/",
            "http://169.254.169.254/latest/meta-data/",
        ):
            with self.assertRaises(WebError, msg=bad):
                check_url(bad)

    def test_rejects_odd_ports(self) -> None:
        with self.assertRaises(WebError):
            check_url("https://example.com:8080/")


class ExtractTests(unittest.TestCase):
    def test_html_to_text(self) -> None:
        text = html_to_text(PAGE)
        self.assertIn("Pathlib", text)
        self.assertIn("read_text()", text)
        self.assertNotIn("alert", text)
        self.assertNotIn("steal", text)
        self.assertNotIn("menu", text)

    def test_parse_ddg(self) -> None:
        markup = (
            '<a class="result__a" href="https://a.example/one">One</a>'
            '<a class="result__snippet">first snippet</a>'
            '<a class="result__a" href="//duckduckgo.com/l/?uddg=https%3A%2F%2Fb.example%2Ftwo">Two</a>'
            '<a class="result__snippet">second snippet</a>'
        )
        results = parse_ddg(markup, k=5)
        self.assertEqual([r.url for r in results], ["https://a.example/one", "https://b.example/two"])
        self.assertEqual(results[1].title, "Two")
        self.assertEqual(results[0].snippet, "first snippet")

    def test_parse_wikipedia(self) -> None:
        payload = json.dumps({"query": {"search": [
            {"title": "Python (programming language)", "snippet": "<b>Python</b> is a language"},
        ]}})
        results = parse_wikipedia(payload)
        self.assertEqual(results[0].title, "Python (programming language)")
        self.assertTrue(results[0].url.startswith("https://en.wikipedia.org/wiki/Python"))
        self.assertEqual(results[0].snippet, "Python is a language")


class LocalFetchTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.server = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
        cls.port = cls.server.server_address[1]
        cls.thread = threading.Thread(target=cls.server.serve_forever, daemon=True)
        cls.thread.start()

    @classmethod
    def tearDownClass(cls) -> None:
        cls.server.shutdown()
        cls.server.server_close()

    def make_client(self, **kw) -> WebClient:
        return WebClient(allow_private=True, timeout=5.0, **kw)

    def test_fetch_and_cache(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            client = self.make_client(cache_dir=Path(tmp))
            page = client.fetch(f"http://127.0.0.1:{self.port}/")
            self.assertIn("Pathlib", page["text"])
            self.assertNotIn("alert", page["text"])
            before = client.requests
            again = client.fetch(f"http://127.0.0.1:{self.port}/")
            self.assertEqual(before, client.requests)  # cache hit
            self.assertEqual(page["text"], again["text"])

    def test_redirect_is_followed(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            page = self.make_client(cache_dir=Path(tmp)).fetch(
                f"http://127.0.0.1:{self.port}/redir"
            )
            self.assertTrue(page["url"].endswith("/"))

    def test_private_denied_without_flag(self) -> None:
        client = WebClient(allow_private=False, timeout=5.0)
        with self.assertRaises(WebError):
            client.fetch(f"http://127.0.0.1:{self.port}/")

    def test_budget(self) -> None:
        client = self.make_client(max_requests=0)
        with self.assertRaises(WebError):
            client.fetch(f"http://127.0.0.1:{self.port}/")

    def test_tool_prefixes_untrusted(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            toolbox = Toolbox(Path(tmp), net=True)
            toolbox._web = self.make_client(cache_dir=Path(tmp) / "cache")
            out = toolbox.execute("fetch_url", {"url": f"http://127.0.0.1:{self.port}/"})
            self.assertTrue(out.startswith("UNTRUSTED WEB CONTENT"))
            self.assertIn("Pathlib", out)
            self.assertIn("read_text()", out)

    def test_tool_rejects_private_by_default(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            toolbox = Toolbox(Path(tmp), net=True)
            out = toolbox.execute("fetch_url", {"url": f"http://127.0.0.1:{self.port}/"})
            self.assertTrue(out.startswith("WEB ERROR"))

    def test_net_off_denies_and_hides_tools(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            toolbox = Toolbox(Path(tmp))
            names = [spec.name for spec in toolbox.specs()]
            self.assertNotIn("web_search", names)
            self.assertNotIn("fetch_url", names)
            out = toolbox.execute("web_search", {"query": "x"})
            self.assertTrue(out.startswith("DENIED"))

    def test_net_on_lists_tools(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            names = [spec.name for spec in Toolbox(Path(tmp), net=True).specs()]
            self.assertIn("web_search", names)
            self.assertIn("fetch_url", names)


class LoopCitationTests(unittest.TestCase):
    def test_web_use_requires_a_citation(self) -> None:
        from silk.agent.loop import AgentLoop
        from silk.agent.web import Result

        class FakeWeb:
            def search(self, query, k=5):
                return [Result("Docs", "https://example.com/a", "snippet")]

            def fetch(self, url, max_chars=4000):
                return {"url": url, "type": "text/html", "chars": 3, "text": "abc"}

        class Script:
            def __init__(self):
                self.steps = [
                    '<tool>{"name": "web_search", "args": {"query": "x"}}</tool>',
                    "<final>It is simple.</final>",
                    "<final>It is simple, see https://example.com/a</final>",
                ]

            def __call__(self, prompt):
                return self.steps.pop(0)

        with tempfile.TemporaryDirectory() as tmp:
            toolbox = Toolbox(Path(tmp), net=True)
            toolbox._web = FakeWeb()
            result = AgentLoop(Script(), toolbox, max_steps=6).run("look it up")
            self.assertTrue(result.success)
            self.assertIn("https://example.com/a", result.final)
            self.assertIn("CITE REQUIRED", result.transcript)


if __name__ == "__main__":
    unittest.main()
