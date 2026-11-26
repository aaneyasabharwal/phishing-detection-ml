"""Offline stand-in for the network used by URL analysis (no test touches the internet)."""
from __future__ import annotations

from datetime import datetime, timedelta, timezone
from urllib.parse import urlsplit

from networksecurity.url_analysis.network import DomainRecord, FetchResult, UnsafeURLError

NOW = datetime(2026, 11, 1, tzinfo=timezone.utc)

LEGIT_HTML = """<html><head>
<link rel="icon" href="/favicon.ico"><link rel="stylesheet" href="/static/site.css">
<script src="/static/app.js"></script><meta name="description" content="Example">
</head><body>
<a href="/about">About</a> <a href="/products">Products</a> <a href="/contact">Contact</a>
<a href="https://www.example.com/help">Help</a> <a href="https://twitter.com/example">Twitter</a>
<img src="/img/logo.png"><img src="/img/hero.jpg"><img src="https://cdn.other.net/x.png">
<img src="/img/a.png"><img src="/img/b.png">
<form action="/search" method="get"><input name="q"></form>
<iframe src="https://www.youtube.com/embed/abc" width="560" height="315"></iframe>
</body></html>"""

PHISHING_HTML = """<html><head>
<link rel="shortcut icon" href="https://www.paypal.com/favicon.ico">
<script src="https://evil.example.net/a.js"></script><link rel="stylesheet" href="https://cdn.evil.net/s.css">
</head><body onload="x()">
<a href="#">Login</a> <a href="#">Help</a> <a href="javascript:void(0)">Terms</a>
<a href="https://www.paypal.com/privacy">Privacy</a>
<img src="https://www.paypal.com/logo.png"><img src="https://www.paypal.com/banner.png">
<form action="" method="post"><input name="email"><input type="password" name="pw"></form>
<form action="mailto:collect@evil.example.net"></form>
<a href="#" onmouseover="window.status='https://www.paypal.com'; return true">Continue</a>
<script>document.onmousedown=function(e){if(event.button==2){alert('no');return false;}};
var code = prompt("Enter your card code");</script>
<iframe src="https://evil.example.net/t" frameborder="0" width="0" height="0"></iframe>
</body></html>"""


class FakeNetwork:
    def __init__(self, pages: dict[str, FetchResult] | None = None,
                 records: dict[str, DomainRecord] | None = None,
                 unresolved: set[str] | None = None, blocked: set[str] | None = None):
        self.pages = pages or {}
        self.records = records or {}
        self.unresolved = unresolved or set()
        self.blocked = blocked or set()
        self.fetched: list[str] = []

    def check_url(self, url: str) -> None:
        parts = urlsplit(url)
        if parts.scheme not in ("http", "https"):
            raise UnsafeURLError("Only http and https URLs can be analysed")
        if parts.hostname in self.blocked:
            raise UnsafeURLError(f"{parts.hostname!r} resolves to a non-public address; refusing to fetch it")

    def fetch(self, url: str) -> FetchResult:
        self.fetched.append(url)
        return self.pages.get(url) or FetchResult(url, url, error="Could not fetch the page: ConnectionError")

    def resolves(self, host: str) -> bool:
        return host not in self.unresolved

    def domain_record(self, domain: str) -> DomainRecord:
        return self.records.get(domain, DomainRecord(found=False))


def legit_network(url: str = "https://www.example.com/") -> FakeNetwork:
    page = FetchResult(url, url, redirects=0, status_code=200, html=LEGIT_HTML,
                       content_type="text/html", tls_verified=True)
    record = DomainRecord(found=True, registered=NOW - timedelta(days=3650),
                          expires=NOW + timedelta(days=1000))
    return FakeNetwork(pages={url: page}, records={"example.com": record})


def phishing_network(url: str) -> FakeNetwork:
    page = FetchResult(url, url, redirects=0, status_code=200, html=PHISHING_HTML,
                       content_type="text/html", tls_verified=None)
    return FakeNetwork(pages={url: page})
