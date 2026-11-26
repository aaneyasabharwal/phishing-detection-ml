"""Network access for URL analysis, kept behind one small interface so tests can replace it.

Safety rules for fetching user-supplied URLs:
* only http and https;
* every host (including each redirect target) must resolve to public addresses only:
  private, loopback, link-local, multicast and reserved ranges are refused, so the
  service cannot be used to probe the machine or network it runs on;
* redirects are followed manually (at most MAX_REDIRECTS) so each hop is checked;
* at most MAX_BYTES of the page are read, with short timeouts;
* the page is only parsed as text; no scripts are executed.
"""
from __future__ import annotations

import ipaddress
import socket
from dataclasses import dataclass, field
from datetime import datetime
from typing import Protocol
from urllib.parse import urljoin, urlsplit

import requests

MAX_REDIRECTS = 10
MAX_BYTES = 2 * 1024 * 1024
TIMEOUT = (5, 10)  # connect, read (seconds)
USER_AGENT = "Mozilla/5.0 (compatible; phishing-detection-ml/2.0; research)"
RDAP_URL = "https://rdap.org/domain/{domain}"


class UnsafeURLError(ValueError):
    """The URL is not allowed (bad scheme, or it points to a non-public address)."""


class HostNotFoundError(UnsafeURLError):
    """The host name does not resolve (the site may be offline); nothing can be fetched."""


@dataclass
class FetchResult:
    requested_url: str
    final_url: str
    redirects: int = 0
    status_code: int | None = None
    html: str = ""
    content_type: str = ""
    tls_verified: bool | None = None  # None when the final URL is plain http
    error: str | None = None
    hops: list[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return self.error is None and self.status_code is not None


@dataclass
class DomainRecord:
    found: bool
    registered: datetime | None = None
    expires: datetime | None = None
    error: str | None = None


class Network(Protocol):
    def check_url(self, url: str) -> None: ...
    def fetch(self, url: str) -> FetchResult: ...
    def resolves(self, host: str) -> bool: ...
    def domain_record(self, domain: str) -> DomainRecord: ...


def check_public_host(host: str) -> list[str]:
    """Resolve `host`; raise UnsafeURLError unless every address is public."""
    try:
        infos = socket.getaddrinfo(host, None, proto=socket.IPPROTO_TCP)
    except socket.gaierror as exc:
        raise HostNotFoundError(f"Host {host!r} does not resolve (the site may be offline)") from exc
    addresses = sorted({info[4][0] for info in infos})
    for address in addresses:
        ip = ipaddress.ip_address(address.split("%")[0])
        if not ip.is_global:
            raise UnsafeURLError(f"{host!r} resolves to a non-public address; refusing to fetch it")
    return addresses


def check_url(url: str) -> None:
    parts = urlsplit(url)
    if parts.scheme not in ("http", "https"):
        raise UnsafeURLError("Only http and https URLs can be analysed")
    if not parts.hostname:
        raise UnsafeURLError("The URL has no host name")
    check_public_host(parts.hostname)


class LiveNetwork:
    """Real network access (used by the API)."""

    def __init__(self, session: requests.Session | None = None):
        self.session = session or requests.Session()
        self.session.headers.update({"User-Agent": USER_AGENT, "Accept": "text/html,*/*;q=0.5"})

    def check_url(self, url: str) -> None:
        check_url(url)

    # -------------------------------------------------------------- page fetch
    def fetch(self, url: str) -> FetchResult:
        result = FetchResult(requested_url=url, final_url=url, hops=[url])
        current = url
        verify = True
        for _ in range(MAX_REDIRECTS + 1):
            check_url(current)
            try:
                response = self.session.get(current, allow_redirects=False, stream=True,
                                            timeout=TIMEOUT, verify=verify)
            except requests.exceptions.SSLError:
                if not verify:
                    result.error = "TLS handshake failed"
                    return result
                # Certificate not trusted: note it, then fetch the page anyway for analysis.
                result.tls_verified = False
                verify = False
                continue
            except requests.RequestException as exc:
                result.error = f"Could not fetch the page: {type(exc).__name__}"
                return result
            if response.is_redirect and response.headers.get("location"):
                result.redirects += 1
                current = urljoin(current, response.headers["location"])
                result.hops.append(current)
                verify = True
                result.tls_verified = None
                response.close()
                continue
            result.final_url = current
            result.status_code = response.status_code
            result.content_type = response.headers.get("content-type", "")
            if urlsplit(current).scheme == "https" and result.tls_verified is None:
                result.tls_verified = verify
            body = b""
            for chunk in response.iter_content(65536):
                body += chunk
                if len(body) >= MAX_BYTES:
                    break
            response.close()
            encoding = response.encoding or "utf-8"
            result.html = body[:MAX_BYTES].decode(encoding, errors="replace")
            return result
        result.error = f"More than {MAX_REDIRECTS} redirects"
        return result

    # -------------------------------------------------------------- DNS
    def resolves(self, host: str) -> bool:
        try:
            socket.getaddrinfo(host, None)
            return True
        except socket.gaierror:
            return False

    # -------------------------------------------------------------- registration data (RDAP)
    def domain_record(self, domain: str) -> DomainRecord:
        """Registration and expiry dates from RDAP, the successor of WHOIS."""
        try:
            response = self.session.get(RDAP_URL.format(domain=domain), timeout=TIMEOUT,
                                        headers={"Accept": "application/rdap+json"})
        except requests.RequestException as exc:
            return DomainRecord(found=False, error=f"RDAP lookup failed: {type(exc).__name__}")
        if response.status_code == 404:
            return DomainRecord(found=False)
        if response.status_code != 200:
            return DomainRecord(found=False, error=f"RDAP returned HTTP {response.status_code}")
        try:
            return parse_rdap(response.json())
        except ValueError:
            return DomainRecord(found=False, error="RDAP response was not valid JSON")


def parse_rdap(data: dict) -> DomainRecord:
    dates: dict[str, datetime] = {}
    for event in data.get("events", []):
        action, when = event.get("eventAction"), event.get("eventDate")
        if action in ("registration", "expiration") and when:
            try:
                dates[action] = datetime.fromisoformat(when.replace("Z", "+00:00"))
            except ValueError:
                continue
    return DomainRecord(found=True, registered=dates.get("registration"), expires=dates.get("expiration"))
