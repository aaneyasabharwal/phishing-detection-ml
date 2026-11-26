"""Turn a URL into the site name the URL model scores.

The unit is the *site*: the registered domain, using the Public Suffix List including its
private section, so that free-hosting platforms count as suffixes:

    https://www.paypal.com/signin        -> site paypal.com          (name "paypal", suffix "com")
    https://secure-paypal.web.app/login  -> site secure-paypal.web.app (name "secure-paypal")
    http://login.bank.example.co.uk/x    -> site example.co.uk

The scheme, "www.", other sub-domains and the path are deliberately ignored: in the PhiUSIIL
training data every legitimate URL is a bare "https://www.<domain>" homepage, so those parts
would let a model learn the collection method instead of phishing.
"""
from __future__ import annotations

import ipaddress
import re
from dataclasses import dataclass
from urllib.parse import unquote, urlsplit

import tldextract

_EXTRACT = tldextract.TLDExtract(suffix_list_urls=(), include_psl_private_domains=True)


@dataclass(frozen=True)
class SiteParts:
    url: str
    host: str
    site: str
    name: str
    suffix: str
    is_private_suffix: bool
    is_ip: bool


_SCHEME_ONLY = re.compile(r"^[a-zA-Z][a-zA-Z0-9+.-]*:(?!\d)")  # javascript:, mailto:, data: ...


def normalise(raw: str) -> str:
    url = raw.strip()
    if not url:
        raise ValueError("Enter a URL")
    if "://" in url:
        return url
    if _SCHEME_ONLY.match(url):
        raise ValueError("Only http and https URLs can be analysed")
    return "http://" + url


def parse_url(raw: str) -> SiteParts:
    """Raise ValueError for URLs that cannot be scored (no host, not http/https)."""
    url = normalise(raw)
    parts = urlsplit(url)
    if parts.scheme.lower() not in ("http", "https"):
        raise ValueError("Only http and https URLs can be analysed")
    host = (parts.hostname or "").rstrip(".").lower()
    if not host:
        raise ValueError("The URL has no host name")
    try:
        ipaddress.ip_address(host.strip("[]"))
        return SiteParts(url, host, host, host, "", False, True)
    except ValueError:
        pass
    ext = _EXTRACT(host)
    site = ext.registered_domain or host
    return SiteParts(url, host, site, ext.domain or host, ext.suffix, bool(ext.is_private), False)


def site_name(site: str) -> str:
    """The part of the site name its owner chose (module-level so models pickle)."""
    try:
        ipaddress.ip_address(site.strip("[]"))
        return "<ip>"
    except ValueError:
        return _EXTRACT(site).domain or site


def site_tokens(site: str) -> list[str]:
    """Categorical tokens for a site: its suffix, private-suffix and IP flags."""
    try:
        ipaddress.ip_address(site.strip("[]"))
        return ["ip"]
    except ValueError:
        pass
    ext = _EXTRACT(site)
    tokens = [f"tld={ext.suffix or 'none'}"]
    if ext.is_private:
        tokens.append("hosting_platform")
    return tokens


def has_embedded_url(url: str) -> bool:
    """True when the query or fragment carries another URL (open-redirect style links)."""
    parts = urlsplit(url)
    rest = unquote(f"{parts.query}#{parts.fragment}").lower()
    return "http://" in rest or "https://" in rest or "www." in rest
