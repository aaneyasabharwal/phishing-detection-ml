"""Compute the 30 UCI phishing indicators from a live URL.

The rules follow the feature definitions published with the dataset (Mohammad, Thabtah
and McCluskey, 2012). Every indicator is returned with a status:

* ``measured``: the published rule applied as written;
* ``adapted``: the original rule needs a source or assumption that no longer holds,
  so a documented modern equivalent is used (the evidence text says what changed);
* ``unavailable``: the source no longer exists or needs a paid/registered service
  (Alexa traffic rank, PageRank, Google index, inbound links, PhishTank reports), or
  the page could not be fetched. The model service then fills these with the most
  common training value and reports the range of probabilities over all possible values.

Important: the dataset contains indicator values only, never the URLs, so this
extractor cannot be validated against the training data. Treat URL results as
experimental.
"""
from __future__ import annotations

import ipaddress
import re
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from html.parser import HTMLParser
from typing import Any
from urllib.parse import urljoin, urlsplit

import tldextract

from networksecurity.url_analysis.network import DomainRecord, FetchResult, Network

_EXTRACT = tldextract.TLDExtract(suffix_list_urls=())  # bundled Public Suffix List, no download

SHORTENERS = frozenset("""
bit.ly goo.gl tinyurl.com ow.ly t.co is.gd buff.ly adf.ly bit.do cutt.ly rebrand.ly
shorte.st tiny.cc lnkd.in db.tt qr.ae cur.lv ity.im q.gs po.st bc.vc twitthis.com u.to
j.mp buzurl.com yourls.org x.co prettylinkpro.com scrnch.me filoops.info vzturl.com
qr.net 1url.com tweez.me v.gd link.zip.net rb.gy shorturl.at s.id t.ly tr.im
""".split())

NOT_MEASURABLE = {
    "web_traffic": "Alexa traffic rank, which the rule needs, was shut down in 2022",
    "Page_Rank": "Google's public PageRank was discontinued",
    "Google_Index": "Checking Google's index needs the Google Search API",
    "Links_pointing_to_page": "Counting inbound links needs a commercial backlink index",
    "Statistical_report": "PhishTank/StopBadware report lists need a registered API key",
}
PAGE_FEATURES = ("Favicon", "Request_URL", "URL_of_Anchor", "Links_in_tags", "SFH",
                 "Submitting_to_email", "on_mouseover", "RightClick", "popUpWidnow", "Iframe")


@dataclass
class Indicator:
    feature: str
    value: int | None
    status: str  # measured | adapted | unavailable
    evidence: str


@dataclass
class UrlAnalysis:
    url: str
    final_url: str
    redirects: int
    page_fetched: bool
    fetch_error: str | None
    indicators: list[Indicator] = field(default_factory=list)

    @property
    def features(self) -> dict[str, int | None]:
        return {i.feature: i.value for i in self.indicators}

    @property
    def unavailable(self) -> list[str]:
        return [i.feature for i in self.indicators if i.value is None]

    def as_dict(self) -> dict[str, Any]:
        return {
            "url": self.url, "final_url": self.final_url, "redirects": self.redirects,
            "page_fetched": self.page_fetched, "fetch_error": self.fetch_error,
            "indicators": [asdict(i) for i in self.indicators],
            "measured_count": sum(i.value is not None for i in self.indicators),
            "unavailable": self.unavailable,
        }


# ---------------------------------------------------------------------------- helpers
def normalise_url(raw: str) -> str:
    url = raw.strip()
    if not url:
        raise ValueError("Enter a URL")
    if "://" not in url:
        url = "http://" + url
    return url


def registered_domain(host: str) -> str:
    ext = _EXTRACT(host)
    return ext.registered_domain or host.lower()


def is_ip_host(host: str) -> bool:
    host = host.strip("[]")
    try:
        ipaddress.ip_address(host)
        return True
    except ValueError:
        pass
    # hexadecimal / decimal encodings such as 0x7f.0x0.0x0.0x1 or 3232235777
    return bool(re.fullmatch(r"(0x[0-9a-f]+|\d+)(\.(0x[0-9a-f]+|\d+)){0,3}", host, re.I))


def _is_external(link: str, base_url: str, own_domain: str) -> bool:
    host = urlsplit(urljoin(base_url, link)).hostname
    return bool(host) and registered_domain(host) != own_domain


def _share(part: int, total: int) -> float:
    return part / total if total else 0.0


class _PageParser(HTMLParser):
    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.anchors: list[str] = []
        self.objects: list[str] = []      # img/video/audio/source/embed src
        self.tag_links: list[str] = []    # <link href>, <script src>, <meta content=url>
        self.favicons: list[str] = []
        self.forms: list[str | None] = []
        self.iframes: list[dict[str, str]] = []

    def handle_starttag(self, tag, attrs):
        a = {k.lower(): (v or "") for k, v in attrs}
        if tag == "a":
            self.anchors.append(a.get("href", ""))
        elif tag in ("img", "video", "audio", "source", "embed") and a.get("src"):
            self.objects.append(a["src"])
        elif tag == "script" and a.get("src"):
            self.tag_links.append(a["src"])
        elif tag == "link" and a.get("href"):
            rel = a.get("rel", "").lower()
            if "icon" in rel:
                self.favicons.append(a["href"])
            self.tag_links.append(a["href"])
        elif tag == "meta" and re.match(r"https?://", a.get("content", "")):
            self.tag_links.append(a["content"])
        elif tag == "form":
            self.forms.append(a.get("action"))
        elif tag == "iframe":
            self.iframes.append(a)


# ---------------------------------------------------------------------------- extractor
class UrlFeatureExtractor:
    def __init__(self, network: Network):
        self.network = network

    def analyse(self, raw_url: str, now: datetime | None = None) -> UrlAnalysis:
        now = now or datetime.now(timezone.utc)
        url = normalise_url(raw_url)
        self.network.check_url(url)  # raises UnsafeURLError for bad schemes or non-public hosts
        parts = urlsplit(url)
        host = parts.hostname or ""
        domain = registered_domain(host)

        fetch: FetchResult = self.network.fetch(url)
        record: DomainRecord | None = None if is_ip_host(host) else self.network.domain_record(domain)

        out: list[Indicator] = []
        add = lambda f, v, s, e: out.append(Indicator(f, v, s, e))  # noqa: E731

        # ---- address bar (from the URL as entered) ----
        ip = is_ip_host(host)
        add("having_IP_Address", -1 if ip else 1, "measured",
            f"Host {host!r} {'is' if ip else 'is not'} an IP address")
        n = len(url)
        add("URL_Length", 1 if n < 54 else (0 if n <= 75 else -1), "measured",
            f"URL is {n} characters (<54 legitimate, 54-75 suspicious, >75 phishing)")
        short = domain in SHORTENERS
        add("Shortining_Service", -1 if short else 1, "measured",
            f"{domain} {'is' if short else 'is not'} a known URL-shortening service")
        at = "@" in url
        add("having_At_Symbol", -1 if at else 1, "measured",
            f"URL {'contains' if at else 'does not contain'} '@'")
        pos = url.rfind("//")
        add("double_slash_redirecting", -1 if pos > 7 else 1, "measured",
            f"Last '//' at position {pos} (phishing if after position 7)")
        dash = "-" in _EXTRACT(host).domain
        add("Prefix_Suffix", -1 if dash else 1, "measured",
            f"Domain name {'contains' if dash else 'does not contain'} '-'")
        sub_labels = [s for s in _EXTRACT(host).subdomain.split(".") if s and s != "www"]
        k = len(sub_labels)
        add("having_Sub_Domain", 1 if k == 0 else (0 if k == 1 else -1), "measured",
            f"{k} sub-domain label(s) besides 'www' (0 legitimate, 1 suspicious, 2+ phishing)")

        # ---- SSL / domain ----
        final = urlsplit(fetch.final_url)
        if not fetch.ok:
            add("SSLfinal_State", None, "unavailable", f"Page could not be fetched ({fetch.error})")
        elif final.scheme != "https":
            add("SSLfinal_State", -1, "adapted", "Final page is served over plain HTTP")
        elif fetch.tls_verified:
            add("SSLfinal_State", 1, "adapted",
                "HTTPS with a certificate trusted by the system's CA store (the 2012 rule also "
                "required a certificate older than 1 year; modern certificates are renewed every "
                "few months, so that part is dropped)")
        else:
            add("SSLfinal_State", 0, "adapted", "HTTPS, but the certificate is not trusted")

        if record is None:
            add("Domain_registeration_length", None, "unavailable", "Host is an IP address; no domain record")
            add("age_of_domain", None, "unavailable", "Host is an IP address; no domain record")
            add("Abnormal_URL", -1, "adapted", "Host is an IP address, so it matches no registered domain identity")
        else:
            if record.expires:
                days = (record.expires - now).days
                add("Domain_registeration_length", -1 if days <= 365 else 1, "measured",
                    f"Domain expires in {days} days (phishing if within one year)")
            else:
                add("Domain_registeration_length", None, "unavailable",
                    record.error or f"No expiry date in the registration record of {domain}")
            if record.registered:
                months = (now - record.registered).days / 30.44
                add("age_of_domain", 1 if months >= 6 else -1, "measured",
                    f"Domain registered {months:.0f} months ago (phishing if under 6 months)")
            else:
                add("age_of_domain", None, "unavailable",
                    record.error or f"No registration date in the record of {domain}")
            if record.found:
                add("Abnormal_URL", 1, "adapted",
                    f"A registration record exists for {domain} (RDAP used in place of WHOIS)")
            elif record.error:
                add("Abnormal_URL", None, "unavailable", record.error)
            else:
                add("Abnormal_URL", -1, "adapted",
                    f"No RDAP registration record found for {domain} (note: some country-code "
                    "domains do not publish RDAP data)")

        resolves = self.network.resolves(host)
        add("DNSRecord", 1 if resolves else -1, "measured",
            f"{host} {'has' if resolves else 'has no'} DNS record")

        port = parts.port
        bad_port = port is not None and port not in (80, 443)
        add("port", -1 if bad_port else 1, "adapted",
            (f"URL uses non-standard port {port}" if bad_port else "URL uses the standard port")
            + " (the original rule scanned the server's open ports; we only read the URL)")
        token = "https" in host.lower()
        add("HTTPS_token", -1 if token else 1, "measured",
            f"Host name {'contains' if token else 'does not contain'} the token 'https'")
        add("Redirect", 1 if fetch.redirects >= 2 else 0, "adapted",
            f"{fetch.redirects} HTTP redirect(s) (dataset codes 0 for at most one, 1 for more)")

        # ---- page content ----
        if fetch.ok and fetch.html:
            out.extend(self._page_indicators(fetch))
        else:
            reason = fetch.error or "Page returned no HTML"
            for feature in PAGE_FEATURES:
                add(feature, None, "unavailable", f"Page content not available ({reason})")

        # ---- external reputation sources that no longer exist ----
        for feature, why in NOT_MEASURABLE.items():
            add(feature, None, "unavailable", why)

        order = {f: i for i, f in enumerate(_FEATURE_ORDER)}
        out.sort(key=lambda i: order[i.feature])
        return UrlAnalysis(url=url, final_url=fetch.final_url, redirects=fetch.redirects,
                           page_fetched=fetch.ok, fetch_error=fetch.error, indicators=out)

    def _page_indicators(self, fetch: FetchResult) -> list[Indicator]:
        html, base = fetch.html, fetch.final_url
        own = registered_domain(urlsplit(base).hostname or "")
        p = _PageParser()
        try:
            p.feed(html)
        except Exception:  # malformed HTML: keep whatever was parsed
            pass
        out = []

        ext_fav = [f for f in p.favicons if _is_external(f, base, own)]
        out.append(Indicator("Favicon", -1 if ext_fav else 1, "measured",
                             f"{len(p.favicons)} favicon link(s), {len(ext_fav)} from another domain"))

        ext_obj = sum(_is_external(s, base, own) for s in p.objects)
        share = _share(ext_obj, len(p.objects))
        out.append(Indicator("Request_URL", 1 if share < 0.22 else -1, "measured",
                             f"{ext_obj} of {len(p.objects)} images/media load from other domains "
                             f"({share:.0%}; phishing from 22%)"))

        def unsafe_anchor(href: str) -> bool:
            h = href.strip().lower()
            return (h in ("", "#") or h.startswith("#") or h.startswith("javascript:")
                    or _is_external(href, base, own))
        bad = sum(unsafe_anchor(a) for a in p.anchors)
        share = _share(bad, len(p.anchors))
        out.append(Indicator("URL_of_Anchor", 1 if share < 0.31 else (0 if share <= 0.67 else -1), "measured",
                             f"{bad} of {len(p.anchors)} links are empty, '#', JavaScript or to another "
                             f"domain ({share:.0%}; <31% legitimate, 31-67% suspicious)"))

        ext_tags = sum(_is_external(s, base, own) for s in p.tag_links)
        share = _share(ext_tags, len(p.tag_links))
        out.append(Indicator("Links_in_tags", 1 if share < 0.17 else (0 if share <= 0.81 else -1), "measured",
                             f"{ext_tags} of {len(p.tag_links)} meta/script/link tags point to other domains "
                             f"({share:.0%}; <17% legitimate, 17-81% suspicious)"))

        sfh, why = 1, "No form, or forms submit to the same domain"
        for action in p.forms:
            a = (action or "").strip().lower()
            if a in ("", "about:blank"):
                sfh, why = -1, "A form has an empty or about:blank action"
                break
            if _is_external(action or "", base, own) and sfh == 1:
                sfh, why = 0, "A form submits to another domain"
        out.append(Indicator("SFH", sfh, "measured", f"{len(p.forms)} form(s). {why}"))

        mail = any((a or "").strip().lower().startswith("mailto:") for a in p.forms) or \
            bool(re.search(r"\bmail\s*\(", html))
        out.append(Indicator("Submitting_to_email", -1 if mail else 1, "measured",
                             "A form submits through mailto: or mail()" if mail
                             else "No form submits by e-mail"))

        mouse = bool(re.search(r"onmouseover\s*=\s*[\"'][^\"']*window\.status", html, re.I))
        out.append(Indicator("on_mouseover", -1 if mouse else 1, "measured",
                             "onMouseOver rewrites the status bar" if mouse
                             else "No status-bar rewriting on mouse-over"))

        right = bool(re.search(r"event\.button\s*==+\s*2", html))
        out.append(Indicator("RightClick", -1 if right else 1, "measured",
                             "Script blocks the right mouse button" if right else "Right click not blocked"))

        popup = bool(re.search(r"\bprompt\s*\(", html))
        out.append(Indicator("popUpWidnow", -1 if popup else 1, "adapted",
                             "Script opens a prompt() asking for text input" if popup
                             else "No pop-up asking for text input (detected via prompt())"))

        hidden = [f for f in p.iframes
                  if f.get("frameborder", "") == "0" and (
                      f.get("width") in ("0", "1") or f.get("height") in ("0", "1")
                      or re.search(r"display\s*:\s*none|visibility\s*:\s*hidden", f.get("style", ""), re.I))]
        out.append(Indicator("Iframe", -1 if hidden else 1, "adapted",
                             f"{len(p.iframes)} iframe(s), {len(hidden)} invisible (borderless and hidden). "
                             "Visible iframes are normal on today's web, so only invisible ones count"))
        return out


_FEATURE_ORDER = (
    "having_IP_Address", "URL_Length", "Shortining_Service", "having_At_Symbol",
    "double_slash_redirecting", "Prefix_Suffix", "having_Sub_Domain", "SSLfinal_State",
    "Domain_registeration_length", "Favicon", "port", "HTTPS_token", "Request_URL",
    "URL_of_Anchor", "Links_in_tags", "SFH", "Submitting_to_email", "Abnormal_URL", "Redirect",
    "on_mouseover", "RightClick", "popUpWidnow", "Iframe", "age_of_domain", "DNSRecord",
    "web_traffic", "Page_Rank", "Google_Index", "Links_pointing_to_page", "Statistical_report",
)
