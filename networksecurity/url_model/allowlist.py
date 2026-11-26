"""Allowlist of well-known sites from the Tranco top-sites ranking.

A domain-name model cannot tell google.com from google-docs-share.xyz reliably, because
brand names appear mostly inside phishing domains. Real systems therefore trust a list of
well-known sites. The rule here is deliberately narrow, because phishing is often hosted ON
popular platforms (Google Sites/Forms, Weebly, Square, cloud storage, URL shorteners):

* the site is in the top N of the pinned Tranco list (N = 10,000 by default);
* the link points at the bare site or www.<site> only, not at another sub-domain
  (sites.google.com, xyz.square.site are not covered);
* the site is not a URL shortener or redirect service;
* the link does not carry another URL in its query string (google.com/url?q=...).

Measured on PhiUSIIL, this trusts 0.12% of phishing URLs (mostly redirect links and
probable label noise) while covering the most visited legitimate sites.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from networksecurity.url_analysis.extractor import SHORTENERS
from networksecurity.url_model.sites import SiteParts, has_embedded_url

REDIRECT_SERVICES = SHORTENERS | frozenset({
    "forms.gle", "g.co", "goo.su", "lnkd.in", "linktr.ee", "t.me", "wa.me", "page.link",
    "rebrand.ly", "shorturl.at", "tiny.one", "tinyurl.com", "urlz.fr",
})


@dataclass
class AllowlistDecision:
    allowed: bool
    rank: int | None
    reason: str


class TopSites:
    def __init__(self, path: Path, top_n: int = 10_000):
        table = pd.read_csv(path)
        table = table[table["rank"] <= top_n]
        self.ranks = dict(zip(table["domain"].str.lower(), table["rank"].astype(int)))
        self.top_n = top_n
        self.source = Path(path).name

    def rank(self, site: str) -> int | None:
        return self.ranks.get(site.lower())

    def check(self, parts: SiteParts) -> AllowlistDecision:
        rank = self.rank(parts.site)
        if rank is None:
            return AllowlistDecision(False, None, f"{parts.site} is not in the top {self.top_n:,} sites")
        if parts.site in REDIRECT_SERVICES:
            return AllowlistDecision(False, rank, f"{parts.site} is a link shortener or redirect "
                                     "service, so the destination is unknown")
        if parts.host not in (parts.site, f"www.{parts.site}"):
            return AllowlistDecision(False, rank, f"{parts.host} is a sub-domain of {parts.site}; "
                                     "popular platforms also host user content, so only the main "
                                     "site is trusted")
        if has_embedded_url(parts.url):
            return AllowlistDecision(False, rank, "The link carries another URL in its query "
                                     "string (a redirect)")
        return AllowlistDecision(True, rank, f"{parts.site} is a well-known site (Tranco rank "
                                 f"{rank:,} of the top {self.top_n:,})")
