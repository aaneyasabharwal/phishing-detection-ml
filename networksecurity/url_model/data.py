"""Load the PhiUSIIL URLs and turn them into one labelled row per site.

Cleaning steps (each counted in the returned summary):
1. URLs that cannot be parsed into an http(s) host are dropped.
2. URLs are grouped by site; a site appears once, so the same site can never be in both
   training and test data (the URL-level equivalent of the duplicate problem in the UCI data).
3. Sites with both labels are dropped.
4. Phishing "sites" with many phishing URLs are hosting platforms whose own domain is not the
   attacker's (google.com via Forms/Sites, weebly.com, ipfs.io, windows.net storage ...); they
   are dropped from training because labelling the platform itself phishing is wrong.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path

import pandas as pd

from networksecurity.config import REPO_ROOT
from networksecurity.url_model.sites import parse_url

PHISHING, LEGITIMATE = 1, 0


@dataclass
class SiteDataSummary:
    urls: int
    unparseable_urls: int
    sites: int
    conflicting_sites: int
    platform_sites_dropped: int
    platform_examples: list[str] = field(default_factory=list)
    clean_sites: int = 0
    phishing_share: float = 0.0

    def as_dict(self) -> dict:
        return asdict(self)


def resolve(path: str | Path) -> Path:
    p = Path(path)
    return p if p.is_absolute() else REPO_ROOT / p


def load_urls(path: str | Path) -> pd.DataFrame:
    """Columns: url, y (1 = phishing). PhiUSIIL codes label 1 = legitimate, 0 = phishing."""
    raw = pd.read_csv(resolve(path), usecols=["URL", "label"], encoding_errors="replace")
    if not set(raw["label"].unique()) <= {0, 1}:
        raise ValueError("Unexpected label values in the URL dataset")
    return pd.DataFrame({"url": raw["URL"].astype(str), "y": (1 - raw["label"]).astype(int)})


def _site_or_none(url: str) -> str | None:
    try:
        return parse_url(url).site
    except ValueError:
        return None


def build_sites(urls: pd.DataFrame, min_platform_urls: int) -> tuple[pd.DataFrame, SiteDataSummary]:
    df = urls.assign(site=urls["url"].map(_site_or_none))
    unparseable = int(df["site"].isna().sum())
    df = df.dropna(subset=["site"])
    grouped = df.groupby("site")["y"].agg(["mean", "size"])
    conflicting = (grouped["mean"] > 0) & (grouped["mean"] < 1)
    platforms = (grouped["mean"] == 1) & (grouped["size"] >= min_platform_urls)
    clean = grouped[~conflicting & ~platforms]
    sites = pd.DataFrame({"site": clean.index, "y": clean["mean"].astype(int).values,
                          "n_urls": clean["size"].values}).sort_values("site").reset_index(drop=True)
    summary = SiteDataSummary(
        urls=len(urls), unparseable_urls=unparseable, sites=len(grouped),
        conflicting_sites=int(conflicting.sum()), platform_sites_dropped=int(platforms.sum()),
        platform_examples=list(grouped[platforms].sort_values("size", ascending=False).index[:15]),
        clean_sites=len(sites), phishing_share=round(float(sites["y"].mean()), 4),
    )
    return sites, summary
