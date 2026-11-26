"""URL model building blocks: site parsing, allowlist rules, data cleaning, threshold choice."""
import numpy as np
import pandas as pd
import pytest

from conftest import REPO_ROOT
from networksecurity.url_model.allowlist import TopSites
from networksecurity.url_model.data import build_sites, load_urls
from networksecurity.url_model.model import SiteVectorizer
from networksecurity.url_model.sites import has_embedded_url, parse_url, site_name, site_tokens
from networksecurity.url_model.train import choose_threshold

TOP = REPO_ROOT / "Network_Data" / "url_dataset" / "tranco_top10k_947P2.csv"


@pytest.mark.parametrize("url,site,name", [
    ("https://www.paypal.com/signin", "paypal.com", "paypal"),
    ("paypal.com", "paypal.com", "paypal"),
    ("https://secure-paypal.web.app/login", "secure-paypal.web.app", "secure-paypal"),
    ("http://login.bank.example.co.uk/x?y=1", "example.co.uk", "example"),
    ("http://198.51.100.7/admin", "198.51.100.7", "198.51.100.7"),
])
def test_site_is_the_registered_domain_including_private_suffixes(url, site, name):
    parts = parse_url(url)
    assert parts.site == site and parts.name == name


def test_scheme_www_subdomain_and_path_do_not_change_the_site():
    sites = {parse_url(u).site for u in ["https://www.x-shop.com", "http://x-shop.com/a/b?c=d",
                                         "https://login.x-shop.com/", "x-shop.com"]}
    assert sites == {"x-shop.com"}


def test_unscorable_urls_raise():
    for bad in ["", "   ", "ftp://example.com", "javascript:alert(1)", "http:///nohost"]:
        with pytest.raises(ValueError):
            parse_url(bad)


def test_tokens_and_name_helpers():
    assert site_name("secure-paypal.web.app") == "secure-paypal"
    assert site_name("10.0.0.1") == "<ip>"
    assert site_tokens("secure-paypal.web.app") == ["tld=web.app", "hosting_platform"]
    assert site_tokens("example.co.uk") == ["tld=co.uk"]
    assert has_embedded_url("https://www.google.com/url?q=https://evil.example/")
    assert not has_embedded_url("https://www.google.com/search?q=cats")


def test_allowlist_rules():
    top = TopSites(TOP, 10_000)
    assert top.check(parse_url("https://www.google.com/")).allowed
    assert top.check(parse_url("google.com")).allowed
    assert not top.check(parse_url("https://sites.google.com/view/x")).allowed      # sub-domain
    assert not top.check(parse_url("https://www.google.com/url?q=https://x.y")).allowed  # redirect
    assert not top.check(parse_url("https://bit.ly/abc")).allowed if top.rank("bit.ly") else True
    assert not top.check(parse_url("https://paypal-login-verify.com")).allowed      # not listed
    assert TopSites(TOP, 1).check(parse_url("https://www.cloudflare.com")).allowed is False


def test_build_sites_drops_conflicts_and_hosting_platforms():
    urls = pd.DataFrame({
        "url": ["https://www.a.com", "http://a.com/login",          # conflicting site
                "https://www.good.org", "http://bad-shop.xyz/p",
                *[f"https://u{i}.platform.com/x" for i in range(5)]],  # phishing-only platform
        "y": [0, 1, 0, 1, *[1] * 5],
    })
    sites, summary = build_sites(urls, min_platform_urls=5)
    assert set(sites["site"]) == {"good.org", "bad-shop.xyz"}
    assert summary.conflicting_sites == 1 and summary.platform_sites_dropped == 1
    assert summary.platform_examples == ["platform.com"]


def test_dataset_file_labels_are_recoded_to_phishing_is_one():
    urls = load_urls("Network_Data/url_dataset/phiusiil_urls.csv.gz")
    assert len(urls) == 235_795 and set(urls["y"]) == {0, 1}
    assert urls["y"].sum() == 100_945   # PhiUSIIL label 0 (phishing) -> 1


def test_vectorizer_is_deterministic_and_named():
    sites = ["paypal-login.xyz", "example.com", "secure-paypal.web.app", "shop.co.uk"] * 3
    vec = SiteVectorizer(min_df=1).fit(sites)
    a, b = vec.transform(sites), vec.transform(sites)
    assert (a != b).nnz == 0
    names = list(vec.get_feature_names_out())
    assert "tld=web.app" in names and any(n.startswith("name contains") for n in names)


def test_threshold_is_chosen_on_validation_f1():
    y = np.array([0] * 70 + [1] * 30)
    p = np.r_[np.linspace(0.0, 0.3, 70), np.linspace(0.25, 0.6, 30)]
    t = choose_threshold(y, p, "validation_f1")
    assert 0.2 <= t <= 0.3
    assert choose_threshold(y, p, 0.5) == 0.5
