"""URL analysis: the published indicator rules, adapted rules, unavailable indicators and URL safety."""
from datetime import timedelta

import pytest

from networksecurity.url_analysis.extractor import (
    NOT_MEASURABLE,
    PAGE_FEATURES,
    UrlFeatureExtractor,
    is_ip_host,
    normalise_url,
)
from networksecurity.url_analysis.network import (
    DomainRecord,
    FetchResult,
    LiveNetwork,
    UnsafeURLError,
    parse_rdap,
)
from url_fakes import NOW, FakeNetwork, legit_network, phishing_network

ALL_30 = 30


def analyse(network, url):
    return UrlFeatureExtractor(network).analyse(url, now=NOW)


def values(analysis):
    return analysis.features


def test_legitimate_page_gets_legitimate_codes():
    url = "https://www.example.com/"
    a = analyse(legit_network(url), url)
    v = values(a)
    assert len(a.indicators) == ALL_30
    expected = {
        "having_IP_Address": 1, "URL_Length": 1, "Shortining_Service": 1, "having_At_Symbol": 1,
        "double_slash_redirecting": 1, "Prefix_Suffix": 1, "having_Sub_Domain": 1, "SSLfinal_State": 1,
        "Domain_registeration_length": 1, "Favicon": 1, "port": 1, "HTTPS_token": 1, "Request_URL": 1,
        "URL_of_Anchor": 1, "Links_in_tags": 1, "SFH": 1, "Submitting_to_email": 1, "Abnormal_URL": 1,
        "Redirect": 0, "on_mouseover": 1, "RightClick": 1, "popUpWidnow": 1, "Iframe": 1,
        "age_of_domain": 1, "DNSRecord": 1,
    }
    assert {k: v[k] for k in expected} == expected
    assert a.unavailable == list(NOT_MEASURABLE)
    assert a.as_dict()["measured_count"] == 25


def test_phishing_style_page_gets_phishing_codes():
    url = "http://198.51.100.7/secure-update@paypal.com//account/verify/index.php?session=1234567890abcdef"
    a = analyse(phishing_network(url), url)
    v = values(a)
    for feature in ("having_IP_Address", "URL_Length", "having_At_Symbol", "double_slash_redirecting",
                    "SSLfinal_State", "Favicon", "Request_URL", "URL_of_Anchor", "Links_in_tags", "SFH",
                    "Submitting_to_email", "on_mouseover", "RightClick", "popUpWidnow", "Iframe",
                    "Abnormal_URL"):
        assert v[feature] == -1, feature
    # an IP host has no domain record, so these cannot be measured
    assert v["Domain_registeration_length"] is None and v["age_of_domain"] is None


@pytest.mark.parametrize("length,code", [(53, 1), (54, 0), (75, 0), (76, -1)])
def test_url_length_thresholds(length, code):
    base = "http://www.example.com/"
    url = base + "a" * (length - len(base))
    assert len(url) == length
    assert values(analyse(FakeNetwork(), url))["URL_Length"] == code


@pytest.mark.parametrize("host,code", [
    ("www.example.com", 1), ("example.com", 1), ("mail.example.com", 0),
    ("a.b.example.co.uk", -1), ("www.bbc.co.uk", 1),
])
def test_sub_domain_rule_uses_the_public_suffix_list(host, code):
    assert values(analyse(FakeNetwork(), f"http://{host}/"))["having_Sub_Domain"] == code


@pytest.mark.parametrize("url,feature,code", [
    ("https://bit.ly/abc", "Shortining_Service", -1),
    ("http://my-bank-login.com/", "Prefix_Suffix", -1),
    ("http://https-paypal.com.example.org/", "HTTPS_token", -1),
    ("http://www.example.com:8080/", "port", -1),
    ("http://www.example.com:443/", "port", 1),
])
def test_address_bar_rules(url, feature, code):
    assert values(analyse(FakeNetwork(), url))[feature] == code


def test_redirects_ssl_and_unresolved_dns():
    url = "http://www.example.com/"
    page = FetchResult(url, "https://www.example.com/home", redirects=2, status_code=200,
                       html="<html></html>", tls_verified=False)
    net = FakeNetwork(pages={url: page}, unresolved={"www.example.com"})
    v = values(analyse(net, url))
    assert v["Redirect"] == 1
    assert v["SSLfinal_State"] == 0  # HTTPS with an untrusted certificate
    assert v["DNSRecord"] == -1


def test_young_domain_that_expires_soon():
    url = "https://www.example.com/"
    net = legit_network(url)
    net.records["example.com"] = DomainRecord(found=True, registered=NOW - timedelta(days=40),
                                              expires=NOW + timedelta(days=100))
    v = values(analyse(net, url))
    assert v["age_of_domain"] == -1 and v["Domain_registeration_length"] == -1


def test_unreachable_page_leaves_page_indicators_unknown():
    a = analyse(FakeNetwork(), "https://www.example.com/")
    assert not a.page_fetched
    assert set(PAGE_FEATURES) | set(NOT_MEASURABLE) | {"SSLfinal_State"} <= set(a.unavailable)
    assert all(i.status == "unavailable" for i in a.indicators if i.value is None)


def test_every_indicator_has_status_and_evidence():
    url = "https://www.example.com/"
    for ind in analyse(legit_network(url), url).indicators:
        assert ind.status in ("measured", "adapted", "unavailable")
        assert ind.evidence


def test_unsafe_urls_are_refused():
    with pytest.raises(UnsafeURLError):
        analyse(FakeNetwork(), "ftp://example.com/file")
    with pytest.raises(UnsafeURLError):
        analyse(FakeNetwork(blocked={"intranet.local"}), "http://intranet.local/")


@pytest.mark.parametrize("url", ["http://127.0.0.1/", "http://10.0.0.5/", "http://192.168.1.1/",
                                 "http://169.254.169.254/latest/meta-data", "http://[::1]/",
                                 "file:///etc/passwd", "javascript:alert(1)"])
def test_live_network_refuses_private_and_non_web_urls(url):
    with pytest.raises(UnsafeURLError):
        LiveNetwork().check_url(url)


def test_url_normalisation_and_ip_detection():
    assert normalise_url("  example.com ") == "http://example.com"
    with pytest.raises(ValueError):
        normalise_url("   ")
    assert is_ip_host("192.168.0.1") and is_ip_host("0x7f.0x0.0x0.0x1") and is_ip_host("3232235777")
    assert is_ip_host("[2001:db8::1]")
    assert not is_ip_host("163.com") and not is_ip_host("example.com")


def test_rdap_parsing():
    record = parse_rdap({"events": [
        {"eventAction": "registration", "eventDate": "1997-09-15T04:00:00Z"},
        {"eventAction": "expiration", "eventDate": "2028-09-14T04:00:00Z"},
        {"eventAction": "last changed", "eventDate": "not-a-date"},
    ]})
    assert record.found and record.registered.year == 1997 and record.expires.year == 2028
    assert parse_rdap({}).registered is None
