"""Request/response models for the API, generated from data_schema/schema.yaml.

Each of the 30 indicators is a Literal of its allowed codes, so FastAPI rejects any
other value (or a missing/extra field) with a 422 error before the model is called.
"""
from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, create_model

from networksecurity.components.data_validation import DataSchema

_SCHEMA = DataSchema.load()

FEATURE_GROUPS = {
    "Address bar": ["having_IP_Address", "URL_Length", "Shortining_Service", "having_At_Symbol",
                    "double_slash_redirecting", "Prefix_Suffix", "having_Sub_Domain",
                    "SSLfinal_State", "Domain_registeration_length", "Favicon", "port",
                    "HTTPS_token"],
    "Abnormal content": ["Request_URL", "URL_of_Anchor", "Links_in_tags", "SFH",
                         "Submitting_to_email", "Abnormal_URL"],
    "HTML and JavaScript": ["Redirect", "on_mouseover", "RightClick", "popUpWidnow", "Iframe"],
    "Domain reputation": ["age_of_domain", "DNSRecord", "web_traffic", "Page_Rank",
                          "Google_Index", "Links_pointing_to_page", "Statistical_report"],
}

FEATURE_DESCRIPTIONS = {
    "having_IP_Address": "URL uses an IP address instead of a domain name",
    "URL_Length": "Length of the URL (long URLs hide the real domain)",
    "Shortining_Service": "URL uses a shortening service (e.g. bit.ly)",
    "having_At_Symbol": "URL contains '@' (browser ignores text before it)",
    "double_slash_redirecting": "'//' appears after the protocol (redirect)",
    "Prefix_Suffix": "Domain contains '-' (e.g. paypal-secure.com)",
    "having_Sub_Domain": "Number of sub-domains (dots in the host name)",
    "SSLfinal_State": "HTTPS certificate: trusted issuer and age",
    "Domain_registeration_length": "Domain registered for a short period",
    "Favicon": "Favicon loaded from another domain",
    "port": "Non-standard ports open",
    "HTTPS_token": "'https' appears inside the domain name",
    "Request_URL": "Share of objects (images, scripts) loaded from other domains",
    "URL_of_Anchor": "Share of links pointing to other domains or nowhere",
    "Links_in_tags": "Share of meta, script and link tags pointing to other domains",
    "SFH": "Form handler is empty, 'about:blank' or another domain",
    "Submitting_to_email": "Form submits to an e-mail address (mailto:)",
    "Abnormal_URL": "Host name not found in the WHOIS record",
    "Redirect": "Number of redirects when the page loads",
    "on_mouseover": "Status bar changed on mouse-over (hides real link)",
    "RightClick": "Right-click is disabled",
    "popUpWidnow": "Pop-up window asks for personal information",
    "Iframe": "Invisible iframe is used",
    "age_of_domain": "Domain age (young domains are suspicious)",
    "DNSRecord": "Domain has a DNS record",
    "web_traffic": "Website popularity (Alexa traffic rank)",
    "Page_Rank": "Google PageRank of the page",
    "Google_Index": "Page is indexed by Google",
    "Links_pointing_to_page": "Number of external links pointing to the page",
    "Statistical_report": "Host appears in phishing statistics reports",
}

assert set(sum(FEATURE_GROUPS.values(), [])) == set(_SCHEMA.feature_columns)


def _feature_model() -> type[BaseModel]:
    fields: dict[str, Any] = {}
    for name in _SCHEMA.feature_columns:
        codes = _SCHEMA.allowed_values[name]
        fields[name] = (Literal[codes], Field(description=f"{FEATURE_DESCRIPTIONS[name]}. "
                                                         f"Allowed codes: {list(codes)}"))
    return create_model("WebsiteFeatures", __config__=ConfigDict(extra="forbid"), **fields)


WebsiteFeatures = _feature_model()


class BatchRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    records: list[WebsiteFeatures] = Field(min_length=1, max_length=1000)  # type: ignore[valid-type]


class UrlRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    url: str = Field(min_length=1, max_length=2048, examples=["https://www.wikipedia.org/"])


class Contribution(BaseModel):
    feature: str
    value: int
    shap: float
    direction: str


class Explanation(BaseModel):
    method: str
    output_units: str
    base_value: float
    model_output: float
    top_phishing_factors: list[Contribution]
    top_legitimate_factors: list[Contribution]
    contributions: list[Contribution]
    note: str


class PredictionResponse(BaseModel):
    prediction: Literal["phishing", "legitimate"]
    label: Literal[0, 1]
    is_phishing: bool
    phishing_probability: float = Field(description="Calibrated probability of phishing")
    confidence: float
    threshold: float
    model_version: str
    explanation: Explanation | None = None


class BatchResponse(BaseModel):
    model_version: str
    count: int
    phishing_count: int
    predictions: list[PredictionResponse]
