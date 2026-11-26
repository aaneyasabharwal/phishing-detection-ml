# URL datasets

Data for the URL model (`networksecurity/url_model/`). The original UCI indicator dataset in
`Network_Data/phisingData.csv` is unchanged.

## phiusiil_urls.csv.gz

The `URL` and `label` columns of the PhiUSIIL Phishing URL Dataset (235,795 URLs; label 1 =
legitimate, 0 = phishing; the pipeline encodes phishing as 1).

* Source: A. Prasad and S. Chandra, *PhiUSIIL Phishing URL (Website)*, UCI Machine Learning
  Repository, https://archive.ics.uci.edu/dataset/967. Paper: "PhiUSIIL: A diverse security
  profile empowered phishing URL detection framework based on similarity index and incremental
  learning", *Computers & Security* 136, 103545, 2024, https://doi.org/10.1016/j.cose.2023.103545.
* Licence: CC BY 4.0. Only the two columns above are redistributed here.
* Downloaded 2026-11-27 from
  `https://archive.ics.uci.edu/static/public/967/phiusiil+phishing+url+dataset.zip`
  (SHA-256 `0a639fd03aea6308c5b1c10c92aa23c2ce1505447a9137271865cd0badc9a59a`).

Known bias, checked before training: every legitimate URL is a bare homepage
(`https://www.<domain>`, no path), while phishing URLs often have paths and sub-domains. The
URL model therefore uses only the site name (registered domain), never the scheme, `www.`,
sub-domains or path. See the project report for the full analysis.

## tranco_top10k_947P2.csv

The 10,000 highest-ranked domains of the Tranco list with ID **947P2** (rank, domain), used
as an allowlist of well-known sites.

* Source: https://tranco-list.eu/list/947P2 (full list of 1,000,000 domains, SHA-256
  `6188a23d4432ecc49857edf07f6a492144f7e01480b3e9060f1dfcab6559e5cd`).
* Reference: V. Le Pochat, T. Van Goethem, S. Tajalizadehkhoob, M. Korczyński and W. Joosen,
  "Tranco: A research-oriented top sites ranking hardened against manipulation", *NDSS* 2019.
