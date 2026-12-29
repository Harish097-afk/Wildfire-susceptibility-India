# Security Policy

## Supported Versions

Security updates, dependency patches, and cryptographic model checksums are maintained on the `main` branch.

| Version / Branch | Supported |
| :--- | :---: |
| `main` (v2.0 Hardened Pipeline) | :white_check_mark: |
| `< v2.0` (Initial unpinned release) | :x: |

## Security Architecture & Best Practices

### 1. Google Earth Engine & Cloud Credential Hygiene
- **Zero Hardcoded Cloud Identifiers:** No Google Cloud Project IDs, API keys, OAuth tokens, or service-account JSON files are hardcoded in notebooks or source files.
- **Environment-Driven Authentication:** Configure your registered Google Earth Engine project via the `GEE_PROJECT` environment variable (see `.env.example`) or Google Colab Secrets (`GEE_PROJECT`), never in committed notebook cells.
- **Widget & Session Metadata Stripping:** Interactive `ipywidgets` / `geemap` map tile tokens and Colab session URLs must be stripped prior to committing notebooks.

### 2. Safe Model Deserialization (`CWE-502` Mitigation)
- **SHA-256 Artifact Verification:** All serialized Scikit-Learn/XGBoost `.joblib` artifacts and Keras `.keras` models under `models/` are tracked in [`models/SHA256SUMS.json`](models/SHA256SUMS.json). Always verify SHA-256 digests prior to loading binary model artifacts, and never load `.joblib` files from untrusted sources.
- **Keras `safe_mode=True`:** All Keras v3 `.keras` meta-learners (`baseline_dnn_meta.keras`, `prod_dnn_meta.keras`) are loaded strictly with `tf.keras.models.load_model(..., safe_mode=True)` to disallow arbitrary `Lambda` layer deserialization.

### 3. Dependency & Frontend Hardening
- **Pinned Minimum Security Floors:** `requirements.txt` enforces CVE-patched version floors across the ML, geospatial, and HTTP stack (`tensorflow>=2.18.0`, `keras>=3.8.0`, `scikit-learn>=1.6.1`, `shapely>=2.0.6`, `urllib3>=2.2.3`, `requests>=2.32.3`, `pillow>=10.4.0`, `jinja2>=3.1.5`, `tornado>=6.4.2`, `protobuf>=5.28.3`).
- **Automated Scanning:** GitHub Actions (`.github/workflows/ci-security.yml`) and Dependabot (`.github/dependabot.yml`) continuously audit dependencies, notebook syntax, secret exposure, and model SHA-256 checksums.

## Reporting a Vulnerability

If you discover a security vulnerability, credential leak, or supply-chain issue in this repository:
1. Please **do not** open a public issue containing sensitive exploit details.
2. Report it privately via [GitHub Private Vulnerability Reporting](https://github.com/Harish097-afk/Wildfire-susceptibility-India/security/advisories/new) or contact the repository owner (@Harish097-afk).
