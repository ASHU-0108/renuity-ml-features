# renuity-ml-features

Shared feature engineering library for Renuity ML Lead Scoring.
Single canonical function used by both the API team and ML team — guarantees zero training/serving skew.

## Installation

```bash
pip install renuity-ml-features
```

## Structure

```
renuity-ml-features/
├── renuity_ml_features/
│   ├── constants.py          # Regexes, STATE_TZ map, US_TIMEZONES
│   └── pipeline/
│       ├── batch.py          # transform_batch(df) — all feature logic
│       └── __init__.py       # exports: transform_batch, record_to_dict
├── tests/
│   └── conftest.py           # Shared 4-row sample_df fixture
├── parity_check.py           # Smoke test — run manually to validate output
├── setup.py
└── CHANGELOG.md
```

## Usage

### ML Team (batch)

```python
import pandas as pd
from renuity_ml_features.pipeline import transform_batch

df = pd.read_csv("leads.csv")
df = transform_batch(df)
# All 29 feature columns added to df
```

### API Team (single record)

```python
import pandas as pd
from renuity_ml_features.pipeline import transform_batch, record_to_dict

# record must already have snake_case keys (same as ML team columns)
out = transform_batch(pd.DataFrame([record]))

# Get JSON-safe dict (nan/pd.NA → None)
result = record_to_dict(out.iloc[0])
```

## Output Columns (29)

| Group | Columns |
|---|---|
| Temporal | `submission_local_hour`, `day_of_week` |
| Identity matches | `zip_match`, `city_match`, `email_match`, `first_name_match` |
| Geo | `distance_from_zip_centroid_km`, `timezone_match`, `is_non_us_timezone`, `zip_timezone` |
| URL | `page_root_domain` |
| Device / OS | `device_type`, `os_name`, `os_version`, `device_model` |
| App / Browser | `app_source`, `is_in_app_browser`, `is_facebook`, `is_instagram`, `is_webview`, `browser_name`, `browser_version`, `browser_language` |
| Credit | `experian_creditscore`, `versium_creditscore`, `versium_creditrating` |
| Comments | `commentlength`, `commentpresent` |
| Phone | `months_since_phone_linked` |

## Smoke Test

```bash
python parity_check.py
```

## Versioning

- patch (0.x.y) → bug fix, no logic change
- minor (0.x.0) → new feature or logic update
- major (x.0.0) → breaking change
