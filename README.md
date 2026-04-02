# renuity-ml-features

Shared feature engineering library for Renuity ML Lead Scoring.
Guarantees 100% parity between model training and live API scoring.

## Structure
```
renuity-ml-features/
├── transformations/     # Pure Python functions — no pandas, no framework deps
│   ├── geo.py           # Haversine distance, timezone match
│   ├── user_agent.py    # Device, OS, browser, app source parsing
│   ├── credit.py        # Experian/Versium extraction, credit rating
│   ├── datetime.py      # Submission hour, months since linked
│   ├── text.py          # Root domain extraction
│   ├── comments.py      # Comment length and presence
│   └── questions.py     # Question field mapping
├── pipeline/
│   ├── batch.py         # ML team — pandas DataFrame pipeline
│   └── record.py        # API team — pure Python dict pipeline
├── contracts/
│   └── schema.py        # Agreed input/output field names
├── tests/               # Unit tests for all transformation functions
├── CHANGELOG.md
└── setup.py
```

## Usage

### API (single record)
```python
from renuity_ml_features.pipeline.record import transform_record
enriched = transform_record(lead_dict, district_lookup, lp_source_lookup, question_mapping)
```

### ML Training (batch)
```python
from renuity_ml_features.pipeline.batch import transform_batch
enriched_df = transform_batch(df)
```

## Versioning
- patch (1.0.x) → bug fix, no logic change
- minor (1.x.0) → new feature, backward compatible
- major (x.0.0) → breaking change, API must update