import pandas as pd
import json
from renuity_ml_features.pipeline.record import transform_record
from renuity_ml_features.pipeline.batch import transform_batch

# 1. Dummy data simulating an incoming lead
# This represents the raw fields your API would receive or extract before feature engineering
dummy_lead = {
    "AzureCreditFilterV20Debug": "test-exp:720-ver650 zp:10001",
    "addr_zip": "10001",
    "addr_city": "New York",
    "email": "john.doe@example.com",
    "first_name": "John",
    "AzureCreditFilterV20TrestleCity": "new york",
    "AzureCreditFilterV20TrestleEmail": "JOHN.DOE@EXAMPLE.COM",
    "AzureCreditFilterV20TrestleFirstName": "john",
    "TrustedFormUserAgent": "Mozilla/5.0 (iPhone; CPU iPhone OS 14_6 like Mac OS X) AppleWebKit/605.1.15 (KHTML, like Gecko) Version/14.0 Mobile/15E148 Safari/604.1",
    "TrustedFormLatitude": 40.7128,
    "TrustedFormLongitude": -74.0060,
    "ZipCodesComLookupLatitude": 40.7500,
    "ZipCodesComLookupLongitude": -73.9800,
    "TrustedFormTimeZone": "America/New_York",
    "addr_state": "NY",
    "submission_hour": "03-12-2026 14:30",  # MM-DD-YYYY HH:MM (UTC)
    "TrustedFormLinkToPhoneStartDate": "01-12-2026",
    "TrustedFormPageUrl": "https://landing.renuity.com/special-offer?utm=fb",
    "comments": "Looking to replace windows in my living room.",
    "search_terms": [
        {"question": "What is your project?", "answer": "Windows"},
        {"question": "How soon?", "answer": "Immediately"}
    ],
    # Other passthrough fields
    "division": "Renewal by Andersen",
    "srs_id": "12345"
}

# Lookups that the API usually passes in
district_lookup = {"10001": "NY Metro"}
lp_source_lookup = {"utm=fb": ("Facebook", "Social")}
question_mapping = {
    "What is your project?": "question_1",
    "How soon?": "question_2"
}

print("="*50)
print("1. API TEAM TEST (transform_record)")
print("="*50)

# Run the API single-record transformation
enriched_record = transform_record(
    record=dummy_lead,
    district_lookup=district_lookup,
    lp_source_lookup=lp_source_lookup,
    question_mapping=question_mapping
)

print(json.dumps(enriched_record, indent=2))
print(f"\nExtracted Credit Score (Experian): {enriched_record.get('experian_creditscore')}")
print(f"Device Type: {enriched_record.get('trustedform_device_type')}")
print(f"Distance (km): {enriched_record.get('distance_km')}")


print("\n" + "="*50)
print("2. ML TEAM TEST (transform_batch)")
print("="*50)

# Create a DataFrame with the same data, simulating a CSV load for the ML team
# Note: The batch.py expects lowercase column names natively (as per your current batch.py implementation)
# We map them here to match what batch.py expects from the db extract
df_data = [{
    "azurecreditfilterv20debug": dummy_lead["AzureCreditFilterV20Debug"],
    "addr_zip": dummy_lead["addr_zip"],
    "addr_city": dummy_lead["addr_city"],
    "email": dummy_lead["email"],
    "first_name": dummy_lead["first_name"],
    "azurecreditfilterv20trestlecity": dummy_lead["AzureCreditFilterV20TrestleCity"],
    "azurecreditfilterv20trestleemail": dummy_lead["AzureCreditFilterV20TrestleEmail"],
    "azurecreditfilterv20trestlefirstname": dummy_lead["AzureCreditFilterV20TrestleFirstName"],
    "trustedform_user_agent": dummy_lead["TrustedFormUserAgent"],
    "trustedform_latitude": dummy_lead["TrustedFormLatitude"],
    "trustedform_longitude": dummy_lead["TrustedFormLongitude"],
    "zip_codes_com_lookup_latitude": dummy_lead["ZipCodesComLookupLatitude"],
    "zip_codes_com_lookup_longitude": dummy_lead["ZipCodesComLookupLongitude"],
    "trustedform_time_zone": dummy_lead["TrustedFormTimeZone"],
    "state": dummy_lead["addr_state"],
    "submission_timestamp": dummy_lead["submission_hour"],
    "azurecreditfilterv20trestlelinktophonestartdate": dummy_lead["TrustedFormLinkToPhoneStartDate"],
    "trustedform_page_url": dummy_lead["TrustedFormPageUrl"],
    "comments": dummy_lead["comments"]
}]

df = pd.DataFrame(df_data)

# Run the ML batch transformation
enriched_batch = transform_batch(df)

# Print a few key columns to show parity
columns_to_show = [
    "experian_creditscore", "azure_city_match", "trustedform_device_type", 
    "distance_km", "submission_hour_int", "root_domain"
]

print(enriched_batch[columns_to_show].to_string())
print("\nBatch test complete! The results between single record and batch should match.")
