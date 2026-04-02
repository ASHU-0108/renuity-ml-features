# contracts/schema.py
"""
Agreed input/output field names between ML team and API team.
Both sides must use these exact names — no exceptions.

Input field names match the ML team's DataFrame column names.
The API pipeline maps its CamelCase record keys to these same logical fields.
"""

# Input fields consumed by transformation functions (ML DataFrame column names)
INPUT_FIELDS = [
    # Azure / Trestle enrichment
    "azure_credit_filter_v_20_debug",
    "azure_credit_filter_v_20_trestle_city",
    "azure_credit_filter_v_20_trestle_email",
    "azure_credit_filter_v_20_trestle_first_name",
    "azure_credit_filter_v_20_trestle_link_to_phone_start_date",
    # TrustedForm
    "trustedform_user_agent",
    "trustedform_latitude",
    "trustedform_longitude",
    "trustedform_page_url",
    "trustedform_time_zone",
    # ZIP centroid (from zip_codes.com lookup)
    "zip_codescom_lookup_latitude",
    "zip_codescom_lookup_longitude",
    # Lead submission
    "submission_timestamp",
    "state",
    "zip",
    "lp_city",
    "first_name",
    "email",
    "comments",
    # Google tracking IDs
    "google_ad_group_id",
    "google_adwords_id",
    "google_creative_id",
    "google_form_id",
]

# Output fields produced by transformation functions
OUTPUT_FIELDS = [
    # Temporal
    "submission_local_hour",
    "months_since_phone_linked",
    # Identity / ZIP matches
    "zip_match",
    "city_match",
    "email_match",
    "first_name_match",
    # Geo
    "distance_from_zip_centroid_km",
    "timezone_match",
    "is_non_us_timezone",
    "zip_timezone",
    # URL
    "page_root_domain",
    # User agent — device / OS
    "device_type",
    "os_name",
    "os_version",
    "device_model",
    # User agent — app / browser
    "app_source",
    "is_in_app_browser",
    "is_facebook",
    "is_instagram",
    "is_webview",
    "browser_name",
    "browser_version",
    "browser_language",
    # Credit
    "experian_creditscore",
    "versium_creditscore",
    "versium_creditrating",
    # Comments
    "commentlength",
    "commentpresent",
]
