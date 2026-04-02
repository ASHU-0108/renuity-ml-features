# renuity_ml_features/transformations/user_agent.py
"""
User agent parsing — device, OS, browser, app source, and version details.
Pandas-only — called by pipeline/batch.py.

Validated against 73,463 unique user agent strings from production data.

Output columns
──────────────
device_type       : phone / tablet / desktop / None
os_name           : iOS / iPadOS / Android / Windows / macOS / ChromeOS / Linux / Unknown / None
os_version        : version string e.g. "18.6.2", "16", "10.0" / None
device_model      : FBDV value / Samsung SM-XXXX / iPhone / iPad / None
app_source        : Facebook / Instagram / TikTok / Snapchat / Android WebView / None
is_in_app_browser : 1 / 0 / NA
is_facebook       : 1 / 0 / NA
is_instagram      : 1 / 0 / NA
is_webview        : 1 / 0 / NA
browser_name      : Chrome / Safari / Firefox / Edge / Opera / Samsung Browser /
                    UCBrowser / Facebook / Instagram / TikTok / Snapchat / Unknown / None
browser_version   : version string / None
browser_language  : e.g. "en_US", "es_LA" (FBLC tag preferred) / None
"""

import numpy as np
import pandas as pd


def parse_user_agent(user_agent: pd.Series) -> pd.DataFrame:
    """
    Parse user agent Series into 12 structured feature columns.

    Returns pd.DataFrame with all output columns listed above.
    """
    was_null = user_agent.isna()
    ua_str   = user_agent.fillna("").astype(str)

    # ── Pre-compute masks ─────────────────────────────────────────────────
    m_iphone   = ua_str.str.contains("iPhone",                              na=False)
    m_ipad     = ua_str.str.contains("iPad",                                na=False)
    m_android  = ua_str.str.contains("Android",                             na=False)
    m_windows  = ua_str.str.contains("Windows NT",                          na=False)
    m_mac      = ua_str.str.contains("Mac OS X",                            na=False)
    m_chromeos = ua_str.str.contains("CrOS",                                na=False)
    m_linux    = (
        ua_str.str.contains(r"X11.*Linux|Linux x86_64", regex=True, na=False)
        & ~m_android
    )
    m_mobile_kw   = ua_str.str.contains("Mobile",                           na=False)
    m_fbid_phone  = ua_str.str.contains("FBID/phone",                       na=False)
    m_fbid_tablet = ua_str.str.contains("FBID/tablet",                      na=False)
    m_fb     = ua_str.str.contains(r"FBAN|FBIOS|FBAV|FB_IAB|MetaIAB",      regex=True, na=False)
    m_ig     = ua_str.str.contains("Instagram",                             na=False)
    m_tiktok = ua_str.str.contains(r"musical_ly|TikTok/|BytedanceWebview",  regex=True, na=False)
    m_snap   = ua_str.str.contains("Snapchat",                              na=False)
    m_wv     = ua_str.str.contains(r";\s*wv\b",                             regex=True, na=False)
    m_safari  = ua_str.str.contains("Safari",                               na=False)
    m_chrome  = ua_str.str.contains(r"Chrome/",                             regex=True, na=False)
    m_crios   = ua_str.str.contains("CriOS",                                na=False)
    m_firefox = ua_str.str.contains(r"Firefox/|FxiOS",                      regex=True, na=False)
    m_edge    = ua_str.str.contains(r"Edg/|EdgA/|EdgiOS",                   regex=True, na=False)
    m_opera   = ua_str.str.contains(r"OPR/|OPiOS|Opera",                    regex=True, na=False)
    m_samsung = ua_str.str.contains("SamsungBrowser",                       na=False)
    m_uc      = ua_str.str.contains(r"UCBrowser|UCWEB",                     regex=True, na=False)

    # ── device_type ───────────────────────────────────────────────────────
    device_type = pd.Series("desktop", index=ua_str.index)
    device_type[m_android & ~m_mobile_kw] = "tablet"
    device_type[m_android & m_mobile_kw]  = "phone"
    device_type[m_ipad]                   = "tablet"
    device_type[m_iphone]                 = "phone"
    device_type[m_fbid_tablet]            = "tablet"
    device_type[m_fbid_phone]             = "phone"

    # ── os_name ───────────────────────────────────────────────────────────
    os_name = pd.Series("Unknown", index=ua_str.index)
    os_name[m_linux]    = "Linux"
    os_name[m_windows]  = "Windows"
    os_name[m_mac]      = "macOS"
    os_name[m_chromeos] = "ChromeOS"
    os_name[m_android]  = "Android"
    os_name[m_iphone]   = "iOS"
    os_name[m_ipad]     = "iPadOS"

    # ── os_version ────────────────────────────────────────────────────────
    os_version = pd.Series(np.nan, index=ua_str.index, dtype=object)
    ios_ver = ua_str.str.extract(r"CPU (?:iPhone )?OS ([\d_]+)", expand=False).str.replace("_", ".", regex=False)
    os_version[(m_iphone | m_ipad) & ios_ver.notna()] = ios_ver
    and_ver = ua_str.str.extract(r"Android ([\d.]+)", expand=False)
    os_version[m_android & and_ver.notna()] = and_ver
    win_ver = ua_str.str.extract(r"Windows NT ([\d.]+)", expand=False)
    os_version[m_windows & win_ver.notna()] = win_ver
    mac_ver = ua_str.str.extract(r"Mac OS X ([\d_]+)", expand=False).str.replace("_", ".", regex=False)
    os_version[m_mac & ~m_ipad & ~m_iphone & mac_ver.notna()] = mac_ver

    # ── device_model ──────────────────────────────────────────────────────
    device_model = pd.Series(np.nan, index=ua_str.index, dtype=object)
    fbdv      = ua_str.str.extract(r"FBDV/([^;]+)", expand=False).str.strip()
    samsung_m = ua_str.str.extract(r";\s*(SM-[A-Z0-9]+)\b", expand=False)
    ipad_m    = ua_str.str.extract(r"(iPad[\w,]+)", expand=False)
    device_model[fbdv.notna()]                                               = fbdv
    device_model[fbdv.isna() & samsung_m.notna()]                           = samsung_m
    device_model[fbdv.isna() & samsung_m.isna() & m_iphone]                 = "iPhone"
    device_model[fbdv.isna() & samsung_m.isna() & m_ipad & ipad_m.notna()] = ipad_m
    device_model[fbdv.isna() & samsung_m.isna() & m_ipad & ipad_m.isna()]  = "iPad"

    # ── app_source ────────────────────────────────────────────────────────
    app_source = pd.Series("None", index=ua_str.index)
    app_source[m_wv & ~m_fb & ~m_ig & ~m_tiktok & ~m_snap] = "Android WebView"
    app_source[m_tiktok] = "TikTok"
    app_source[m_snap]   = "Snapchat"
    app_source[m_fb]     = "Facebook"
    app_source[m_ig]     = "Instagram"

    # ── boolean flags ─────────────────────────────────────────────────────
    def _bool_flag(mask):
        s = mask.astype("Int8")
        s[was_null] = pd.NA
        return s

    is_in_app_browser = _bool_flag(m_fb | m_ig | m_tiktok | m_snap | m_wv)
    is_facebook       = _bool_flag(m_fb)
    is_instagram      = _bool_flag(m_ig)
    is_webview        = _bool_flag(m_wv | m_fb)

    # ── browser_name ──────────────────────────────────────────────────────
    browser_name = pd.Series("Unknown", index=ua_str.index)
    browser_name[m_safari]           = "Safari"
    browser_name[m_chrome & ~m_edge] = "Chrome"
    browser_name[m_crios]            = "Chrome"
    browser_name[m_samsung]          = "Samsung Browser"
    browser_name[m_uc]               = "UCBrowser"
    browser_name[m_firefox]          = "Firefox"
    browser_name[m_opera]            = "Opera"
    browser_name[m_edge]             = "Edge"
    browser_name[m_tiktok]           = "TikTok"
    browser_name[m_snap]             = "Snapchat"
    browser_name[m_fb & ~m_ig]       = "Facebook"
    browser_name[m_ig]               = "Instagram"

    # ── browser_version ───────────────────────────────────────────────────
    browser_version = pd.Series(np.nan, index=ua_str.index, dtype=object)
    chrome_ver  = ua_str.str.extract(r"Chrome/([\d.]+)",                expand=False)
    crios_ver   = ua_str.str.extract(r"CriOS/([\d.]+)",                 expand=False)
    safari_ver  = ua_str.str.extract(r"Version/([\d.]+)",               expand=False)
    firefox_ver = ua_str.str.extract(r"(?:Firefox|FxiOS)/([\d.]+)",     expand=False)
    edge_ver    = ua_str.str.extract(r"Edg[Ai/]?(?:OS)?/([\d.]+)",      expand=False)
    opera_ver   = ua_str.str.extract(r"OPR/([\d.]+)",                   expand=False)
    samsung_ver = ua_str.str.extract(r"SamsungBrowser/([\d.]+)",        expand=False)
    uc_ver      = ua_str.str.extract(r"UCBrowser/([\d.]+)",             expand=False)
    fbav_ver    = ua_str.str.extract(r"FBAV/([\d.]+)",                  expand=False)
    ig_ver      = ua_str.str.extract(r"Instagram ([\d.]+)",             expand=False)
    tiktok_ver  = ua_str.str.extract(r"(?:musical_ly|TikTok)_([\d.]+)", expand=False)
    snap_ver    = ua_str.str.extract(r"Snapchat/([\d.]+)",              expand=False)
    browser_version[m_safari & ~m_chrome & ~m_edge] = safari_ver
    browser_version[m_chrome & ~m_edge]             = chrome_ver
    browser_version[m_crios]                        = crios_ver
    browser_version[m_samsung]                      = samsung_ver
    browser_version[m_uc]                           = uc_ver
    browser_version[m_firefox]                      = firefox_ver
    browser_version[m_opera]                        = opera_ver
    browser_version[m_edge]                         = edge_ver
    browser_version[m_tiktok]                       = tiktok_ver
    browser_version[m_snap]                         = snap_ver
    browser_version[m_fb & ~m_ig]                   = fbav_ver
    browser_version[m_ig]                           = ig_ver

    # ── browser_language ──────────────────────────────────────────────────
    fblc_lang        = ua_str.str.extract(r"FBLC/([a-z]{2}_[A-Z]{2})", expand=False)
    gen_lang         = ua_str.str.extract(r"\b([a-z]{2}_[A-Z]{2})\b",  expand=False)
    browser_language = fblc_lang.where(fblc_lang.notna(), gen_lang)

    # Null UA rows → all string columns become None
    _str_cols = [device_type, os_name, os_version, device_model, app_source,
                 browser_name, browser_version, browser_language]
    (device_type, os_name, os_version, device_model, app_source,
     browser_name, browser_version, browser_language) = [
        pd.Series([None if n else v for n, v in zip(was_null, s)],
                  index=ua_str.index, dtype=object)
        for s in _str_cols
    ]

    return pd.DataFrame({
        "device_type":       device_type,
        "os_name":           os_name,
        "os_version":        os_version,
        "device_model":      device_model,
        "app_source":        app_source,
        "is_in_app_browser": is_in_app_browser,
        "is_facebook":       is_facebook,
        "is_instagram":      is_instagram,
        "is_webview":        is_webview,
        "browser_name":      browser_name,
        "browser_version":   browser_version,
        "browser_language":  browser_language,
    }, index=ua_str.index)
