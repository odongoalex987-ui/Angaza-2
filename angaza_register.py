"""ANGAZA learner registration: turn a teacher's answers into the model's census-style inputs.

Definitions were checked against the NPHC 2024 training data:
  orphan        = mother or father not alive (HH_P12 == 2 or HH_P14 == 2)          (100% match)
  disabled      = any of HH_P32..HH_P37 >= 2 ("some difficulty" or worse)          (99.2%)
  hh_dependency = (children 0-5 + children 6-16 + adults 60+) / adults              (99.8%)
  own_child     = HH_P2 in (13, 14)                                                 (100%)
  wealth score  = count of 7 assets (phone, smartphone, internet, bank,
                  mobile money, land, title deed)                                   (100%)
  education     = 0 none, 1-7 P1-P7, 8-11 S1-S4, 12-13 S5-S6, 14-15 tertiary
Inputs a teacher is not asked about are filled from district_defaults.csv (district median / most common value).
"""
import numpy as np
import pandas as pd

EDU = {  # label -> value on the 0-15 scale
    "None": 0, "P1–P3": 2, "P4–P6": 5, "Completed P7": 7, "S1–S3": 9, "Completed S4": 11,
    "S5–S6": 13, "Tertiary (certificate, diploma or degree)": 14, "Don't know": None,
}
# who the household head is TO THE CHILD -> HH_P2 code (boy, girl)
HEAD_IS = {
    "Parent": (13, 14),
    "Grandparent": (21, 22),
    "Older brother or sister": (15, 16),
    "Uncle or aunt": (18, 17),            # child is nephew (18) or niece (17)
    "Step-parent": (19, 20),
    "Other relative": (27, 27),
    "Not related (foster parent, employer, guardian)": (28, 28),
}
ALIVE = {"Yes": 1, "No": 2, "Don't know": 8}
DIFF = {"No difficulty": 1, "Some difficulty": 2, "A lot of difficulty": 3, "Cannot do at all": 4}
DIFF_ITEMS = ["seeing", "hearing", "walking or climbing", "remembering or concentrating", "self-care (washing, dressing)", "communicating"]
ASSETS = {
    "Mobile phone": "hh_any_phone", "Smartphone": "hh_any_smartphone", "Internet": "hh_any_internet",
    "Bank account": "hh_any_bank", "Mobile money": "hh_any_mobile_money", "Land": "hh_any_land",
    "Land title": "hh_any_title_deed", "PDM support": "hh_any_pdm", "Older persons' grant": "hh_any_older_grant",
}
WEALTH = ["hh_any_phone", "hh_any_smartphone", "hh_any_internet", "hh_any_bank", "hh_any_mobile_money", "hh_any_land", "hh_any_title_deed"]


def _share(part, whole):
    if whole is None or part is None or whole <= 0:
        return np.nan
    return min(max(part / whole, 0.0), 1.0)


def region_of(district_code):
    """Uganda census district codes: 1xx Central, 2xx Eastern, 3xx Northern, 4xx Western."""
    return int(float(district_code)) // 100


def build_features(a, district_code, urban, defaults, features):
    """a: dict of answers (see app form). Returns (row dict over `features`, provisional flag, list of filled-in inputs)."""
    d = str(int(float(district_code)))
    base = defaults.loc[d] if d in defaults.index else defaults.loc["ALL"]
    r = {}
    girl = a["sex"] == "Girl"
    r["HH_P3"] = 2 if girl else 1
    r["HH_P2"] = HEAD_IS[a["head_is"]][1 if girl else 0]
    r["own_child_of_head"] = int(r["HH_P2"] in (13, 14))
    r["HH_P12"], r["HH_P14"] = ALIVE[a["mother_alive"]], ALIVE[a["father_alive"]]
    r["orphan"] = int(r["HH_P12"] == 2 or r["HH_P14"] == 2)
    r["mother_in_hh"], r["father_in_hh"] = int(a["mother_home"]), int(a["father_home"])
    for i, item in enumerate(DIFF_ITEMS):
        r[f"HH_P{32 + i}"] = DIFF[a["difficulty"][item]]
    r["disabled"] = int(any(r[f"HH_P{32 + i}"] >= 2 for i in range(6)))
    r["parent_edu"] = EDU[a["parent_edu"]]
    # household head
    r["head_female"] = int(a["head_sex"] == "Female")
    r["head_age"] = a["head_age"]
    r["head_edu"] = EDU[a["head_edu"]]
    r["head_present"] = int(a["head_present"])
    r["head_spouse_edu_max"] = EDU.get(a.get("spouse_edu") or "Don't know")
    # home
    adults, k05, k616, old = a["hh_adults"], a["kids_0_5"], a["kids_6_16"], a["elderly_60"]
    r["hh_size"] = max(a["hh_size"], adults + k05 + k616 + old + 1)
    r["hh_adults"], r["hh_kids_0_5"], r["hh_kids_6_16"], r["hh_elderly_60"] = adults, k05, k616, old
    r["hh_dependency"] = (k05 + k616 + old) / adults if adults > 0 else np.nan
    r["hh_disabled"], r["hh_orphans"] = a["hh_disabled"], a["hh_orphans"]
    r["hhx_adult_lit"] = _share(a["adults_read"], adults)
    r["hh_adult_edu_max"] = EDU[a["adult_edu_max"]]
    known = [v for v in (r["head_edu"], r["head_spouse_edu_max"], r["parent_edu"]) if v is not None]
    r["hh_adult_edu_mean"] = float(np.mean(known)) if known else None   # approximation: adults we asked about
    r["hhx_older_sec_18_25"] = _share(a.get("youth_sec"), a.get("youth_18_25"))
    for label, col in ASSETS.items():
        r[col] = int(label in a["assets"])
    r["hh_wealth_score"] = sum(r[c] for c in WEALTH)
    # siblings
    s612, s1316 = a["sib_6_12"], a["sib_13_16"]
    n = s612 + s1316
    r["sib_6_16_n"] = k616 if k616 > 0 else np.nan   # in the census data this equals children 6-16 in the home (100%)
    r["hhx_sib_att_6_12"] = _share(a["sib_6_12_school"], s612)
    r["hhx_sib_att_13_16"] = _share(a["sib_13_16_school"], s1316)
    r["sib_never_attended_share"] = _share(a["sib_never"], n)
    r["sib_behind2_share"] = _share(a.get("sib_behind"), n) if a.get("sib_behind") is not None else np.nan
    r["oldsib_n"] = a["old_sib"] if a["old_sib"] > 0 else np.nan
    r["oldsib_p7_share"] = _share(a["old_sib_p7"], a["old_sib"])
    # location
    r["HH_DISTRICT"] = int(d)
    reg = base.get("region", np.nan)                       # the district's region as coded in the training data
    r["region"] = int(float(reg)) if pd.notna(reg) else region_of(d)
    r["urban_proxy"] = int(urban)

    row, filled = {}, []
    for f in features:
        if f == "te_district":
            continue                      # added by the scoring engine from the district
        if f in r:
            v = r[f]
            if v is None:                 # asked, but answered "don't know" -> district typical value
                v = base.get(f, np.nan)
                filled.append(f)
        else:                             # not asked (neighbourhood, rare census codes) -> district typical value
            v = base.get(f, np.nan)
        row[f] = v
    asked_unknown = any(a.get(k) == "Don't know" for k in ("mother_alive", "father_alive"))
    provisional = bool(filled) or asked_unknown
    return row, provisional, filled
