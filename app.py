"""ANGAZA dashboard: Explainable, Fair AI for Preventing Primary School Dropout in Uganda.

Modules (sidebar drop-down): Home, Class teacher, Head teacher, District officer, National view, Model monitor.
Run:  streamlit run app.py   (from the folder that holds the model files)
"""
import datetime as dt
import html
import os
import re
from urllib.parse import quote_plus
import sys

import numpy as np
import pandas as pd
import streamlit as st

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
os.chdir(HERE)
from angaza_core import Angaza, _key  # noqa: E402

st.set_page_config(page_title="ANGAZA", page_icon="🌅", layout="wide", initial_sidebar_state="auto")

TIERS = ["Critical", "High", "Review", "Lower"]
TIER_COLOR = {"Critical": "#B42318", "High": "#C2410C", "Review": "#A16207", "Lower": "#2F7A4D"}
STATUSES = ["open", "in progress", "done", "approved", "not possible"]
esc = html.escape


def now():
    return dt.datetime.now().isoformat(timespec="seconds")


# ============================================================================ look & feel
NAVY, NAVY_2, AMBER, INK, MUTED, RULE, PAPER = "#1B2440", "#26315A", "#E9A23B", "#1B2440", "#5B6478", "#E3E6EC", "#F5F6F8"

LOGO = f"""<svg width="40" height="40" viewBox="0 0 40 40" aria-hidden="true">
  <circle cx="20" cy="20" r="19" fill="none" stroke="{AMBER}" stroke-width="1.5" opacity=".55"/>
  <path d="M9 24 A11 11 0 0 1 31 24 Z" fill="{AMBER}"/>
  <g stroke="{AMBER}" stroke-width="2" stroke-linecap="round">
    <line x1="20" y1="6" x2="20" y2="10"/><line x1="9.5" y1="10.5" x2="12.3" y2="13.3"/><line x1="30.5" y1="10.5" x2="27.7" y2="13.3"/>
    <line x1="5" y1="20" x2="8.5" y2="20"/><line x1="35" y1="20" x2="31.5" y2="20"/>
  </g>
  <line x1="7" y1="27.5" x2="33" y2="27.5" stroke="#F4F1E8" stroke-width="1.5" stroke-linecap="round"/>
</svg>"""

st.markdown(
    f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Fraunces:opsz,wght@9..144,500;9..144,600;9..144,700&family=Source+Sans+3:wght@400;500;600;700&display=swap');

html, body, [class*="css"], .stMarkdown, .stText, p, li, label, input, textarea, button {{
  font-family: 'Source Sans 3', system-ui, sans-serif;
}}
.stApp {{ background: {PAPER}; color: {INK}; }}
[data-testid="stHeader"] {{ background: transparent; }}
.block-container {{ padding-top: 2.2rem; padding-bottom: 3rem; max-width: 1180px; }}
h1, h2, h3, .serif {{ font-family: 'Fraunces', Georgia, serif !important; color: {INK}; letter-spacing: -0.01em; }}

/* ---------- sidebar ---------- */
[data-testid="stSidebar"] {{ background: {NAVY}; border-right: 0; }}
[data-testid="stSidebar"] * {{ color: #E8EAF2; }}
[data-testid="stSidebar"] label p {{ color: #AEB5CC !important; font-size: .82rem; font-weight: 600; }}
[data-testid="stSidebar"] [data-baseweb="select"] > div,
[data-testid="stSidebar"] input {{ background: {NAVY_2} !important; border: 1px solid #3A4675 !important; border-radius: 10px !important; }}
[data-testid="stSidebar"] [data-baseweb="select"] span, [data-testid="stSidebar"] input {{ color: #FFFFFF !important; }}
[data-testid="stSidebar"] svg {{ fill: #AEB5CC; }}
[data-testid="stSidebar"] [data-baseweb="select"] div {{ background: {NAVY_2} !important; }}
[data-testid="stSidebar"] hr {{ border-color: #33406B; }}
.brand {{ display:flex; gap:.7rem; align-items:center; margin: .2rem 0 1.4rem; }}
.brand .name {{ font-family:'Fraunces', serif; font-size:1.55rem; font-weight:600; color:#FFFFFF; line-height:1; }}
.brand .tag {{ font-size:.8rem; color:#AEB5CC; margin-top:.25rem; }}
.side-note {{ font-size:.76rem; color:#8E96B3 !important; line-height:1.45; }}

/* ---------- buttons, inputs, tabs ---------- */
.stButton > button, .stDownloadButton > button, [data-testid="stFormSubmitButton"] > button {{
  background: {NAVY}; color: #FFFFFF; border: 0; border-radius: 10px; padding: .5rem 1.1rem; font-weight: 600;
}}
.stButton > button:hover, [data-testid="stFormSubmitButton"] > button:hover {{ background: {NAVY_2}; color: #FFFFFF; }}
.stButton > button:focus-visible {{ outline: 3px solid {AMBER}; outline-offset: 2px; }}
[data-baseweb="tab-list"] {{ gap: 1.6rem; border-bottom: 1px solid {RULE}; }}
[data-baseweb="tab"] {{ font-weight: 600; color: {MUTED}; padding: .6rem 0; }}
[aria-selected="true"][data-baseweb="tab"] {{ color: {INK}; }}
[data-baseweb="tab-highlight"] {{ background: {AMBER}; height: 3px; }}
[data-testid="stForm"] {{ background: #FFFFFF; border: 1px solid {RULE}; border-radius: 14px; padding: 1rem 1.2rem; }}
[data-testid="stDataFrame"] {{ border: 1px solid {RULE}; border-radius: 12px; overflow: hidden; background:#FFFFFF; }}
[data-testid="stExpander"] {{ background:#FFFFFF; border: 1px solid {RULE}; border-radius: 12px; }}

/* ---------- page header ---------- */
.page-head {{ margin: 0 0 1.4rem; }}
.page-head .where {{ color:{MUTED}; font-size:.95rem; margin-bottom:.15rem; }}
.page-head h1 {{ font-size: 2.2rem; font-weight: 600; margin: 0; line-height: 1.15; }}
.page-head p {{ color:{MUTED}; max-width: 70ch; margin:.4rem 0 0; font-size:1.02rem; }}

/* ---------- register summary (KPIs) ---------- */
.tally {{ display:grid; grid-template-columns: repeat(var(--n,4), minmax(0,1fr)); background:#FFFFFF; border:1px solid {RULE};
          border-radius:14px; margin: .2rem 0 1.4rem; }}
.tally > div {{ padding: 1rem 1.2rem; border-left: 1px solid {RULE}; }}
.tally > div:first-child {{ border-left: 0; }}
.tally .n {{ font-family:'Fraunces', serif; font-size: 2.1rem; font-weight:600; line-height:1.05; }}
.tally .l {{ color:{MUTED}; font-size:.88rem; margin-top:.2rem; }}
@media (max-width: 760px) {{ .tally {{ grid-template-columns: repeat(2, minmax(0,1fr)); }}
  .tally > div:nth-child(odd) {{ border-left:0; }} .tally > div:nth-child(n+3) {{ border-top:1px solid {RULE}; }} }}

/* ---------- tier pill ---------- */
.pill {{ display:inline-flex; align-items:center; gap:.4rem; font-weight:600; font-size:.85rem; padding:.18rem .6rem;
         border-radius:999px; background:#FFFFFF; border:1px solid {RULE}; }}
.pill i {{ width:.55rem; height:.55rem; border-radius:50%; display:inline-block; }}

/* ---------- learner sheet ---------- */
.sheet {{ background:#FFFFFF; border:1px solid {RULE}; border-radius:16px; padding:1.3rem 1.5rem 1.1rem; margin:.6rem 0 1rem; }}
.sheet-top {{ display:flex; justify-content:space-between; align-items:flex-start; gap:1rem; flex-wrap:wrap; }}
.sheet h2 {{ font-size:1.6rem; margin:0; font-weight:600; }}
.sheet .meta {{ color:{MUTED}; font-size:.92rem; margin-top:.2rem; }}
.risk-big {{ font-family:'Fraunces', serif; font-size:2.6rem; font-weight:700; line-height:1; text-align:right; }}
.risk-big small {{ display:block; font-family:'Source Sans 3', sans-serif; font-size:.82rem; font-weight:500; color:{MUTED}; margin-top:.25rem; }}

/* the dawn scale: the one bold element */
.dawn {{ position:relative; margin: 1.3rem 0 .4rem; height: 14px; border-radius: 999px;
         background: linear-gradient(90deg, #2F7A4D 0%, #2F7A4D 35%, #A16207 35%, #A16207 60%, #C2410C 60%, #C2410C 75%, #B42318 75%, #B42318 100%); opacity:.92; }}
.dawn .sun {{ position:absolute; top:50%; width: 26px; height: 26px; margin-left:-13px; transform: translateY(-50%);
              border-radius:50%; background:{AMBER}; border: 3px solid #FFFFFF; box-shadow: 0 0 0 1px {RULE}, 0 0 18px 4px rgba(233,162,59,.55); }}
.dawn-labels {{ display:grid; grid-template-columns: 35fr 25fr 15fr 25fr; font-size:.78rem; color:{MUTED}; }}
.dawn-labels span:nth-child(n+2) {{ padding-left:.3rem; }}

.note {{ background:#FFF7E8; border:1px solid #F3D9A6; color:#6B4A0E; border-radius:12px; padding:.6rem .9rem; font-size:.92rem; margin:.6rem 0; }}
.section-t {{ font-family:'Fraunces', serif; font-size:1.15rem; font-weight:600; margin: 1.2rem 0 .5rem; color:{INK}; }}
.reason {{ display:grid; grid-template-columns: 1fr auto; gap:1rem; padding:.55rem 0; border-bottom:1px dashed {RULE}; }}
.reason:last-child {{ border-bottom:0; }}
.reason b {{ font-weight:600; }}
.reason .imp {{ color:#B42318; font-weight:600; font-size:.9rem; white-space:nowrap; }}
.ctx {{ color:{MUTED}; font-size:.88rem; margin-top:.35rem; }}

.action {{ background:#FFFFFF; border:1px solid {RULE}; border-radius:12px; padding:.75rem 1rem; margin-bottom:.5rem; }}
.action .t {{ font-weight:600; }}
.action .who {{ color:{MUTED}; font-size:.86rem; margin-top:.15rem; }}
.urgency {{ display:inline-block; background:{NAVY}; color:#FFFFFF; border-radius:10px; padding:.35rem .8rem; font-weight:600; font-size:.92rem; }}
.urgency.up {{ background:#B42318; }}
.sms {{ font-family:'Source Sans 3', sans-serif; background:#EEF1F6; border-radius:14px 14px 14px 4px; padding:.7rem .9rem; max-width:52ch; font-size:.92rem; }}

/* ---------- home ---------- */
.hero {{ background:{NAVY}; border-radius:22px; padding: 2.6rem 2.6rem 2.2rem; color:#FFFFFF; position:relative; overflow:hidden; }}
.hero:before {{ content:""; position:absolute; left:-80px; bottom:-170px; width:420px; height:420px; border-radius:50%;
                background: radial-gradient(circle, rgba(233,162,59,.55) 0%, rgba(233,162,59,.12) 45%, rgba(233,162,59,0) 70%); }}
.hero h1 {{ color:#FFFFFF !important; font-size: clamp(2rem, 4vw, 3.1rem); font-weight:600; line-height:1.08; margin:0; position:relative; max-width: 18ch; }}
.hero p {{ color:#D5D9E8; font-size:1.1rem; max-width: 56ch; margin: 1rem 0 0; position:relative; line-height:1.55; }}
.hero .swahili {{ color:{AMBER}; font-size:.95rem; margin-bottom:.9rem; position:relative; }}
.steps {{ display:grid; grid-template-columns: repeat(5, minmax(0,1fr)); gap: .9rem; margin: 1.6rem 0 1rem; }}
.step.learn {{ border-color:{AMBER}; box-shadow: inset 0 3px 0 {AMBER}; }}
.fair {{ background:#FFFFFF; border:1px solid {RULE}; border-left:6px solid {AMBER}; border-radius:16px; padding:1.1rem 1.4rem; margin: .6rem 0 1.2rem; }}
.fair h3 {{ font-size:1.2rem; margin:0 0 .6rem; }}
.fair ul {{ display:grid; grid-template-columns: repeat(2, minmax(0,1fr)); gap:.35rem 1.6rem; margin:0; padding:0; list-style:none; }}
.fair li {{ color:{INK}; font-size:.95rem; padding-left:1.3rem; position:relative; line-height:1.45; }}
.fair li:before {{ content:""; position:absolute; left:0; top:.45rem; width:.6rem; height:.6rem; border-radius:50%; background:{AMBER}; }}
.roles {{ display:grid; grid-template-columns: repeat(4, minmax(0,1fr)); gap: .9rem; margin: .4rem 0 1.4rem; }}
div.role, a.role {{ display:block; text-decoration:none !important; background:{NAVY}; border-radius:16px; padding:1.1rem 1.2rem 1rem; color:#FFFFFF !important;
          border:2px solid transparent; transition: border-color .15s, transform .15s; min-height: 9.5rem; margin-bottom:.4rem; }}
a.role:hover, a.role:focus-visible {{ border-color:{AMBER}; transform: translateY(-2px); outline:none; }}
div.role .who, a.role .who {{ font-family:'Fraunces', serif; font-size:1.15rem; font-weight:600; color:#FFFFFF; }}
div.role .what, a.role .what {{ color:#C9CEE0; font-size:.9rem; margin:.3rem 0 .7rem; line-height:1.45; }}
a.role .go {{ color:{AMBER}; font-weight:600; font-size:.9rem; }}
.chain {{ color:{MUTED}; font-size:.95rem; margin: 1.6rem 0 .2rem; }}
.step {{ background:#FFFFFF; border:1px solid {RULE}; border-radius:16px; padding:1.1rem 1.2rem; }}
.step .k {{ font-family:'Fraunces', serif; color:{AMBER}; font-weight:700; font-size:1.5rem; }}
.step h3 {{ font-size:1.2rem; margin:.15rem 0 .3rem; }}
.step p {{ color:{MUTED}; margin:0; font-size:.95rem; line-height:1.5; }}
@media (max-width: 1000px) {{ .steps {{ grid-template-columns: repeat(2, minmax(0,1fr)); }} .roles {{ grid-template-columns: repeat(2, minmax(0,1fr)); }} }}
@media (max-width: 760px) {{ .steps, .roles, .fair ul {{ grid-template-columns: 1fr; }} .hero {{ padding: 1.8rem 1.4rem; }} }}
@media (prefers-reduced-motion: reduce) {{ * {{ transition: none !important; animation: none !important; }} }}
</style>
""",
    unsafe_allow_html=True,
)


def page_head(title, where="", sub=""):
    st.markdown(
        f'<div class="page-head">{f"<div class=where>{esc(where)}</div>" if where else ""}<h1>{esc(title)}</h1>'
        f'{f"<p>{esc(sub)}</p>" if sub else ""}</div>',
        unsafe_allow_html=True,
    )


def tally(items):
    cells = "".join(f'<div><div class="n" style="color:{c or INK}">{esc(str(n))}</div><div class="l">{esc(l)}</div></div>' for n, l, c in items)
    st.markdown(f'<div class="tally" style="--n:{len(items)}">{cells}</div>', unsafe_allow_html=True)


def pill(tier):
    return f'<span class="pill"><i style="background:{TIER_COLOR[tier]}"></i>{tier}</span>'


def section(t):
    st.markdown(f'<div class="section-t">{esc(t)}</div>', unsafe_allow_html=True)


# ============================================================================ data + database
@st.cache_resource
def engine():
    return Angaza(".")


A = engine()


@st.cache_data
def district_names():
    """Code -> name from district_names.csv (columns: district, district_name[, shapeName])."""
    if not os.path.exists("district_names.csv"):
        return {}
    N = _names_file()
    if N is None:
        return {}
    return {dcode(c): n for c, n in zip(N.district, N.district_name) if pd.notna(n)}


def _names_file():
    """Read district_names.csv, accepting 'district_name', 'name' or 'shapeName' as the name column."""
    try:
        N = pd.read_csv("district_names.csv", dtype=str)
    except Exception:
        return None
    N.columns = [c.strip() for c in N.columns]
    code = next((c for c in N.columns if c.lower() in ("district", "district_code", "code", "hh_district")), None)
    name = next((c for c in ["district_name", "name", "District", "shapeName"] if c in N.columns and c != code), None)
    if code is None or name is None:
        return None
    N = N.rename(columns={code: "district", name: "district_name"})
    N["district_name"] = N.district_name.astype(str).str.strip().str.title()
    if "shapeName" not in N:
        N["shapeName"] = N.district_name
    return N


def dcode(v):
    """'District 301', '301.0' or 301 -> '301'."""
    m = re.search(r"\d+(?:\.\d+)?", str(v))
    return _key(m.group(0)) if m else str(v).strip()


def dname(code):
    if pd.isna(code):
        return "Unknown district"
    c = dcode(code)
    return district_names().get(c, f"District {c}")


@st.cache_data(show_spinner="Scoring learners...")
def load_demo():
    df = A.read_csv("demo_learners.csv")
    S = A.score(df)
    S.insert(0, "learner_id", df.learner_id.values)
    S = S.merge(pd.read_csv("demo_roster.csv", dtype=str), on="learner_id", how="left")
    S["district_name"] = S.district.map(dname)
    # show schools as "Gulu · School 02" instead of "District 301 · School 02"
    S["school_id"] = [nm + " · " + str(sc).split(" · ")[-1] if " · " in str(sc) else str(sc)
                      for nm, sc in zip(S.district_name, S.school_id)]
    return df.set_index("learner_id", drop=False), S


def _db_url():
    """Hosted database if DATABASE_URL is set (Streamlit secret or environment), else the local file."""
    url = os.environ.get("DATABASE_URL")
    try:
        url = st.secrets.get("DATABASE_URL", url)
    except Exception:  # no secrets file (e.g. Colab)
        pass
    if url:
        url = url.strip()
        for prefix in ("postgres://", "postgresql://"):
            if url.startswith(prefix):  # use the psycopg2 driver explicitly
                url = "postgresql+psycopg2://" + url[len(prefix):]
    return url or "sqlite:///angaza.db"


@st.cache_resource
def db_engine():
    from sqlalchemy import create_engine

    return create_engine(_db_url(), pool_pre_ping=True, pool_recycle=300)


DB_KIND = "hosted database" if _db_url().startswith("postgresql") else "local file (resets when the app restarts)"


def _sql(sql, params):
    """Turn '?' placeholders into named ones so the same SQL runs on SQLite and PostgreSQL."""
    parts = sql.split("?")
    out, args = parts[0], {}
    for i, p in enumerate(params):
        out += f":p{i}" + parts[i + 1]
        args[f"p{i}"] = p.item() if hasattr(p, "item") else p
    return out, args


def init_db():
    from sqlalchemy import text

    tables = [
        "CREATE TABLE IF NOT EXISTS teacher_inputs(learner_id TEXT, absent_days INT, overage_years INT, age INT, "
        "repeating INT, fees_arrears INT, lacks_materials INT, entered_by TEXT, ts TEXT)",
        "CREATE TABLE IF NOT EXISTS attendance(learner_id TEXT, date TEXT, present INT, source TEXT, entered_by TEXT, ts TEXT)",
        "CREATE TABLE IF NOT EXISTS actions_log(learner_id TEXT, action_code TEXT, status TEXT, entered_by TEXT, ts TEXT)",
        "CREATE TABLE IF NOT EXISTS outcomes(learner_id TEXT, term TEXT, outcome TEXT, entered_by TEXT, ts TEXT)",
        "CREATE TABLE IF NOT EXISTS learners(learner_id TEXT, school_id TEXT, class_id TEXT, district TEXT, "
        "age INT, features TEXT, provisional INT, entered_by TEXT, ts TEXT)",
        "CREATE TABLE IF NOT EXISTS users(username TEXT PRIMARY KEY, full_name TEXT, role TEXT, district TEXT, "
        "school_id TEXT, class_id TEXT, pw_salt TEXT, pw_hash TEXT, created_by TEXT, ts TEXT)",
    ]
    with db_engine().begin() as c:
        for t in tables:
            c.execute(text(t))


init_db()


def q(sql, params=()):
    from sqlalchemy import text

    s, a = _sql(sql, params)
    with db_engine().connect() as c:
        return pd.read_sql_query(text(s), c, params=a)


def ex(sql, params=()):
    from sqlalchemy import text

    s, a = _sql(sql, params)
    with db_engine().begin() as c:
        c.execute(text(s), a)


@st.cache_data
def district_defaults():
    if not os.path.exists("district_defaults.csv"):
        return None
    return pd.read_csv("district_defaults.csv", dtype={"district": str}).set_index("district")


def with_registered(D, S):
    """Add learners registered through the form (stored in the database) to the demo learners."""
    R = q("SELECT * FROM learners")
    if not len(R):
        return D, S
    import json

    F = pd.DataFrame([json.loads(x) for x in R.features])
    for c in A.CATC:
        if c in F and c != "te_district":
            F[c] = [A.as_cat(c, v) for v in F[c]]
    F.insert(0, "learner_id", R.learner_id.values)
    Sc = A.score(F)
    Sc.insert(0, "learner_id", R.learner_id.values)
    Sc["district"] = R.district.values
    Sc["school_id"] = R.school_id.values
    Sc["class_id"] = R.class_id.values
    Sc["district_name"] = Sc.district.map(dname)
    Sc["provisional"] = R.provisional.astype(bool).values
    Sc["registered"] = True
    D2 = pd.concat([D, F.set_index("learner_id", drop=False)])
    S2 = pd.concat([S, Sc], ignore_index=True)
    return D2[~D2.index.duplicated(keep="last")], S2.drop_duplicates("learner_id", keep="last")


def last_status(ids):
    ids = list(ids)
    if not ids:
        return pd.DataFrame(columns=["learner_id", "action_code", "status", "user", "ts"])
    marks = ", ".join(["?"] * len(ids))
    d = q("SELECT * FROM actions_log WHERE learner_id IN (" + marks + ") ORDER BY ts", tuple(ids))
    return d.groupby(["learner_id", "action_code"]).tail(1)


def teacher_inputs(lid):
    d = q("SELECT * FROM teacher_inputs WHERE learner_id=? ORDER BY ts DESC LIMIT 1", (lid,))
    t = d.iloc[0].to_dict() if len(d) else {}
    a = q("SELECT COUNT(*) AS n, SUM(CASE WHEN present = 0 THEN 1 ELSE 0 END) AS absent FROM attendance WHERE learner_id=?", (lid,))
    t["register_absent"] = int(a.absent.iat[0] or 0)
    t["register_days"] = int(a.n.iat[0] or 0)
    return t


def learner_table(C):
    T = C[["learner_id", "tier", "risk", "alert"]].sort_values("risk", ascending=False).copy()
    T["risk"] = (T.risk * 100).round()
    T["alert"] = T.alert.map({True: "Alert", False: ""})
    st.dataframe(
        T,
        hide_index=True,
        width="stretch",
        column_config={
            "learner_id": st.column_config.TextColumn("Learner"),
            "tier": st.column_config.TextColumn("Tier"),
            "risk": st.column_config.ProgressColumn("Risk of leaving", min_value=0, max_value=100, format="%d%%"),
            "alert": st.column_config.TextColumn("Alert"),
        },
    )


# ============================================================================ learner sheet
def learner_sheet(lid, D, s, user):
    pos = max(1.0, min(99.0, float(s.risk) * 100))
    st.markdown(
        f"""<div class="sheet">
  <div class="sheet-top">
    <div><h2>Learner {esc(lid)}</h2>
      <div class="meta">{pill(s.tier)} &nbsp; {esc(str(s.region_name))} region{' &nbsp;·&nbsp; alert sent' if s.alert else ''}</div></div>
    <div class="risk-big" style="color:{TIER_COLOR[s.tier]}">{s.risk:.0%}<small>chance of leaving school</small></div>
  </div>
  <div class="dawn" role="img" aria-label="Risk {s.risk:.0%} on a scale from lower to critical"><div class="sun" style="left:{pos}%"></div></div>
  <div class="dawn-labels"><span>Lower</span><span>Review</span><span>High</span><span>Critical</span></div>
</div>""",
        unsafe_allow_html=True,
    )
    if bool(s.get("provisional", False) == True):  # noqa: E712
        st.markdown('<div class="note">Provisional score: some answers were unknown, so typical values for the district were used. '
                    'Complete the learner\'s details to firm it up.</div>', unsafe_allow_html=True)
    if bool(s.get("registered", False) == True):  # noqa: E712
        st.caption("Registered by the school. For younger learners, the score reflects the risk profile of children in similar circumstances.")
    if s.low_certainty:
        st.markdown('<div class="note">The model is less certain in this region. Use your own judgement before acting.</div>', unsafe_allow_html=True)

    left, right = st.columns([1, 1], gap="large")
    with left:
        section("Why this learner is flagged")
        key = "exp_" + lid
        if key not in st.session_state:
            if st.button("Show the reasons", key="b_" + lid):
                with st.spinner("Working out the reasons..."):
                    st.session_state[key] = A.explain(D.loc[[lid]])
                st.rerun()
            st.caption("Takes about two seconds.")
        else:
            act, ctx = st.session_state[key]
            rows = "".join(
                f'<div class="reason"><span>{esc(a["label"])}: <b>{esc(str(a["value"]))}</b></span>'
                f'<span class="imp">+{a["impact"] * 100:.0f} pts</span></div>'
                for a in act
            )
            ctx_html = "".join(f'<div class="ctx">Context: {esc(x["label"])}: {esc(str(x["value"]))}</div>' for x in ctx)
            st.markdown(f'<div class="sheet" style="padding:.6rem 1.1rem">{rows or "No single strong factor."}{ctx_html}</div>', unsafe_allow_html=True)

        section("What the school knows")
        t0 = teacher_inputs(lid)
        with st.form("f_" + lid):
            a1, a2, a3 = st.columns(3)
            absent = a1.number_input("Days absent this term", 0, 90, int(max(t0.get("absent_days") or 0, t0["register_absent"])))
            age = a2.number_input("Age", 5, 20, int(t0.get("age") or 13))
            over = a3.number_input("Years behind class", 0, 8, int(t0.get("overage_years") or 0))
            b1, b2, b3 = st.columns(3)
            rep = b1.checkbox("Repeating", bool(t0.get("repeating") or 0))
            fee = b2.checkbox("Fee arrears", bool(t0.get("fees_arrears") or 0))
            mat = b3.checkbox("No uniform/books", bool(t0.get("lacks_materials") or 0))
            if st.form_submit_button("Save school information"):
                ex("INSERT INTO teacher_inputs VALUES (?,?,?,?,?,?,?,?,?)", (lid, absent, over, age, int(rep), int(fee), int(mat), user, now()))
                st.success("School information saved")
        if t0["register_days"]:
            st.caption(f"Register: {t0['register_absent']} absences in {t0['register_days']} recorded days.")

    with right:
        teacher = dict(absent_days=absent, age=age, overage_years=over, repeating=rep, fees_arrears=fee, lacks_materials=mat)
        r = A.recommend(D.loc[lid].to_dict(), s.tier, s.alert, teacher=teacher)
        section("Action plan")
        st.markdown(f'<span class="urgency{" up" if r["escalated"] else ""}">{esc(r["urgency"])}</span>', unsafe_allow_html=True)
        if r["escalated"]:
            st.caption("Urgency raised because of what the school recorded.")
        st.caption("School information adds actions and urgency. It does not change the risk score.")
        cur = last_status([lid]).set_index("action_code").status.to_dict()
        for a in r["actions"]:
            ca, cb = st.columns([3.2, 1.3], vertical_alignment="center")
            ca.markdown(
                f'<div class="action"><div class="t">{esc(a["action"])}</div><div class="who">{esc(a["who"])} · {esc(a["evidence"])}</div></div>',
                unsafe_allow_html=True,
            )
            old = cur.get(a["code"], "open")
            new = cb.selectbox("Status", STATUSES, index=STATUSES.index(old) if old in STATUSES else 0,
                               key="s_" + lid + a["code"], label_visibility="collapsed")
            if new != old:
                ex("INSERT INTO actions_log VALUES (?,?,?,?,?)", (lid, a["code"], new, user, now()))
        if r["guide"]:
            st.markdown("**No specific trigger found. Start the conversation with:**")
            for g in r["guide"]:
                st.markdown(f"- {g}")
        if s.alert:
            section("SMS to head teacher")
            st.markdown(f'<div class="sms">{esc(A.sms_text(lid, s.tier, r["urgency"], r["actions"]))}</div>', unsafe_allow_html=True)
        with st.expander("Record end-of-term outcome"):
            o = st.selectbox("Status", ["still in school", "left school", "transferred", "returned after leaving"], key="o_" + lid)
            term = st.text_input("Term", "2026-T3", key="t_" + lid)
            if st.button("Save outcome", key="ob_" + lid):
                ex("INSERT INTO outcomes VALUES (?,?,?,?,?)", (lid, term, o, user, now()))
                st.success("Outcome saved")


# ============================================================================ modules
def me():
    return st.session_state.get("auth") or {}


def fixed(label, value):
    st.sidebar.markdown(f'<div class="side-fixed"><span>{esc(label)}</span><b>{esc(value)}</b></div>', unsafe_allow_html=True)


def pick_district(S):
    u = me()
    if u.get("role") in ("teacher", "head", "deo"):
        fixed("District", u["district"])
        return u["district"]
    return st.sidebar.selectbox("District", sorted(S.district_name.dropna().unique()))


def pick_school(S):
    u = me()
    dist = pick_district(S)
    if u.get("role") in ("teacher", "head"):
        fixed("School", u["school_id"])
        return dist, u["school_id"]
    sch = st.sidebar.selectbox("School", sorted(S.loc[S.district_name == dist, "school_id"].unique()))
    return dist, sch


def pick_class(S, sch):
    u = me()
    if u.get("role") == "teacher":
        fixed("Class", u["class_id"])
        return u["class_id"]
    return st.sidebar.selectbox("Class", sorted(S.loc[S.school_id == sch, "class_id"].unique()))


def view_home(D, S, user):
    hero_img = next((f for f in ["hero.jpg", "hero.jpeg", "hero.png"] if os.path.exists(f)), None)
    st.markdown(
        """<div class="hero">
  <div class="swahili">Angaza: Swahili for “shine a light”</div>
  <h1>See which learners may leave school, and act while there is time.</h1>
  <p>ANGAZA estimates each learner's risk of leaving primary school, explains the reasons, suggests what the school
  can do, follows each case to the end of term, and learns from what happened, while checking that it treats every
  group of learners fairly.</p>
</div>""",
        unsafe_allow_html=True,
    )
    if hero_img:
        st.image(hero_img, width="stretch")
    st.markdown(
        """<div class="steps">
  <div class="step"><div class="k">1</div><h3>Identify</h3><p>Every learner gets a risk score and a tier, from Lower to Critical.</p></div>
  <div class="step"><div class="k">2</div><h3>Explain</h3><p>The top reasons behind each score, in plain language.</p></div>
  <div class="step"><div class="k">3</div><h3>Act</h3><p>An action plan with who does what, and an SMS alert to the head teacher.</p></div>
  <div class="step"><div class="k">4</div><h3>Track</h3><p>Attendance, follow-up status and approvals, until the end of term.</p></div>
  <div class="step learn"><div class="k">5</div><h3>Learn</h3><p>Term outcomes are recorded. A new model is used only if it is better, fairer, and approved by a person.</p></div>
</div>
<div class="fair"><h3>Built to be fair and safe</h3><ul>
  <li>Errors are checked for girls and boys, every region, learners with disabilities and orphans.</li>
  <li>Alert thresholds are adjusted by region so that no region is overlooked.</li>
  <li>When the model is unsure, the decision goes to the teacher.</li>
  <li>No learner names are stored or sent by SMS. Scores support teachers; they never replace them.</li>
</ul></div>""",
        unsafe_allow_html=True,
    )
    n_actions = int(q("SELECT COUNT(*) AS n FROM actions_log").n.iat[0])
    n_out = int(q("SELECT COUNT(*) AS n FROM outcomes").n.iat[0])
    tally([
        (f"{len(S):,}", "learners in the demo", None),
        (f"{int(S.alert.sum()):,}", "alerts", "#B42318"),
        (f"{S.school_id.nunique():,}", "schools (simulated)", None),
        (f"{S.district_name.nunique():,}", "districts", None),
        (f"{n_actions:,}", "action updates", None),
        (f"{n_out:,}", "outcomes recorded", None),
    ])
    st.markdown('<div class="chain">Who uses ANGAZA: a teacher flags a learner, the head teacher approves support, '
                'the district officer prioritises schools, and the Ministry sees the national picture.</div>', unsafe_allow_html=True)
    roles = [
        ("Class teacher", "Class teacher", "See who in your class needs attention, why, and what to do. Record attendance and follow-up."),
        ("Head teacher", "Head teacher", "See risk across the school, approve child-protection checks and bursaries, chase overdue actions."),
        ("District officer", "District officer", "Rank schools by risk and follow-up, and decide where to send support first."),
        ("Ministry (national)", "National view", "Find dropout-risk hotspots by region and district to target programmes."),
    ]
    allowed_here = ROLES[me().get("role", "admin")][1]
    cols = st.columns(4)
    for col, (t, m, d) in zip(cols, roles):
        with col:
            st.markdown(f'<div class="role"><div class="who">{esc(t)}</div><div class="what">{esc(d)}</div></div>',
                        unsafe_allow_html=True)
            if m in allowed_here:
                st.button("Open →", key="go_" + m, width="stretch",
                          on_click=lambda m=m: st.session_state.__setitem__("nav", m))
    st.caption("Demo learners are anonymised 2024 census records grouped into simulated schools. "
               "The Model monitor (sidebar) shows accuracy, fairness and the data collected for the next model.")


def attendance_tab(C, user):
    day = st.date_input("Date", dt.date.today())
    m1, m2 = st.tabs(["Tick list", "Photo of register"])
    with m1:
        E = st.data_editor(
            pd.DataFrame({"learner_id": C.learner_id.values, "present": True}),
            hide_index=True, disabled=["learner_id"], width="stretch", key=f"att_{day}",
            column_config={"learner_id": "Learner", "present": st.column_config.CheckboxColumn("Present")},
        )
        if st.button("Save attendance"):
            for r in E.itertuples():
                ex("INSERT INTO attendance VALUES (?,?,?,?,?,?)", (r.learner_id, str(day), int(r.present), "manual", user, now()))
            st.success(f"Attendance saved for {day}")
    with m2:
        try:
            from angaza_ocr import make_sheet_pdf, read_register
        except ImportError:
            st.info("Photo reading is not installed yet. Use the tick list for now.")
            return
        ids = [str(x) for x in C.learner_id.tolist()]
        label = str(C["class_id"].iat[0]) if "class_id" in C.columns and len(C) else "Class"
        st.download_button("Print the register for this class (PDF)",
                           st.cache_data(show_spinner=False)(make_sheet_pdf)(ids, label),
                           file_name=f"angaza_register_{label}.pdf", mime="application/pdf")
        st.caption("Print it, tick ONE box per learner, then photograph the whole sheet "
                   "with all four black corners showing.")
        img = st.camera_input("Photograph the ANGAZA register") if st.toggle("Use camera") else \
            st.file_uploader("Upload a photo of the register", type=["jpg", "jpeg", "png"])
        if img is not None:
            try:
                res = read_register(img, ids)
            except ValueError as e:
                st.warning(str(e))
                return
            if res["warning"]:
                st.warning(res["warning"])
            n = len(res["table"])
            st.markdown(f"**Page {res['page']}: {n - res['needs_check']} read clearly, "
                        f"{res['needs_check']} to check.** Rows marked *Check* need your eye before saving.")
            st.image(res["annotated"], caption="What the system read. Check it before saving.")
            E2 = st.data_editor(res["table"], hide_index=True, key=f"ocr_{day}",
                                disabled=["learner_id", "confidence", "check", "note"],
                                column_config={"learner_id": "Learner",
                                               "present": st.column_config.CheckboxColumn("Present"),
                                               "check": st.column_config.CheckboxColumn("Check?")})
            if st.button("Save attendance from photo"):
                for r in E2.itertuples():
                    ex("INSERT INTO attendance VALUES (?,?,?,?,?,?)", (r.learner_id, str(day), int(r.present), "photo", user, now()))
                st.success(f"Attendance saved for {day}")


def register_tab(sch, cls, dist_name, S, user):
    import json
    import uuid

    import angaza_register as AR

    defaults = district_defaults()
    if defaults is None:
        st.info("Registration needs the file district_defaults.csv. Ask the administrator to add it.")
        return
    codes = S.loc[S.school_id == sch, "district"].dropna()
    code = dcode(codes.iloc[0]) if len(codes) else None
    st.markdown(f"Add a learner to **{esc(cls)}** at **{esc(sch)}**. Takes about 5 minutes. "
                "Answer what you know; anything you skip uses typical values for the district.")
    with st.form("register", clear_on_submit=True):
        section("1. The learner")
        c1, c2, c3 = st.columns(3)
        sex = c1.radio("Sex", ["Boy", "Girl"], horizontal=True)
        age = c2.number_input("Age", 5, 20, 10)
        urban = c3.radio("Is the school in a town or city?", ["No", "Yes"], horizontal=True) == "Yes"
        head_is = st.selectbox("The head of the household is the learner's…", list(AR.HEAD_IS))
        c1, c2 = st.columns(2)
        mother_alive = c1.radio("Is the mother alive?", list(AR.ALIVE), horizontal=True)
        father_alive = c2.radio("Is the father alive?", list(AR.ALIVE), horizontal=True)
        mother_home = c1.checkbox("Mother lives in the same home")
        father_home = c2.checkbox("Father lives in the same home")
        st.markdown("**Does the learner have difficulty…**")
        diff = {}
        cols = st.columns(3)
        for i, item in enumerate(AR.DIFF_ITEMS):
            diff[item] = cols[i % 3].selectbox(item.capitalize(), list(AR.DIFF), key="d" + str(i))

        section("2. Parents and household head")
        c1, c2 = st.columns(2)
        parent_edu = c1.selectbox("Highest school level of either parent", list(AR.EDU), index=3)
        head_sex = c2.radio("Head of household is", ["Male", "Female"], horizontal=True)
        head_age = c1.number_input("Head's age (approximate)", 15, 100, 45)
        head_edu = c2.selectbox("Head's highest school level", list(AR.EDU), index=3)
        head_present = c1.checkbox("Head lives in the home most of the time", value=True)
        spouse_edu = c2.selectbox("Head's spouse: highest school level (optional)", ["Skip"] + list(AR.EDU))

        section("3. The home")
        c1, c2, c3 = st.columns(3)
        hh_size = c1.number_input("People living in the home (total)", 1, 40, 6)
        adults = c2.number_input("Adults (18 and over)", 0, 30, 2)
        kids05 = c3.number_input("Children under 6", 0, 20, 1)
        kids616 = c1.number_input("Children 6–16 (not counting this learner)", 0, 20, 2)
        old60 = c2.number_input("Adults over 60", 0, 10, 0)
        hh_dis = c3.number_input("People with a disability", 0, 20, 0)
        hh_orph = c1.number_input("Orphans living in the home", 0, 20, 0)
        adults_read = c2.number_input("Adults who can read and write", 0, 30, 1)
        adult_edu = c3.selectbox("Highest school level of any adult", list(AR.EDU), index=3)
        y1825 = c1.number_input("People aged 18–25 (optional)", 0, 20, 0)
        y_sec = c2.number_input("…of whom reached secondary", 0, 20, 0)
        assets = st.multiselect("The household has (tick all that apply)", list(AR.ASSETS))

        section("4. Brothers and sisters in the home")
        c1, c2, c3 = st.columns(3)
        s612 = c1.number_input("Aged 6–12", 0, 15, 1)
        s612s = c1.number_input("…of whom go to school", 0, 15, 1, key="s612s")
        s1316 = c2.number_input("Aged 13–16", 0, 15, 1)
        s1316s = c2.number_input("…of whom go to school", 0, 15, 1, key="s1316s")
        never = c3.number_input("Never been to school", 0, 15, 0)
        behind = c3.number_input("2 or more classes behind (optional, -1 = don't know)", -1, 15, -1)
        old = c1.number_input("Older brothers and sisters (17+)", 0, 15, 0)
        old_p7 = c2.number_input("…of whom finished P7", 0, 15, 0)
        ok = st.form_submit_button("Register learner")
    if ok:
        if code is None:
            st.error("Could not tell the school's district.")
            return
        a = dict(sex=sex, head_is=head_is, mother_alive=mother_alive, father_alive=father_alive,
                 mother_home=mother_home, father_home=father_home, difficulty=diff, parent_edu=parent_edu,
                 head_sex=head_sex, head_age=head_age, head_edu=head_edu, head_present=head_present,
                 spouse_edu=None if spouse_edu == "Skip" else spouse_edu, hh_size=hh_size, hh_adults=adults,
                 kids_0_5=kids05, kids_6_16=kids616, elderly_60=old60, hh_disabled=hh_dis, hh_orphans=hh_orph,
                 adults_read=min(adults_read, adults), adult_edu_max=adult_edu,
                 youth_18_25=y1825 or None, youth_sec=min(y_sec, y1825) if y1825 else None, assets=assets,
                 sib_6_12=s612, sib_6_12_school=min(s612s, s612), sib_13_16=s1316, sib_13_16_school=min(s1316s, s1316),
                 sib_never=min(never, s612 + s1316), sib_behind=None if behind < 0 else min(behind, s612 + s1316),
                 old_sib=old, old_sib_p7=min(old_p7, old))
        row, prov, filled = AR.build_features(a, code, urban, defaults, A.FE)
        lid = "R-" + uuid.uuid4().hex[:6].upper()
        clean = {k: (None if isinstance(v, float) and np.isnan(v) else (v.item() if hasattr(v, "item") else v)) for k, v in row.items()}
        ex("INSERT INTO learners VALUES (?,?,?,?,?,?,?,?,?)",
           (lid, sch, cls, code, int(age), json.dumps(clean), int(prov), user, now()))
        ex("INSERT INTO teacher_inputs VALUES (?,?,?,?,?,?,?,?,?)", (lid, 0, 0, int(age), 0, 0, 0, user, now()))
        st.session_state["flash"] = (f"Learner {lid} registered" + (" with a provisional score" if prov else "") +
                                     ". Turn off 'Show alerts only' in the first tab to see every learner.")
        st.rerun()


def view_teacher(D, S, user):
    if st.session_state.get("flash"):
        st.success(st.session_state.pop("flash"))
    src = st.sidebar.selectbox("Learners", ["Demo class", "Upload class file"]) if me().get("role") == "admin" else "Demo class"
    if src == "Upload class file":
        with open("template_learners.csv", "rb") as fh:
            st.sidebar.download_button("Download file template", fh.read(), "angaza_template.csv")
        f = st.sidebar.file_uploader("Class file (CSV)", type="csv")
        page_head("Your class", "Class teacher")
        if f is None:
            st.info("Upload a class file made from the template to see your learners.")
            return
        D = A.read_csv(f)
        C = A.score(D)
        C.insert(0, "learner_id", D.learner_id.values)
        D = D.set_index("learner_id", drop=False)
        where = "Class teacher · uploaded class"
    else:
        dist, sch = pick_school(S)
        cls = pick_class(S, sch)
        C = S[(S.school_id == sch) & (S.class_id == cls)]
        where = f"Class teacher · {sch}, {dist}"
        page_head(cls, where)
    tally([
        (len(C), "learners", None),
        (int(C.alert.sum()), "alerts", "#B42318"),
        (int((C.tier == "Critical").sum()), "critical", TIER_COLOR["Critical"]),
        (int((C.tier == "High").sum()), "high", TIER_COLOR["High"]),
    ])
    tabs = st.tabs(["Learners and actions", "Attendance"] + (["Register a learner"] if src == "Demo class" else []))
    t1, t2 = tabs[0], tabs[1]
    if src == "Demo class":
        with tabs[2]:
            register_tab(sch, cls, dist, S, user)
    with t1:
        V = C[C.alert] if st.toggle("Show alerts only", value=True) else C
        if not len(V):
            st.info("No alerts in this class. Turn off 'Show alerts only' to see every learner.")
            return
        learner_table(V)
        lid = st.selectbox("Open a learner", V.sort_values("risk", ascending=False).learner_id)
        learner_sheet(lid, D, V.set_index("learner_id").loc[lid], user)
    with t2:
        attendance_tab(C, user)


def view_head(D, S, user):
    dist, sch = pick_school(S)
    C = S[S.school_id == sch]
    page_head(sch, f"Head teacher · {dist}", "Where the risk is in your school, and what needs your approval.")
    tally([
        (len(C), "learners", None),
        (int(C.alert.sum()), "alerts", "#B42318"),
        (int((C.tier == "Critical").sum()), "critical", TIER_COLOR["Critical"]),
        (f"{C.risk.mean():.0%}", "average risk", None),
    ])
    section("Learners by tier and class")
    st.bar_chart(pd.crosstab(C.class_id, C.tier).reindex(columns=TIERS, fill_value=0), color=[TIER_COLOR[t] for t in TIERS])

    section("Waiting for your approval")
    rows = []
    for r in C[C.alert].itertuples():
        for a in A.recommend(D.loc[r.learner_id].to_dict(), r.tier, r.alert)["actions"]:
            if a["code"] in ("CHILD_PROTECTION", "ECONOMIC"):
                rows.append(dict(learner_id=r.learner_id, tier=r.tier, action=a["code"], who=a["who"]))
    P = pd.DataFrame(rows)
    if len(P):
        L = last_status(P.learner_id.unique()).rename(columns={"action_code": "action"})
        P = P.merge(L[["learner_id", "action", "status", "ts"]], how="left", on=["learner_id", "action"])
        P["status"] = P.status.fillna("open")
        P["action"] = P.action.map({"CHILD_PROTECTION": "Child protection check", "ECONOMIC": "Bursary / fee waiver"})
        st.dataframe(P[["learner_id", "tier", "action", "who", "status"]], hide_index=True, width="stretch",
                     column_config={"learner_id": "Learner", "tier": "Tier", "action": "Action", "who": "Who", "status": "Status"})
        c1, c2, c3 = st.columns([3, 2, 1.2])
        pick = c1.selectbox("Item", P.learner_id + " · " + P.action)
        new = c2.selectbox("New status", STATUSES, index=3)
        c3.write("")
        if c3.button("Update"):
            lid, label = pick.split(" · ")
            code = {"Child protection check": "CHILD_PROTECTION", "Bursary / fee waiver": "ECONOMIC"}[label]
            ex("INSERT INTO actions_log VALUES (?,?,?,?,?)", (lid, code, new, user, now()))
            st.rerun()
    else:
        st.info("Nothing is waiting for approval.")

    section("Actions open for more than 14 days")
    L = last_status(C.learner_id)
    if len(L):
        L["days_open"] = (pd.Timestamp.now() - pd.to_datetime(L.ts)).dt.days
        late = L[L.status.isin(["open", "in progress"]) & (L.days_open > 14)]
        if len(late):
            st.dataframe(late, hide_index=True, width="stretch")
        else:
            st.caption("No overdue actions.")
    else:
        st.caption("No actions recorded yet.")


def view_deo(D, S, user):
    dist = pick_district(S)
    C = S[S.district_name == dist]
    page_head(dist, "District Education Officer", "Schools ranked by the share of learners at critical risk.")
    tally([
        (C.school_id.nunique(), "schools", None),
        (f"{len(C):,}", "learners", None),
        (int(C.alert.sum()), "alerts", "#B42318"),
        (f"{(C.tier == 'Critical').mean():.0%}", "critical share", TIER_COLOR["Critical"]),
    ])
    G = C.groupby("school_id").agg(
        learners=("learner_id", "size"), alerts=("alert", "sum"), mean_risk=("risk", "mean"),
        critical_share=("tier", lambda s: (s == "Critical").mean()),
    )
    L = last_status(C.learner_id)
    if len(L):
        done = L.assign(done=L.status.isin(["done", "approved"])).merge(C[["learner_id", "school_id"]])
        G["actions_done"] = done.groupby("school_id").done.mean()
    G = G.sort_values("critical_share", ascending=False)
    st.dataframe(
        G.reset_index(), hide_index=True, width="stretch",
        column_config={
            "school_id": "School", "learners": "Learners", "alerts": "Alerts",
            "mean_risk": st.column_config.NumberColumn("Average risk", format="%.2f"),
            "critical_share": st.column_config.ProgressColumn("Critical share", min_value=0, max_value=1, format="%.2f"),
        },
    )
    st.caption("Demo schools are simulated groupings of anonymised census learners.")


def view_national(D, S, user):
    page_head("Dropout-risk hotspots", "National view (MoES)", "Where at-risk learners are concentrated, by region and district.")
    R = S.groupby("region_name").agg(
        learners=("learner_id", "size"), mean_risk=("risk", "mean"),
        high_or_critical=("tier", lambda s: s.isin(["Critical", "High"]).mean()), alert_rate=("alert", "mean"),
    )
    tally([(f"{R.loc[r, 'high_or_critical']:.0%}", f"{r}: high or critical", None) for r in R.index[:4]])
    Dd = S.groupby("district_name").agg(
        learners=("learner_id", "size"), mean_risk=("risk", "mean"),
        high_or_critical=("tier", lambda s: s.isin(["Critical", "High"]).mean()),
    ).sort_values("high_or_critical", ascending=False)
    if os.path.exists("uganda_districts.geojson"):
        import json

        import plotly.express as px

        @st.cache_data
        def _geo():
            with open("uganda_districts.geojson") as fh:
                return json.load(fh)

        N = _names_file()
        shape = (N.drop_duplicates("district_name").set_index("district_name").shapeName.to_dict() if N is not None else {})
        M = Dd.reset_index()
        M["shapeName"] = M.district_name.map(shape).fillna(M.district_name)
        M["hc_n"] = M.high_or_critical * M.learners
        M["risk_n"] = M.mean_risk * M.learners
        # cities and new districts that share a polygon with their parent district are combined
        G = M.groupby("shapeName").agg(learners=("learners", "sum"), hc_n=("hc_n", "sum"), risk_n=("risk_n", "sum"),
                                         districts=("district_name", lambda x: ", ".join(sorted(x)))).reset_index()
        G["High or critical"] = G.hc_n / G.learners
        G["Average risk"] = G.risk_n / G.learners
        names_in_map = {f["properties"].get("shapeName") for f in _geo()["features"]}
        G = G[G.shapeName.isin(names_in_map)]
        fig = px.choropleth(G, geojson=_geo(), locations="shapeName", featureidkey="properties.shapeName",
                            color="High or critical", color_continuous_scale=["#FFF3DC", AMBER, "#B42318"],
                            range_color=(0, max(0.01, float(G["High or critical"].max()) if len(G) else 1)),
                            hover_name="shapeName",
                            hover_data={"shapeName": False, "districts": True, "learners": ":,",
                                        "High or critical": ":.0%", "Average risk": ":.2f"})
        fig.update_traces(marker_line_color="#FFFFFF", marker_line_width=0.6)
        fig.update_geos(fitbounds="locations", visible=False, bgcolor="rgba(0,0,0,0)")
        fig.update_layout(margin=dict(l=0, r=0, t=0, b=0), height=560, paper_bgcolor="rgba(0,0,0,0)",
                          coloraxis_colorbar=dict(title="High or<br>critical", tickformat=".0%"))
        st.plotly_chart(fig, width="stretch")
        missing = sorted(set(M.district_name) - set(M.loc[M.shapeName.isin(names_in_map), "district_name"]))
        st.caption("Darker districts have a larger share of learners at high or critical risk. Cities and districts "
                   "created after the boundary file was drawn are shown within their parent district."
                   + (f" Not on the map: {', '.join(missing)}." if missing else ""))
    else:
        st.info("The district map appears here once the boundary file (uganda_districts.geojson) is added.")
    section("Districts with the highest share of high or critical learners")
    st.dataframe(
        Dd.head(20).reset_index(), hide_index=True, width="stretch",
        column_config={"district_name": "District", "learners": "Learners",
                       "mean_risk": st.column_config.NumberColumn("Average risk", format="%.2f"),
                       "high_or_critical": st.column_config.ProgressColumn("High or critical", min_value=0, max_value=1, format="%.2f")},
    )


def view_monitor(D, S, user):
    page_head("Model and learning monitor", "Administration", "How the current model performs, and how much school data has been collected for the next one.")
    sel = pd.DataFrame(A.FB.get("selective", []))
    if len(sel):
        section("Selective prediction on the test set")
        st.dataframe(sel[[c for c in ["target", "coverage", "F1", "F1_CI", "coverage_CI"] if c in sel]].round(3), hide_index=True, width="stretch")
    if os.path.exists("fairness_audit.csv"):
        section("Fairness audit")
        fa = pd.read_csv("fairness_audit.csv")
        st.dataframe(fa[["attribute", "group", "n", "recall", "false_alarm", "ROC_AUC"]].round(3), hide_index=True, width="stretch")
    section("School data collected")
    st.caption(f"Records are stored in: {DB_KIND}.")
    counts = {t: int(q(f"SELECT COUNT(*) AS n FROM {t}").n.iat[0]) for t in ["attendance", "teacher_inputs", "actions_log", "outcomes"]}
    tally([(counts["attendance"], "attendance records", None), (counts["teacher_inputs"], "teacher entries", None),
           (counts["actions_log"], "action updates", None), (counts["outcomes"], "term outcomes", None)])
    lab = int(q("SELECT COUNT(DISTINCT o.learner_id) AS n FROM outcomes o JOIN attendance a ON a.learner_id = o.learner_id").n.iat[0])
    st.progress(min(lab / 1000, 1.0), text=f"{lab} of 1,000 learners with attendance and an outcome, needed before training the next model")
    st.caption("A new model replaces the current one only if it is significantly better on the latest term, passes the fairness audit, "
               "and a person approves it. Interventions are logged so that successful help is not mistaken for low risk.")


# ============================================================================ accounts
ROLES = {
    "teacher": ("Class teacher", ["Home", "Class teacher"]),
    "head": ("Head teacher", ["Home", "Class teacher", "Head teacher"]),
    "deo": ("District officer", ["Home", "Head teacher", "District officer"]),
    "national": ("National (MoES)", ["Home", "District officer", "National view", "Model monitor"]),
    "admin": ("Administrator", ["Home", "Class teacher", "Head teacher", "District officer", "National view", "Model monitor", "Users"]),
}


def _hash(pw, salt=None):
    import hashlib
    import secrets

    salt = salt or secrets.token_hex(16)
    return salt, hashlib.pbkdf2_hmac("sha256", pw.encode(), bytes.fromhex(salt), 200_000).hex()


def _check(pw, salt, digest):
    import hmac

    return hmac.compare_digest(_hash(pw, salt)[1], digest)


def save_user(username, full_name, role, district, school_id, class_id, pw, by):
    salt, digest = _hash(pw)
    ex("DELETE FROM users WHERE username=?", (username,))
    ex("INSERT INTO users VALUES (?,?,?,?,?,?,?,?,?,?)",
       (username, full_name, role, district, school_id, class_id, salt, digest, by, now()))


def login_screen():
    first = int(q("SELECT COUNT(*) AS n FROM users").n.iat[0]) == 0
    st.markdown(f'<div class="brand login">{LOGO}<div><div class="name">ANGAZA</div>'
                '<div class="tag">Early warning and intervention</div></div></div>', unsafe_allow_html=True)
    _, mid, _ = st.columns([1, 1.4, 1])
    with mid:
        if first:
            page_head("Set up ANGAZA", "First run", "Create the administrator account. You will add teachers and officers after signing in.")
            with st.form("setup"):
                full = st.text_input("Your full name")
                un = st.text_input("Username (no spaces)").strip().lower()
                p1 = st.text_input("Password (at least 8 characters)", type="password")
                p2 = st.text_input("Repeat password", type="password")
                if st.form_submit_button("Create administrator"):
                    if not un or " " in un or len(p1) < 8 or p1 != p2:
                        st.error("Check the username (no spaces) and that both passwords match and have 8+ characters.")
                    else:
                        save_user(un, full, "admin", "", "", "", p1, "setup")
                        st.session_state["auth"] = dict(username=un, full_name=full, role="admin", district="", school_id="", class_id="")
                        st.rerun()
        else:
            page_head("Sign in", "ANGAZA", "Use the username and password given to you by your administrator.")
            with st.form("login"):
                un = st.text_input("Username").strip().lower()
                pw = st.text_input("Password", type="password")
                if st.form_submit_button("Sign in"):
                    tries = st.session_state.get("tries", 0)
                    if tries >= 5:
                        st.error("Too many attempts. Reload the page and try again.")
                    else:
                        R = q("SELECT * FROM users WHERE username=?", (un,))
                        if len(R) and _check(pw, R.pw_salt.iat[0], R.pw_hash.iat[0]):
                            r = R.iloc[0]
                            st.session_state["auth"] = {k: (r[k] or "") for k in ("username", "full_name", "role", "district", "school_id", "class_id")}
                            st.session_state.pop("tries", None)
                            st.rerun()
                        st.session_state["tries"] = tries + 1
                        st.error("Wrong username or password.")
    st.stop()


def view_users(D, S, user):
    page_head("Users", "Administration", "Create accounts for teachers, head teachers, district officers and national staff.")
    U = q("SELECT username, full_name, role, district, school_id, class_id, created_by, ts FROM users ORDER BY role, username")
    st.dataframe(U.assign(role=U.role.map(lambda r: ROLES.get(r, (r,))[0])), hide_index=True, width="stretch",
                 column_config={"username": "Username", "full_name": "Name", "role": "Role", "district": "District",
                                "school_id": "School", "class_id": "Class", "created_by": "Created by", "ts": "Created"})
    section("Add or update a user")
    role = st.selectbox("Role", list(ROLES), format_func=lambda r: ROLES[r][0])
    c1, c2, c3 = st.columns(3)
    dist = sch = cls = ""
    if role in ("teacher", "head", "deo"):
        dist = c1.selectbox("District", sorted(S.district_name.dropna().unique()))
    if role in ("teacher", "head"):
        sch = c2.selectbox("School", sorted(S.loc[S.district_name == dist, "school_id"].unique()))
    if role == "teacher":
        cls = c3.selectbox("Class", sorted(S.loc[S.school_id == sch, "class_id"].unique()))
    with st.form("add_user", clear_on_submit=True):
        a1, a2, a3 = st.columns(3)
        full = a1.text_input("Full name")
        un = a2.text_input("Username (no spaces)")
        pw = a3.text_input("Temporary password (8+ characters)", type="password")
        if st.form_submit_button("Save user"):
            un = un.strip().lower()
            if not un or " " in un or len(pw) < 8:
                st.error("Username must have no spaces and the password at least 8 characters.")
            else:
                save_user(un, full, role, dist, sch, cls, pw, user)
                st.session_state["flash_users"] = f"Saved {un} ({ROLES[role][0]}). Give them the username and temporary password."
                st.rerun()
    if st.session_state.get("flash_users"):
        st.success(st.session_state.pop("flash_users"))
    section("Remove a user")
    others = [u for u in U.username if u != user]
    if others:
        c1, c2 = st.columns([3, 1])
        gone = c1.selectbox("User", others, label_visibility="collapsed")
        if c2.button("Remove"):
            ex("DELETE FROM users WHERE username=?", (gone,))
            st.rerun()


def account_box():
    u = me()
    st.sidebar.markdown(f'<div class="side-user">Signed in as <b>{esc(u.get("full_name") or u["username"])}</b><br>'
                        f'<span>{esc(ROLES[u["role"]][0])}</span></div>', unsafe_allow_html=True)
    with st.sidebar.expander("Change password"):
        with st.form("pw"):
            old = st.text_input("Current password", type="password")
            new = st.text_input("New password (8+ characters)", type="password")
            if st.form_submit_button("Change"):
                R = q("SELECT * FROM users WHERE username=?", (u["username"],))
                if len(R) and _check(old, R.pw_salt.iat[0], R.pw_hash.iat[0]) and len(new) >= 8:
                    r = R.iloc[0]
                    save_user(r.username, r.full_name, r.role, r.district, r.school_id, r.class_id, new, r.username)
                    st.success("Password changed.")
                else:
                    st.error("Current password wrong, or new one too short.")
    if st.sidebar.button("Sign out"):
        st.session_state.pop("auth", None)
        st.rerun()


st.markdown('''<style>
.side-user { font-size:.86rem; line-height:1.45; margin:.2rem 0 .8rem; color:#E8EAF2; }
.side-user span { color:#AEB5CC; font-size:.8rem; }
.side-fixed { display:flex; justify-content:space-between; gap:.6rem; font-size:.86rem; padding:.35rem 0; border-bottom:1px solid #33406B; }
.side-fixed span { color:#AEB5CC !important; } .side-fixed b { color:#FFFFFF; text-align:right; }
.brand.login .name { color:#1B2440 !important; } .brand.login .tag { color:#5B6478 !important; }
.brand.login { justify-content:center; margin-top:1rem; }
</style>''', unsafe_allow_html=True)

# ============================================================================ sidebar + routing
if not me():
    login_screen()
# ============================================================================ sidebar + routing
st.sidebar.markdown(
    f'<div class="brand">{LOGO}<div><div class="name">ANGAZA</div><div class="tag">Early warning and intervention</div></div></div>',
    unsafe_allow_html=True,
)
MODULES = {
    "Home": view_home,
    "Class teacher": view_teacher,
    "Head teacher": view_head,
    "District officer": view_deo,
    "National view": view_national,
    "Model monitor": view_monitor,
    "Users": view_users,
}
allowed = ROLES[me()["role"]][1]
if st.session_state.get("nav") not in allowed:
    _start = st.query_params.get("m", "Home")
    st.session_state["nav"] = _start if _start in allowed else allowed[0]
module = st.sidebar.selectbox("Module", allowed, key="nav")
user = me()["username"]
account_box()
st.sidebar.markdown("<hr>", unsafe_allow_html=True)
D, S = load_demo()
D, S = with_registered(D, S)
MODULES[module](D, S, user)
st.sidebar.markdown(
    '<div class="side-note">Explainable, fair AI for preventing primary school dropout in Uganda. '
    "Prototype: demo learners are anonymised census records; no names are stored.</div>",
    unsafe_allow_html=True,
)
