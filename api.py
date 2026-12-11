"""ANGAZA API — the link between the phone app and the ANGAZA database.

The phone app (Flutter) talks to this API over HTTPS; the API talks to the same database as the
web dashboard (Neon PostgreSQL). The database password stays on the server and never goes to the phone.

Endpoints
  GET  /health                 is the server up?
  POST /login                  username + password -> sign-in token (same accounts as the web app)
  GET  /class                  the teacher's learners with risk, tier and main reason
  GET  /learner/{learner_id}   one learner: risk, three reasons (SHAP), context, action plan
  POST /attendance             upload one or more days of attendance saved on the phone
  POST /learners               upload learners registered on the phone; returns their risk scores
  POST /actions                update the status of an action (open / in progress / done)
  POST /outcomes               record a learner's end-of-term outcome

Run locally:   uvicorn api:app --reload
Settings (environment variables, never in code):
  DATABASE_URL   the Neon connection string (same as Streamlit Secrets)
  JWT_SECRET     a long random string used to sign tokens
"""
import datetime as dt
import hashlib
import hmac
import json
import os
import re
import uuid
from functools import lru_cache
from typing import List, Optional

import jwt  # PyJWT
import numpy as np
import pandas as pd
from fastapi import Depends, FastAPI, HTTPException
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from pydantic import BaseModel, Field
from sqlalchemy import create_engine, text

from angaza_core import Angaza, _key

app = FastAPI(title="ANGAZA API", version="1.0")
TOKEN_DAYS = 7          # a teacher stays signed in on the phone for a week, even offline
PHONE_ROLES = {"teacher", "head", "admin"}


# ============================================================================ settings and database
def _db_url():
    url = (os.environ.get("DATABASE_URL") or "").strip()
    for prefix in ("postgres://", "postgresql://"):
        if url.startswith(prefix):
            url = "postgresql+psycopg2://" + url[len(prefix):]
    return url or "sqlite:///angaza.db"


def _secret():
    s = os.environ.get("JWT_SECRET")
    if not s or len(s) < 32:
        raise RuntimeError("Set JWT_SECRET (at least 32 characters) before starting the API.")
    return s


@lru_cache
def db():
    return create_engine(_db_url(), pool_pre_ping=True, pool_recycle=300)


def _sql(sql, params):
    """'?' placeholders -> named ones, so the same SQL runs on SQLite and PostgreSQL (as in app.py)."""
    parts = sql.split("?")
    out, args = parts[0], {}
    for i, p in enumerate(params):
        out += f":p{i}" + parts[i + 1]
        args[f"p{i}"] = p.item() if hasattr(p, "item") else p
    return out, args


def q(sql, params=()):
    s, a = _sql(sql, params)
    with db().connect() as c:
        return pd.read_sql_query(text(s), c, params=a)


def ex(sql, params=()):
    s, a = _sql(sql, params)
    with db().begin() as c:
        c.execute(text(s), a)


def now():
    return dt.datetime.now().isoformat(timespec="seconds")


@app.on_event("startup")
def _startup():
    _secret()  # fail early if the signing secret is missing
    tables = [  # identical to app.py, so both apps share one database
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
    with db().begin() as c:
        for t in tables:
            c.execute(text(t))


# ============================================================================ the model
@lru_cache
def engine():
    return Angaza(".")


def dcode(v):
    m = re.search(r"\d+(?:\.\d+)?", str(v))
    return _key(m.group(0)) if m else str(v).strip()


@lru_cache
def demo():
    """Demo learners (no names): features and roster, loaded once. Nothing is scored here,
    so start-up stays fast even on a small server; learners are scored only when someone asks for them."""
    A = engine()
    D = A.read_csv("demo_learners.csv").set_index("learner_id", drop=False)
    R = pd.read_csv("demo_roster.csv", dtype=str)
    # show schools exactly as the web app does ("Abim · School 01", not "District 2xx · School 01"),
    # because user accounts store the school under that name
    names = district_names()
    R["school_id"] = [names.get(dcode(dc), f"District {dcode(dc)}") + " · " + str(sc).split(" · ")[-1]
                      if " · " in str(sc) else str(sc) for dc, sc in zip(R.district, R.school_id)]
    R["provisional"] = False
    return D, R[["learner_id", "school_id", "class_id", "district", "provisional"]]


@lru_cache
def district_names():
    """District code -> name from district_names.csv (same column rules as app.py)."""
    if not os.path.exists("district_names.csv"):
        return {}
    N = pd.read_csv("district_names.csv", dtype=str)
    N.columns = [c.strip() for c in N.columns]
    code = next((c for c in N.columns if c.lower() in ("district", "district_code", "code", "hh_district")), None)
    name = next((c for c in ["district_name", "name", "District", "shapeName"] if c in N.columns and c != code), None)
    if code is None or name is None:
        return {}
    return {dcode(c): str(n).strip().title() for c, n in zip(N[code], N[name]) if pd.notna(n)}


def all_learners():
    """(features, roster) for demo learners + learners registered on the web or the phone. Not scored."""
    A = engine()
    D, R = demo()
    Q = q("SELECT * FROM learners")
    if not len(Q):
        return D, R
    F = pd.DataFrame([{k: v for k, v in json.loads(x).items() if k != "_phone_id"} for x in Q.features])
    for c in A.CATC:
        if c in F and c != "te_district":
            F[c] = [A.as_cat(c, v) for v in F[c]]
    F.insert(0, "learner_id", Q.learner_id.values)
    Rq = pd.DataFrame({"learner_id": Q.learner_id.values, "school_id": Q.school_id.values, "class_id": Q.class_id.values,
                       "district": Q.district.values, "provisional": Q.provisional.astype(bool).values})
    D2 = pd.concat([D, F.set_index("learner_id", drop=False)])
    R2 = pd.concat([R, Rq], ignore_index=True)
    return D2[~D2.index.duplicated(keep="last")], R2.drop_duplicates("learner_id", keep="last")


def scored(D, R):
    """Score only the learners in roster R (e.g. one class), not the whole demo file."""
    if not len(R):
        return R.assign(risk=[], tier=[], alert=[], low_certainty=[])
    X = D.loc[R.learner_id]
    S = engine().score(X.reset_index(drop=True))
    out = R.reset_index(drop=True).copy()
    for c in ["risk", "tier", "alert", "low_certainty"]:
        out[c] = S[c].values
    return out


# plain-words reason for the class list (fast; the full SHAP reasons are on the learner page)
REASON = {
    "ABSENCE": "Many days absent",
    "CHILD_PROTECTION": "Does not live with parents or close family",
    "OVC_SUPPORT": "Orphan or not living with parents",
    "FAMILY_SCHOOLING": "Brothers and sisters out of school",
    "CARE_BURDEN": "Many young children at home",
    "GIRL_CHECKIN": "Girl at high risk",
    "SNE": "Has a disability",
    "ECONOMIC": "Household economic hardship",
    "OVERAGE": "Much older than classmates",
    "REPEATER": "Repeating the class",
}


# ============================================================================ sign-in
bearer = HTTPBearer()


def _hash(pw, salt):
    return hashlib.pbkdf2_hmac("sha256", pw.encode(), bytes.fromhex(salt), 200_000).hex()  # same as app.py


class Login(BaseModel):
    username: str
    password: str


@app.post("/login")
def login(body: Login):
    u = q("SELECT * FROM users WHERE username=?", (body.username.strip().lower(),))
    if not len(u) or not hmac.compare_digest(_hash(body.password, u.pw_salt.iat[0]), u.pw_hash.iat[0]):
        raise HTTPException(401, "Wrong username or password.")
    u = u.iloc[0]
    if u.role not in PHONE_ROLES:
        raise HTTPException(403, "The phone app is for class teachers and head teachers. Please use the web dashboard.")
    user = {k: (None if pd.isna(u[k]) else str(u[k])) for k in ["username", "full_name", "role", "district", "school_id", "class_id"]}
    exp = dt.datetime.now(dt.timezone.utc) + dt.timedelta(days=TOKEN_DAYS)
    token = jwt.encode({**user, "exp": exp}, _secret(), algorithm="HS256")
    return {"token": token, "expires_days": TOKEN_DAYS, "user": user}


def me(cred: HTTPAuthorizationCredentials = Depends(bearer)):
    try:
        return jwt.decode(cred.credentials, _secret(), algorithms=["HS256"])
    except jwt.ExpiredSignatureError:
        raise HTTPException(401, "Your sign-in has expired. Please sign in again.")
    except jwt.InvalidTokenError:
        raise HTTPException(401, "Please sign in.")


def my_learners(user, S):
    """Only the learners this user is allowed to see (same rules as the web app)."""
    if user["role"] == "teacher":
        return S[(S.school_id == user["school_id"]) & (S.class_id == user["class_id"])]
    if user["role"] == "head":
        return S[S.school_id == user["school_id"]]
    return S  # admin


def check_learner(user, learner_id, S):
    if learner_id not in set(my_learners(user, S).learner_id):
        raise HTTPException(403, f"Learner {learner_id} is not in your class.")


# ============================================================================ reading
@app.get("/health")
def health():
    return {"status": "ok", "time": now()}


@app.get("/class")
def class_list(class_id: Optional[str] = None, user=Depends(me)):
    A = engine()
    D, R = all_learners()
    C = my_learners(user, R)
    if class_id:
        C = C[C.class_id == class_id]
    C = scored(D, C)
    st = q("SELECT learner_id, action_code, status, ts FROM actions_log ORDER BY ts")
    out = []
    for r in C.itertuples():
        plan = A.recommend(D.loc[r.learner_id], r.tier, r.alert)
        codes = [a["code"] for a in plan["actions"]]
        out.append(dict(
            learner_id=r.learner_id, class_id=r.class_id, school_id=r.school_id,
            risk=int(round(100 * r.risk)), tier=r.tier, alert=bool(r.alert),
            low_certainty=bool(r.low_certainty), provisional=bool(r.provisional),
            reason=(REASON.get(codes[0], "Check with the learner") if codes
                    else "Several smaller risk factors" if (r.alert or r.tier in ("Critical", "High", "Review"))
                    else "No concerns"),
            open_actions=int(sum(1 for c in codes if not ((st.learner_id == r.learner_id) & (st.action_code == c)
                                                          & (st.status == "done")).any())),
        ))
    out.sort(key=lambda x: -x["risk"])
    return {"user": user["username"], "updated": now(), "learners": out}


@app.get("/learner/{learner_id}")
def learner(learner_id: str, user=Depends(me)):
    A = engine()
    D, R = all_learners()
    check_learner(user, learner_id, R)
    r = scored(D, R[R.learner_id == learner_id]).iloc[0]
    row = D.loc[[learner_id]]
    np.random.seed(42)                       # same reasons and points on every visit (permutation SHAP is random)
    act, ctx = A.explain(row, k=3)          # permutation SHAP on the deployed blend (takes a few seconds)
    plan = A.recommend(row.iloc[0], r.tier, r.alert)
    last = q("SELECT action_code, status, ts FROM actions_log WHERE learner_id=? ORDER BY ts", (learner_id,))
    last = last.groupby("action_code").tail(1).set_index("action_code").status.to_dict() if len(last) else {}
    return dict(
        learner_id=learner_id, risk=int(round(100 * r.risk)), tier=r.tier, alert=bool(r.alert),
        low_certainty=bool(r.low_certainty), provisional=bool(r.provisional),
        reasons=[dict(text=f"{a['label']}: {a['value']}", points=max(1, int(round(100 * a["impact"])))) for a in act],
        context=(f"{ctx[0]['label']}: {ctx[0]['value']}" if ctx else ""),
        urgency=plan["urgency"],
        actions=[dict(code=a["code"], title=a.get("action", a["code"]), owner=a.get("owner", ""),
                      status=last.get(a["code"], "open")) for a in plan["actions"]],
        guide=plan["guide"],
    )


# ============================================================================ uploads from the phone
class Day(BaseModel):
    date: str = Field(..., pattern=r"^\d{4}-\d{2}-\d{2}$")
    present: dict  # {learner_id: true/false}


class AttendanceUpload(BaseModel):
    days: List[Day]


@app.post("/attendance")
def attendance(body: AttendanceUpload, user=Depends(me)):
    _, S = all_learners()
    allowed = set(my_learners(user, S).learner_id)
    saved, skipped = 0, []
    for d in body.days:
        for lid, present in d.present.items():
            if lid not in allowed:
                skipped.append(lid)
                continue
            # one record per learner per day: a re-sent day replaces the earlier one (safe to retry)
            ex("DELETE FROM attendance WHERE learner_id=? AND date=?", (lid, d.date))
            ex("INSERT INTO attendance VALUES (?,?,?,?,?,?)", (lid, d.date, int(bool(present)), "phone", user["username"], now()))
            saved += 1
    return {"saved": saved, "days": [d.date for d in body.days], "skipped_not_in_class": sorted(set(skipped))}


class NewLearner(BaseModel):
    phone_id: str                    # temporary id made on the phone (e.g. N01234)
    answers: dict                    # the registration answers, as saved by register_screen.dart
    urban: bool = False


class LearnerUpload(BaseModel):
    learners: List[NewLearner]


# Inputs the phone does NOT ask about (the phone form is shorter than the web form). build_features needs a value
# for each, so we pass neutral placeholders and then replace the result with the district typical value from
# district_defaults.csv. This is the same rule build_features uses for anything a teacher is not asked.
NOT_ASKED = ["HH_P32", "HH_P33", "HH_P34", "HH_P35", "HH_P36", "HH_P37", "disabled", "parent_edu",
             "head_female", "head_age", "head_present", "head_spouse_edu_max", "hh_disabled", "hh_orphans",
             "hhx_adult_lit", "hh_adult_edu_max", "hh_adult_edu_mean", "hhx_older_sec_18_25",
             "sib_never_attended_share", "sib_behind2_share", "oldsib_n", "oldsib_p7_share"]


def phone_to_form(a):
    """Phone answers (register_screen.dart) -> the dictionary angaza_register.build_features expects."""
    import angaza_register as AR

    yes = lambda v: v == "Yes"  # noqa: E731
    # the phone asks "children 6-16 INCLUDING this learner"; the web form (and the model) count the others only
    k616 = max(int(a.get("kids_6_16") or 1) - 1, 0)
    return dict(
        sex=a.get("sex"), head_is=a.get("head_is"),
        mother_alive=a.get("mother_alive"), father_alive=a.get("father_alive"),
        mother_home=yes(a.get("mother_home")), father_home=yes(a.get("father_home")),
        head_edu=a.get("head_edu"), hh_adults=int(a.get("hh_adults") or 1), kids_0_5=int(a.get("kids_0_5") or 0),
        kids_6_16=k616, elderly_60=int(a.get("elderly_60") or 0), assets=list(a.get("assets") or []),
        sib_6_12=int(a.get("sib_6_12") or 0), sib_6_12_school=int(a.get("sib_6_12_school") or 0),
        sib_13_16=int(a.get("sib_13_16") or 0), sib_13_16_school=int(a.get("sib_13_16_school") or 0),
        # placeholders for questions the phone does not ask (replaced by district values below)
        difficulty={item: "No difficulty" for item in AR.DIFF_ITEMS}, parent_edu="None", head_sex="Male",
        head_age=45, head_present=True, spouse_edu=None, hh_size=0, hh_disabled=0, hh_orphans=0,
        adults_read=0, adult_edu_max="None", youth_18_25=None, youth_sec=None,
        sib_never=0, sib_behind=None, old_sib=0, old_sib_p7=0,
    )


def phone_features(answers, district_code, urban, defaults, FE):
    import angaza_register as AR

    row, prov, filled = AR.build_features(phone_to_form(answers), district_code, urban, defaults, FE)
    d = str(int(float(district_code)))
    base = defaults.loc[d] if d in defaults.index else defaults.loc["ALL"]
    for f in NOT_ASKED:
        if f in row:
            row[f] = base.get(f, np.nan)
    # provisional only if the teacher answered "Don't know" (not because the phone skips some questions)
    filled = [f for f in filled if f not in NOT_ASKED]
    prov = bool(filled) or any(answers.get(k) == "Don't know" for k in ("mother_alive", "father_alive", "head_edu"))
    return row, prov


@app.post("/learners")
def register(body: LearnerUpload, user=Depends(me)):
    if user["role"] not in ("teacher", "head") or not user.get("school_id"):
        raise HTTPException(403, "Only class or head teachers linked to a school can register learners.")
    if not os.path.exists("district_defaults.csv"):
        raise HTTPException(500, "district_defaults.csv is missing on the server.")
    A = engine()
    defaults = pd.read_csv("district_defaults.csv", dtype={"district": str}).set_index("district")
    # district code of the teacher's school, as the web app does (user accounts may store a name, e.g. "Abim")
    _, R = all_learners()
    codes = R.loc[R.school_id == user["school_id"], "district"].dropna()
    code = dcode(codes.iloc[0]) if len(codes) else dcode(user.get("district") or "")
    if not re.fullmatch(r"\d+(?:\.\d+)?", str(code)):
        raise HTTPException(400, "Could not tell your school's district. Ask the administrator to check your account.")
    done = q("SELECT learner_id, features FROM learners WHERE entered_by=?", (user["username"],))
    out = []
    for n in body.learners:
        # if this phone id was already uploaded (e.g. the phone retried), return the same learner, not a duplicate
        prev = [lid for lid, f in zip(done.learner_id, done.features) if json.loads(f).get("_phone_id") == n.phone_id]
        if prev:
            out.append(dict(phone_id=n.phone_id, learner_id=prev[0], duplicate=True))
            continue
        row, prov = phone_features(n.answers, code, n.urban, defaults, A.FE)
        clean = {k: (None if isinstance(v, float) and np.isnan(v) else (v.item() if hasattr(v, "item") else v)) for k, v in row.items()}
        clean["_phone_id"] = n.phone_id
        lid = "R-" + uuid.uuid4().hex[:6].upper()
        # a class teacher can only add learners to their own class; a head teacher chooses the class
        cls = user.get("class_id") if user["role"] == "teacher" else (n.answers.get("class_id") or user.get("class_id"))
        ex("INSERT INTO learners VALUES (?,?,?,?,?,?,?,?,?)",
           (lid, user["school_id"], cls, code, int(n.answers.get("age") or 0), json.dumps(clean), int(prov), user["username"], now()))
        F = pd.DataFrame([{k: v for k, v in clean.items() if k != "_phone_id"}])
        for c in A.CATC:
            if c in F and c != "te_district":
                F[c] = [A.as_cat(c, v) for v in F[c]]
        s = A.score(F).iloc[0]
        out.append(dict(phone_id=n.phone_id, learner_id=lid, risk=int(round(100 * s.risk)), tier=s.tier,
                        alert=bool(s.alert), provisional=prov, duplicate=False))
    return {"registered": out}


class ActionUpdate(BaseModel):
    learner_id: str
    action_code: str
    status: str = Field(..., pattern=r"^(open|in progress|done|approved|not possible)$")


@app.post("/actions")
def action(body: ActionUpdate, user=Depends(me)):
    _, S = all_learners()
    check_learner(user, body.learner_id, S)
    if body.status == "approved" and user["role"] not in ("head", "admin"):
        raise HTTPException(403, "Only the head teacher can approve an action.")
    ex("INSERT INTO actions_log VALUES (?,?,?,?,?)", (body.learner_id, body.action_code, body.status, user["username"], now()))
    return {"saved": True}


class Outcome(BaseModel):
    learner_id: str
    term: str
    outcome: str = Field(..., pattern=r"^(still attending|left|transferred|completed P7)$")


@app.post("/outcomes")
def outcome(body: Outcome, user=Depends(me)):
    _, S = all_learners()
    check_learner(user, body.learner_id, S)
    ex("INSERT INTO outcomes VALUES (?,?,?,?,?)", (body.learner_id, body.term, body.outcome, user["username"], now()))
    return {"saved": True}
