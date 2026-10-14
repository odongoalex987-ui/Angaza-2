"""ANGAZA core engine.

Scoring (weighted blend of LR + XGBoost + CatBoost), calibration, region-fair alerts,
permutation-SHAP reasons, rule-based actions and SMS text.
Used by app.py (the Streamlit dashboard).
"""
import json

import joblib
import numpy as np
import pandas as pd


def _key(v):
    """Normalise a district code so 101, 101.0 and '101' all match."""
    try:
        return f"{float(v):g}"
    except (TypeError, ValueError):
        return str(v).strip()


class Angaza:
    def __init__(self, folder="."):
        self.FB = joblib.load(f"{folder}/ANGAZA_final_model.joblib")
        self.AS = joblib.load(f"{folder}/shap_explainer_assets.joblib")
        with open(f"{folder}/intervention_catalog.json") as fh:
            self.CAT = json.load(fh)
        self.FE = self.FB["features"]
        self.comp = self.FB["components"]
        self.W = self.FB["weights"]
        self.CATS = self.comp["xgb"]["categories"]
        self.CATC = [c for c in self.FE if c in self.CATS]
        self.LOOK = {c: np.array(list(self.CATS[c]) + ["nan"], dtype=object) for c in self.CATC}
        self.pol = self.FB["policy"]
        self.tiers = self.FB["tiers"]
        self.REL = {int(k): v for k, v in self.CAT["relationship_labels"].items()}
        self.te_map = {_key(k): v for k, v in self.FB["te_district_map"].items()}
        self.labels = self.AS["labels"]
        self.fams = self.AS["families"]
        self.ctx = set(self.AS["context_families"])

    # ------------------------------------------------------------------ input
    def read_csv(self, path_or_buf):
        """Read a learner file, keeping categorical codes as text exactly as saved."""
        return pd.read_csv(path_or_buf, dtype={c: str for c in self.CATC if c != "te_district"})

    def as_cat(self, c, v):
        """Return the stored category string that matches value v (for form input)."""
        if c not in self.CATS:
            return v
        for s in self.CATS[c]:
            try:
                if float(s) == float(v):
                    return s
            except (TypeError, ValueError):
                if str(s) == str(v):
                    return s
        return str(v)

    def _add_te(self, d):
        d = d.copy()
        d["te_district"] = d["HH_DISTRICT"].map(_key).map(self.te_map).fillna(self.FB["te_prior"]).values
        return d

    @staticmethod
    def _prep(d, kind, FE, CATS):
        X = d[FE].copy()
        for c in FE:
            if c in CATS:
                X[c] = pd.Categorical(X[c].astype(str), categories=CATS[c])
            else:
                X[c] = pd.to_numeric(X[c], errors="coerce")
        if kind in ("rf", "xgb"):
            for c in CATS:
                X[c] = X[c].cat.codes
            if kind == "rf":
                X = X.fillna(-1)
        if kind == "cb":
            for c in CATS:
                X[c] = X[c].astype(str)
        return X

    def _blend(self, d):
        total = 0.0
        for k, w in self.W.items():
            m = self.comp[k]
            X = self._prep(d, m["kind"], m["features"], m["categories"])
            total = total + w * m["model"].predict_proba(X)[:, 1]
        return total

    # ---------------------------------------------------------------- scoring
    def tier_of(self, v):
        return next(label for cut, label in self.tiers if v >= cut)

    def score(self, df):
        """Risk (raw + calibrated), tier, region-fair alert and low-certainty flag for each row."""
        d = self._add_te(df)
        p = self._blend(d)
        pc = self.FB["calibrator"].predict(p)
        reg = pd.to_numeric(d["region"], errors="coerce").map(self.pol["region_codes"])
        thr = reg.map(self.pol["alert_thresholds"]).fillna(self.FB["threshold"]).values
        return pd.DataFrame(
            {
                "risk_raw": p,
                "risk": pc,
                "tier": [self.tier_of(v) for v in pc],
                "alert": p >= thr,
                "region_name": reg.values,
                "low_certainty": reg.isin(self.pol["low_certainty_regions"]).values,
            },
            index=df.index,
        )

    # ------------------------------------------------------------ explanation
    def _enc(self, d):
        X = d.reindex(columns=self.FE).copy()
        for c in self.FE:
            if c in self.CATC:
                X[c] = pd.Categorical(X[c].astype(str), categories=self.CATS[c]).codes
            else:
                X[c] = pd.to_numeric(X[c], errors="coerce")
        return X.astype(float)

    def _dec(self, a):
        D = pd.DataFrame(a, columns=self.FE)
        for c in self.CATC:
            codes = np.nan_to_num(D[c].values, nan=-1).round().astype(int)
            D[c] = self.LOOK[c][codes]
        return D

    def nice_val(self, f, v):
        try:
            v = float(v)
        except (TypeError, ValueError):
            return str(v)
        if np.isnan(v):
            return "missing"
        if f == "region":
            return self.pol["region_codes"].get(int(v), v)
        if f == "HH_P3":
            return {1: "Boy", 2: "Girl"}.get(int(v), v)
        if f == "HH_P2":
            return self.REL.get(int(v), f"code {int(v)}")
        yes_no = ("orphan", "disabled", "mother_in_hh", "father_in_hh", "own_child_of_head", "urban_proxy")
        if f in yes_no or f.startswith("hh_any"):
            return "Yes" if v == 1 else "No"
        if 0 <= v <= 1 and f.startswith(("nb", "hhx_", "sib", "oldsib")):
            return f"{v:.0%}"
        return int(v) if v == int(v) else round(v, 2)

    def explain(self, row_df, k=3):
        """Top-k actionable reasons + 1 context factor for the first row (permutation SHAP on the blend)."""
        import shap

        d = self._add_te(row_df)
        Xe = self._enc(d)
        bg = self.AS["background"]
        fn = lambda a: self._blend(self._dec(a))  # noqa: E731
        ex = shap.PermutationExplainer(fn, shap.maskers.Independent(bg, max_samples=len(bg)))
        E = ex(Xe.values[:1], max_evals=2 * len(self.FE) + 1, batch_size=200, silent=True)
        s = pd.Series(E.values[0], index=self.FE).sort_values(ascending=False)
        s = s[s > 0]
        raw = d.iloc[0]

        def item(c):
            return dict(feature=c, label=self.labels.get(c, c), value=self.nice_val(c, raw[c]), impact=float(s[c]))

        act = [item(c) for c in s.index if self.fams.get(c) not in self.ctx][:k]
        ctx = [item(c) for c in s.index if self.fams.get(c) in self.ctx][:1]
        return act, ctx

    # ---------------------------------------------------------------- actions
    def recommend(self, row, tier, alert, teacher=None):
        """Rule-based action plan. teacher: dict(absent_days, age, overage_years, repeating, fees_arrears, lacks_materials)."""

        def g(c):
            return pd.to_numeric(pd.Series([row.get(c, np.nan)]), errors="coerce").iat[0]

        t = teacher or {}
        serious = bool(alert) and tier in ("Critical", "High")
        acts = []
        if g("HH_P2") in (27, 28):
            acts.append("CHILD_PROTECTION")
        if g("orphan") == 1 or (g("mother_in_hh") == 0 and g("father_in_hh") == 0):
            acts.append("OVC_SUPPORT")
        sib, sibl = g("hhx_sib_att_13_16"), g("sib1216_left_share")
        if (pd.notna(sib) and sib < 0.5) or (pd.notna(sibl) and sibl >= 0.5):
            acts.append("FAMILY_SCHOOLING")
        if serious and g("hh_kids_0_5") >= 2:
            acts.append("CARE_BURDEN")
        if serious and g("HH_P3") == 2:
            acts.append("GIRL_CHECKIN")
        if g("disabled") == 1:
            acts.append("SNE")
        w, pe = g("hh_wealth_score"), g("parent_edu")
        poor = (pd.notna(w) and w <= 1) or (pd.notna(pe) and pe == 0)
        if t.get("fees_arrears") or t.get("lacks_materials") or (serious and poor):
            acts.append("ECONOMIC")
        absent = t.get("absent_days", 0) or 0
        overage_flag = (t.get("age", 0) or 0) >= 13 and (t.get("overage_years", 0) or 0) >= 4
        if absent >= 5:
            acts.insert(0, "ABSENCE")
        if overage_flag:
            acts.append("OVERAGE")
        if t.get("repeating"):
            acts.append("REPEATER")
        urgency_tier = tier
        if tier in ("Review", "Lower") and (absent >= 5 or overage_flag):
            urgency_tier = "High"  # teacher-observed school signals escalate urgency
        return dict(
            urgency=self.CAT["urgency"][urgency_tier][0],
            escalated=urgency_tier != tier,
            actions=[dict(code=a, **self.CAT["catalog"][a]) for a in acts],
            guide=self.CAT["conversation_guide"] if not acts else [],
        )

    # -------------------------------------------------------------------- SMS
    @staticmethod
    def sms_text(learner_id, tier, urgency, actions, school="your school"):
        first = actions[0]["action"].split(":")[0].split(";")[0] if actions else "Talk with learner and family"
        msg = f"ANGAZA {school}: learner {learner_id} is {tier.upper()} risk of leaving school. {urgency}. First step: {first}."
        return msg[:300]
