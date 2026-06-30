# qualitative_agent.py
"""
QualitativeAgent
================
Reads the qualitative regulatory-measures database (wide format) and surfaces,
for a query, the most impactful measures plus what changed most recently.

Real schema (one row per measure):
    Country_code, Sector_code, Subsector_code, Policy_area_code, Measure, STRIcode,
    Answer_in_2014 ... Answer_in_2025,   (yearly answers, e.g. Yes/No)
    STRI_in_2014   ... STRI_in_2025,     (the measure's yearly score contribution)
    Subheading, Source1, Source2, Source3, Comment

Selection rules (anchored on the latest two score years, 2024->2025 today):
    1. No sector in the query  -> top 10 (sector, policy_area, measure) triplets by STRI_in_2025.
    2. Sector in the query     -> top 10 (policy_area, measure) pairs by STRI_in_2025 (sector fixed).
    3. Recent changes          -> ALL measures whose score changed between 2024 and 2025
                                  (an empty set means the country's score did not move).

It runs alongside the quantitative / reforms agents to add regulatory context.
"""
import re
import json
import pandas as pd
from openai import OpenAI
from .prompt import STRUCTURE_PROMPT_1

# answer cells treated as "no answer recorded"
_EMPTY = {"", "nan", "none", "na", "n/a", ".", "-"}

# Default column names — override via the `columns` arg if your headers differ.
DEFAULT_COLUMNS = {
    "country": "Country_code",
    "sector": "Sector_code",
    "subsector": "Subsector_code",
    "policy_area": "Policy_area_code",
    "measure": "Measure",
    "subheading": "Subheading",
    "sources": ["Source1", "Source2", "Source3"],
    "comment": "Comment",
}

# column detectors: keyword, then (non-digits), then a 4-digit year
ANSWER_RE = re.compile(r"(?i)answer\D*((?:19|20)\d{2})")
SCORE_RE = re.compile(r"(?i)stri\D*((?:19|20)\d{2})")

QUALITATIVE_STRUCTURE_FORMAT = """

IMPORTANT — OVERRIDE: For THIS task, ignore any output format described above.
Use the ISO3 country and sector-code mapping guidance above, but output ONLY the
JSON object below, with EXACTLY these three keys and nothing else (no "country",
no "sector", no "years", no "needs_plot", etc.).

Rules:
- Extract all mentioned countries (ISO3), sectors (sector codes), and policy areas.
- Each field is ALWAYS a list, even if empty or single-element.
- Do NOT output "ALLSEC" or "STRI"; for an overall/country-level question leave
  sectors and policy_areas empty.
- Do not invent values that are not present or inferable from the query.

Output JSON only, no explanations.

Format:
{
  "countries": ["<ISO3>", ...],
  "sectors": ["<sector_code>", ...],
  "policy_areas": ["<policy_area>", ...]
}
"""


# --------------------------------------------------------------------------- #
# Pure, testable helpers (no LLM, no state)
# --------------------------------------------------------------------------- #
def detect_pairs(columns, pattern):
    """Return [(year, column), ...] for columns matching `pattern`, ordered by year."""
    pairs = []
    for c in columns:
        m = pattern.search(str(c))
        if m:
            pairs.append((int(m.group(1)), c))
    pairs.sort(key=lambda t: t[0])
    return pairs


def row_transitions(row, year_cols, years):
    """List of {'year','from','to'} for each year-over-year answer change in a row."""
    seq = []
    for y, c in zip(years, year_cols):
        v = row[c]
        if pd.isna(v):
            continue
        s = str(v).strip()
        if s.lower() in _EMPTY:
            continue
        seq.append((y, s))
    transitions = []
    for (y0, v0), (y1, v1) in zip(seq, seq[1:]):
        if v0.lower() != v1.lower():
            transitions.append({"year": y1, "from": v0, "to": v1})
    return transitions


# --------------------------------------------------------------------------- #
# Agent
# --------------------------------------------------------------------------- #
class QualitativeAgent:
    def __init__(self, df_qual: pd.DataFrame, model: str = "gpt-4.1-mini",
                 max_tokens: int = 2048, columns: dict | None = None, top_n: int = 10,
                 max_changed: int = 200, policy_area_map: dict | None = None):
        """
        top_n          : number of top current-driver measures to return (rules 1/2).
        max_changed    : safety cap on the recent-changes set (rule 3).
        policy_area_map: optional {policy_area_name: Policy_area_code} mapping, since the
                         structured query emits names but the DB stores codes. Without it,
                         policy-area filtering is best-effort and is ignored if it matches
                         nothing (country/sector scope is kept).
        """
        self.model = model
        self.max_tokens = max_tokens
        self.top_n = top_n
        self.max_changed = max_changed
        self.policy_area_map = policy_area_map or {}
        self.columns = {**DEFAULT_COLUMNS, **(columns or {})}
        self.client = OpenAI()

        # Answer columns (change detection) and score columns (impact), kept separate
        # so STRI_in_YYYY scores are never diffed as if they were answers.
        self.answer_pairs = detect_pairs(df_qual.columns, ANSWER_RE)
        self.score_pairs = detect_pairs(df_qual.columns, SCORE_RE)
        self.answer_cols = [c for _, c in self.answer_pairs]
        self.answer_years = [y for y, _ in self.answer_pairs]

        # Latest ("current") and previous score years drive ranking + change detection.
        self.current_year, self.current_col = self.score_pairs[-1] if self.score_pairs else (None, None)
        self.prev_year, self.prev_col = self.score_pairs[-2] if len(self.score_pairs) >= 2 else (None, None)

        self.df = self._prepare(df_qual)

    # ---- one-time preparation (cheap, vectorised only) ---- #
    def _prepare(self, df: pd.DataFrame) -> pd.DataFrame:
        df = df.copy()
        for key in ("country", "sector", "policy_area", "measure"):
            col = self.columns.get(key)
            if col and col in df.columns:
                df[col] = df[col].astype(str).str.strip()
        for _, c in self.score_pairs:
            df[c] = pd.to_numeric(df[c], errors="coerce")
        return df

    # ---- query structuring ---- #
    @staticmethod
    def _normalize_structured(raw: dict) -> dict:
        """Accept either singular (country/sector/policy_area) or plural keys and
        coerce to plural lists. STRUCTURE_PROMPT_1 emits the singular schema, so
        reading only the plural keys silently dropped the country filter."""
        def as_list(v):
            if v is None:
                return []
            if isinstance(v, (list, tuple)):
                items = list(v)
            else:
                items = [v]
            return [str(x).strip() for x in items if str(x).strip()]

        countries = as_list(raw.get("countries", raw.get("country")))
        sectors = as_list(raw.get("sectors", raw.get("sector")))
        pareas = as_list(raw.get("policy_areas", raw.get("policy_area")))

        # Drop quant-only placeholders that aren't real values in the measures DB:
        # "ALLSEC" (overall pseudo-sector) and "STRI" (the overall score pseudo-area).
        sectors = [s for s in sectors if s.upper() != "ALLSEC"]
        pareas = [p for p in pareas if p.upper() != "STRI"]
        return {"countries": countries, "sectors": sectors, "policy_areas": pareas}

    def _structure_query(self, query: str) -> dict:
        resp = self.client.chat.completions.create(
            model=self.model,
            messages=[
                {"role": "developer", "content": STRUCTURE_PROMPT_1 + QUALITATIVE_STRUCTURE_FORMAT},
                {"role": "user", "content": query},
            ],
        )
        content = resp.choices[0].message.content
        match = re.search(r"\{.*\}", content, re.DOTALL)
        try:
            raw = json.loads(match[0]) if match else {}
        except Exception:
            raw = {}
        return self._normalize_structured(raw)

    # ---- filtering scope (country / sector / policy-area) ---- #
    def _filter_scope(self, structured: dict) -> pd.DataFrame:
        df = self.df
        m = pd.Series(True, index=df.index)

        def lower_list(key):
            return [str(x).strip().lower() for x in (structured.get(key) or [])]

        countries = lower_list("countries")
        sectors = lower_list("sectors")
        pareas = lower_list("policy_areas")
        ccol, scol, pcol = self.columns["country"], self.columns["sector"], self.columns["policy_area"]

        if countries and ccol in df.columns:
            m &= df[ccol].str.lower().isin(countries)
        if sectors and scol in df.columns:
            m &= df[scol].str.lower().isin(sectors)
        sub = df.loc[m].copy()

        # Soft policy-area filter: Policy_area_code is a code, the query gives names.
        # Apply only if it actually matches something; otherwise keep country/sector scope.
        if pareas and pcol in df.columns and not sub.empty:
            pa = sub[pcol].astype(str).str.lower()
            pmask = pd.Series(False, index=sub.index)
            for p in pareas:
                mapped = str(self.policy_area_map.get(p, p)).lower()
                pmask |= (pa == mapped) | pa.str.contains(re.escape(mapped), na=False)
            if pmask.any():
                sub = sub.loc[pmask].copy()
        return sub

    # ---- selection: top current drivers (rules 1/2) ---- #
    def _top_measures(self, sub: pd.DataFrame) -> pd.DataFrame:
        if sub.empty or not self.current_col:
            return sub.iloc[0:0].copy()
        out = sub.copy()
        out["_cur"] = out[self.current_col].fillna(0.0)
        out = out.loc[out["_cur"] > 0.0]
        out = out.sort_values("_cur", ascending=False)
        return out.head(self.top_n)

    # ---- selection: measures whose score moved prev->current (rule 3) ---- #
    def _recent_changes(self, sub: pd.DataFrame) -> pd.DataFrame:
        if sub.empty or not (self.current_col and self.prev_col):
            return sub.iloc[0:0].copy()
        cur = sub[self.current_col].fillna(0.0)
        prev = sub[self.prev_col].fillna(0.0)
        delta = cur - prev
        mask = delta != 0.0
        out = sub.loc[mask].copy()
        out["_cur"] = cur.loc[mask]
        out["_delta"] = delta.loc[mask]
        out = out.sort_values("_delta", key=lambda s: s.abs(), ascending=False)
        return out.head(self.max_changed)

    # ---- record shaping for the LLM ---- #
    def _to_records(self, df: pd.DataFrame, with_delta: bool = False) -> list[dict]:
        cols = self.columns
        src_cols = [c for c in (cols.get("sources") or []) if c in df.columns]
        records = []
        for _, r in df.iterrows():
            rec = {
                "country": r.get(cols["country"]),
                "sector": r.get(cols["sector"]),
                "policy_area": r.get(cols["policy_area"]),
                "measure": r.get(cols["measure"]),
                "score": round(float(r.get("_cur", 0.0)), 4),
            }
            sub = cols.get("subheading")
            if sub and sub in df.columns and pd.notna(r.get(sub)):
                rec["subheading"] = r.get(sub)

            # full per-year STRI trajectory (non-null years)
            traj = {}
            for y, c in self.score_pairs:
                v = r.get(c)
                if pd.notna(v):
                    traj[y] = round(float(v), 4)
            if traj:
                rec["score_trajectory"] = traj

            # answer changes over the full history (color for the narrative)
            changes = row_transitions(r, self.answer_cols, self.answer_years)
            if changes:
                rec["answer_changes"] = changes

            if with_delta and "_delta" in df.columns:
                d = float(r.get("_delta", 0.0))
                rec["delta"] = round(d, 4)
                rec["delta_years"] = f"{self.prev_year}->{self.current_year}"
                rec["direction"] = "tightened" if d > 0 else "eased"

            sources = [r.get(c) for c in src_cols
                       if pd.notna(r.get(c)) and str(r.get(c)).strip().lower() not in _EMPTY]
            if sources:
                rec["sources"] = sources
            cmt = cols.get("comment")
            if cmt and cmt in df.columns and pd.notna(r.get(cmt)) \
                    and str(r.get(cmt)).strip().lower() not in _EMPTY:
                rec["comment"] = r.get(cmt)

            records.append(rec)
        return records

    # ---- narrative ---- #
    def _summarise(self, query: str, top_rows: list[dict], changed_rows: list[dict]) -> str:
        cy, py = self.current_year, self.prev_year
        resp = self.client.chat.completions.create(
            model=self.model,
            messages=[
                {
                    "role": "system",
                    "content": (
                        "You are an STRI regulatory analyst. You receive a user question and two "
                        f"JSON lists. 'top_measures' are the biggest current drivers of "
                        f"restrictiveness, ranked by their {cy} STRI score (higher = more "
                        "restrictive). 'recent_changes' are measures whose STRI score moved "
                        f"between {py} and {cy} (delta>0 tightened, delta<0 eased); each has a "
                        "country, sector, policy_area, measure, score, optional score_trajectory, "
                        "and optional answer_changes. First describe the main drivers, then "
                        f"explain what changed in {cy} and in which direction. If recent_changes "
                        "is empty, say the score did not move recently. Do not invent measures, "
                        "scores, or changes beyond the lists."
                    ),
                },
                {
                    "role": "user",
                    "content": (
                        f"User question:\n{query}\n\n"
                        f"top_measures:\n{json.dumps(top_rows, ensure_ascii=False, default=str)}\n\n"
                        f"recent_changes:\n{json.dumps(changed_rows, ensure_ascii=False, default=str)}"
                    ),
                },
            ],
            max_tokens=self.max_tokens,
        )
        return resp.choices[0].message.content

    @staticmethod
    def _has_scope(structured: dict) -> bool:
        return bool(structured.get("countries") or structured.get("sectors")
                    or structured.get("policy_areas"))

    # ---- changes-only narrative (class 8) ---- #
    def _summarise_changes(self, query: str, changed_rows: list[dict]) -> str:
        cy, py = self.current_year, self.prev_year
        resp = self.client.chat.completions.create(
            model=self.model,
            messages=[
                {
                    "role": "system",
                    "content": (
                        "You are an STRI regulatory analyst. You receive a user question and a "
                        f"JSON list of the most recent STRI score changes ({py}->{cy}). Each item "
                        "has country, sector, policy_area, measure, score, delta (delta>0 tightened, "
                        "delta<0 eased), direction, optional score_trajectory and answer_changes. "
                        "Summarise the latest changes: which countries / sectors / measures moved, "
                        "by how much, and in which direction. Group by country when several are "
                        "present. If the list is empty, say there were no recent changes for the "
                        "requested scope. Do not invent changes beyond the list."
                    ),
                },
                {
                    "role": "user",
                    "content": (
                        f"User question:\n{query}\n\n"
                        f"recent_changes:\n{json.dumps(changed_rows, ensure_ascii=False, default=str)}"
                    ),
                },
            ],
            max_tokens=self.max_tokens,
        )
        return resp.choices[0].message.content

    # ---- entrypoint: context for summaries / score / comparative / reforms ---- #
    def invoke(self, query: str) -> dict:
        structured = self._structure_query(query)
        sub = self._filter_scope(structured)
        if sub.empty:
            return {
                "qualitative_rows": [],
                "changed_rows": [],
                "message": "No regulatory measures match this query in the qualitative database.",
            }

        top_rows = self._to_records(self._top_measures(sub))
        # Only include recent changes when a country/sector/policy scope was resolved,
        # so a country summary never leaks other countries' changes. (For an explicit
        # cross-country listing, use latest_changes / the Changes query class instead.)
        if self._has_scope(structured):
            changed_rows = self._to_records(self._recent_changes(sub), with_delta=True)
        else:
            changed_rows = []
        narrative = self._summarise(query, top_rows, changed_rows)
        return {
            "qualitative_rows": top_rows,
            "changed_rows": changed_rows,
            "message": narrative,
        }

    # ---- entrypoint: "latest changes" listing (Changes query class) ---- #
    def latest_changes(self, query: str) -> dict:
        """List the most recent score changes for the resolved scope.

        Empty country scope is intentional here and means *all countries*; a
        country or group of countries narrows it; a sector/policy area narrows
        it further.
        """
        structured = self._structure_query(query)
        sub = self._filter_scope(structured)
        changed_rows = self._to_records(self._recent_changes(sub), with_delta=True)
        narrative = self._summarise_changes(query, changed_rows)
        return {
            "qualitative_rows": [],
            "changed_rows": changed_rows,
            "message": narrative,
        }