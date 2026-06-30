# multi_db_agent.py
import json
from openai import OpenAI
from .agent import Agent as QuantAgent
from .reforms_agent import ReformsAgent
from .qualitative_agent import QualitativeAgent
from .prompt import CLASSIFICATION_PROMPT, ANSWER_PROMPT, GUARDRAIL_PROMPT

# Classes that should be enriched with qualitative regulatory context.
# Excluded: 0 (general), 4 (definition), 5 (unrelated).
_QUALITATIVE_CLASSES = {1, 2, 3, 6, 7}


class MultiDBAgent:
    def __init__(self, df_quant, df_reforms, df_qual=None, model: str = "gpt-4.1-mini",
                 max_tokens: int = 4096, qual_columns=None, qual_policy_area_map=None):
        self.client = OpenAI()
        self.model = model
        self.max_tokens = max_tokens
        self.quant_agent = QuantAgent(df_quant, model=model, max_tokens=max_tokens)
        self.reforms_agent = ReformsAgent(df_reforms, model=model, max_tokens=max_tokens)
        self.qual_agent = (
            QualitativeAgent(df_qual, model=model, max_tokens=max_tokens,
                             columns=qual_columns, policy_area_map=qual_policy_area_map)
            if df_qual is not None else None
        )

    # --- compliance ---
    def _check_compliance(self, query: str) -> int:
        resp = self.client.chat.completions.create(
            model=self.model,
            messages=[
                {"role": "developer", "content": GUARDRAIL_PROMPT},
                {"role": "user", "content": query},
            ],
            max_tokens=1,
        )
        try:
            print("Compliance response:", resp.choices[0].message.content.strip())
            return int(resp.choices[0].message.content.strip())
        except Exception:
            return 0

    # --- classification ---
    def _classify(self, query: str) -> int:
        resp = self.client.chat.completions.create(
            model=self.model,
            messages=[
                {"role": "developer", "content": CLASSIFICATION_PROMPT},
                {"role": "user", "content": query},
            ],
            max_tokens=1,
        )
        try:
            print("Classification response:", resp.choices[0].message.content.strip())
            return int(resp.choices[0].message.content.strip())
        except Exception:
            return 5

    # --- qualitative enrichment for non-summary classes (1,2,3,7) ---
    def _enrich_with_qualitative(self, query: str, base_result):
        """Run the qualitative agent and blend its narrative into base_result['message']."""
        if self.qual_agent is None:
            return base_result
        try:
            qual = self.qual_agent.invoke(query)
        except Exception as e:
            print("Qualitative agent failed:", e)
            return base_result

        rows = qual.get("qualitative_rows") or []
        changed = qual.get("changed_rows") or []
        if not rows and not changed:
            return base_result

        if isinstance(base_result, dict):
            base_msg = base_result.get("message") or ""
        else:
            base_msg = str(base_result)

        fused = self._fuse_messages(query, base_msg, qual["message"])

        if isinstance(base_result, dict):
            base_result["message"] = fused
            base_result["qualitative_rows"] = rows
            base_result["changed_rows"] = changed
            return base_result
        return {
            "message": fused,
            "data": None,
            "fig": None,
            "images": [],
            "reforms_rows": [],
            "qualitative_rows": rows,
            "changed_rows": changed,
        }

    def _fuse_messages(self, query: str, base_msg: str, qual_msg: str) -> str:
        """One LLM call blending the primary answer with qualitative regulatory context."""
        payload = {"primary_answer": base_msg, "qualitative_context": qual_msg}
        resp = self.client.chat.completions.create(
            model=self.model,
            messages=[
                {
                    "role": "developer",
                    "content": (
                        ANSWER_PROMPT
                        + query
                        + "\n\nAdditional instruction: You are given a primary answer and "
                          "qualitative regulatory context (the most impactful measures and how "
                          "they changed). Keep the primary answer intact and weave in the "
                          "qualitative context to explain the underlying regulatory drivers. "
                          "Do not invent scores, measures, or changes. Keep it concise."
                    ),
                },
                {"role": "user", "content": json.dumps(payload, default=str)},
            ],
            max_tokens=self.max_tokens,
        )
        return resp.choices[0].message.content

    # --- fusion for summaries (class 6): quant + reforms + qualitative ---
    def _fuse_summary(self, query: str, quant_result, reforms_result, qualitative_result=None) -> str:
        quant_payload = {"message": quant_result} if isinstance(quant_result, str) else quant_result
        payload = {
            "quantitative_result": quant_payload,
            "reforms_result": reforms_result,
            "qualitative_result": qualitative_result,
        }
        resp = self.client.chat.completions.create(
            model=self.model,
            messages=[
                {
                    "role": "developer",
                    "content": (
                        ANSWER_PROMPT
                        + query
                        + "\n\nAdditional instruction: This is a summary request. "
                          "Use quantitative information for scores, levels and trends; "
                          "reforms information to explain why things changed; and the "
                          "qualitative measures (most impactful measures and their year-by-year "
                          "answer changes) to ground the explanation in specific regulation. "
                          "Do not invent scores, reforms, or measures."
                    ),
                },
                {"role": "user", "content": json.dumps(payload, default=str)},
            ],
            max_tokens=self.max_tokens,
        )
        return resp.choices[0].message.content

    # --- main entrypoint ---
    def invoke(self, query: str):
        compliance = self._check_compliance(query)
        if compliance == 0:
            return {
                "message": (
                    "I’m sorry, but your query appears to be non-compliant with our usage policies. "
                    "Please ensure your question is related to the OECD STRI and does not contain any inappropriate content."
                ),
                "data": None, "fig": None, "images": [], "reforms_rows": [], "qualitative_rows": [], "changed_rows": [],
            }

        q_class = self._classify(query)

        # Not an STRI query
        if q_class == 5:
            return {
                "message": (
                    "I’m sorry, this doesn’t look like a question about the OECD STRI. "
                    "Could you rephrase your question about services trade restrictiveness?"
                ),
                "data": None, "fig": None, "images": [], "reforms_rows": [], "qualitative_rows": [], "changed_rows": [],
            }

        # Latest-changes queries (class 8): changes listing from the qualitative DB
        if q_class == 8:
            if self.qual_agent is None:
                return {
                    "message": "The qualitative/changes database is not currently loaded.",
                    "data": None, "fig": None, "images": [],
                    "reforms_rows": [], "qualitative_rows": [], "changed_rows": [],
                }
            res = self.qual_agent.latest_changes(query)
            return {
                "message": res["message"],
                "data": None, "fig": None, "images": [],
                "reforms_rows": [], "qualitative_rows": [],
                "changed_rows": res.get("changed_rows", []),
            }

        # Reforms-only queries (class 7): reforms DB + qualitative context
        if q_class == 7:
            reforms_result = self.reforms_agent.invoke(query)
            base = {
                "message": reforms_result["message"],
                "data": None, "fig": None, "images": [],
                "reforms_rows": reforms_result.get("reforms_rows", []),
                "qualitative_rows": [], "changed_rows": [],
            }
            return self._enrich_with_qualitative(query, base)

        # Summary queries (class 6): combine all three DBs
        if q_class == 6:
            quant_result = self.quant_agent.invoke(query)
            reforms_result = self.reforms_agent.invoke(query)
            qualitative_result = (
                self.qual_agent.invoke(query) if self.qual_agent is not None else None
            )
            final_message = self._fuse_summary(query, quant_result, reforms_result, qualitative_result)

            out = {
                "message": final_message,
                "data": None, "fig": None, "images": [],
                "reforms_rows": reforms_result.get("reforms_rows", []),
                "qualitative_rows": (qualitative_result or {}).get("qualitative_rows", []),
                "changed_rows": (qualitative_result or {}).get("changed_rows", []),
            }
            if isinstance(quant_result, dict):
                out["data"] = quant_result.get("data")
                out["fig"] = quant_result.get("fig")
                out["images"] = quant_result.get("images", [])
            return out

        # All other STRI queries (classes 0,1,2,3): quantitative DB only.
        quant_result = self.quant_agent.invoke(query)
        if isinstance(quant_result, dict):
            quant_result.setdefault("reforms_rows", [])
            quant_result.setdefault("qualitative_rows", [])
            quant_result.setdefault("changed_rows", [])
        else:
            quant_result = {
                "message": quant_result,
                "data": None, "fig": None, "images": [], "reforms_rows": [], "qualitative_rows": [], "changed_rows": [],
            }

        # Enrich classes 1,2,3 with qualitative context (NOT 0/general).
        if q_class in _QUALITATIVE_CLASSES:
            quant_result = self._enrich_with_qualitative(query, quant_result)
        return quant_result