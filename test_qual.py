#!/usr/bin/env python3
"""
test_qual.py — quick CLI to exercise the QualitativeAgent (and optionally the
full MultiDBAgent) without launching Streamlit.

Run it FROM THE PROJECT ROOT (same place you run `streamlit run app.py`), so the
`src` package and your .streamlit/secrets.toml are found.

Examples
--------
    # single query against the qualitative agent (shows every internal step)
    python test_qual.py "telecom reforms in austria"

    # interactive loop — keep typing queries, Ctrl-D / 'quit' to exit
    python test_qual.py

    # filtering + ranking only, skip the summary LLM call (saves tokens while
    # you're debugging the filters)
    python test_qual.py --no-narrative "legal services foreign equity in france"

    # point at a local pruned DB instead of the config path
    python test_qual.py --qual-db ./qual_pruned.parquet "..."

    # feed a RAW (un-pruned) DB and let the agent drop dead rows itself
    # if your headers differ from the defaults
    python test_qual.py --columns '{"policy_area": "pa_measure", "measure": "pa_measure"}' "..."

    # run the FULL multi-agent pipeline (loads quant + reforms + qual)
    python test_qual.py --full "give me a summary of france"
"""
import os
import sys
import json
import argparse


# --------------------------------------------------------------------------- #
# helpers
# --------------------------------------------------------------------------- #
def resolve_api_key(cli_key):
    """Find an OpenAI key: --api-key > OPENAI_API_KEY env > streamlit secrets."""
    if cli_key:
        return cli_key
    if os.environ.get("OPENAI_API_KEY"):
        return os.environ["OPENAI_API_KEY"]
    try:
        import streamlit as st
        return st.secrets["openai_api_key"]
    except Exception:
        return None


def read_table(path):
    """Load a qualitative DB by extension (bypasses load_data's STRI-specific cleaning)."""
    import pandas as pd
    ext = path.lower().rsplit(".", 1)[-1]
    if ext in ("xlsx", "xls"):
        return pd.read_excel(path)
    if ext == "parquet":
        return pd.read_parquet(path)
    if ext in ("csv", "txt"):
        return pd.read_csv(path, low_memory=False)
    raise ValueError(f"Unsupported DB format: .{ext}")


def fmt_changes(changes):
    if not changes:
        return "—"
    return "; ".join(f"{c['year']}:{c['from']}→{c['to']}" for c in changes)


def print_rows(rows):
    if not rows:
        print("  (none)")
        return
    for i, r in enumerate(rows, 1):
        head = f"  {i}. [{r.get('country')}/{r.get('sector')}] {r.get('policy_area')} — score={r.get('score')}"
        if "delta" in r:
            head += f"  Δ{r.get('delta_years')}={r.get('delta')} ({r.get('direction')})"
        print(head)
        print(f"     measure : {r.get('measure')}")
        if r.get("answer_changes"):
            print(f"     answer  : {fmt_changes(r.get('answer_changes'))}")
        traj = r.get("score_trajectory")
        if traj:
            print("     STRI/yr : " + ", ".join(f"{y}:{v}" for y, v in traj.items()))
        if r.get("sources"):
            print(f"     sources : {', '.join(map(str, r.get('sources')))}")


def hr(label=""):
    line = "-" * 70
    print(f"\n{line}" + (f" {label}" if label else ""))


# --------------------------------------------------------------------------- #
# qualitative-only run (shows internals)
# --------------------------------------------------------------------------- #
def run_qual(agent, query, narrative=True):
    hr("STRUCTURED QUERY")
    structured = agent._structure_query(query)
    print(json.dumps(structured, indent=2, ensure_ascii=False))

    sub = agent._filter_scope(structured)
    scoped = agent._has_scope(structured)
    print(f"\n(rows in scope: {len(sub)} | scope resolved: {scoped})")

    top = agent._to_records(agent._top_measures(sub))
    hr(f"TOP {agent.top_n} CURRENT DRIVERS (by STRI_{agent.current_year})")
    print_rows(top)

    hr(f"RECENT CHANGES ({agent.prev_year}->{agent.current_year})")
    if scoped:
        changed = agent._to_records(agent._recent_changes(sub), with_delta=True)
        print_rows(changed)
    else:
        changed = []
        print("  (suppressed — no country/sector/policy scope; use --changes for an "
              "all-countries listing)")

    hr("NARRATIVE")
    if not narrative:
        print("  (skipped via --no-narrative)")
    elif not top and not changed:
        print("  (skipped — nothing to summarise)")
    else:
        print(agent._summarise(query, top, changed))


def run_changes(agent, query, narrative=True):
    """Exercise the Changes query class: empty country scope = all countries."""
    hr("STRUCTURED QUERY")
    structured = agent._structure_query(query)
    print(json.dumps(structured, indent=2, ensure_ascii=False))

    sub = agent._filter_scope(structured)
    print(f"\n(rows in scope: {len(sub)})")

    changed = agent._to_records(agent._recent_changes(sub), with_delta=True)
    hr(f"LATEST CHANGES ({agent.prev_year}->{agent.current_year})")
    print_rows(changed)

    hr("NARRATIVE")
    if not narrative:
        print("  (skipped via --no-narrative)")
    elif not changed:
        print("  (no recent changes for this scope)")
    else:
        print(agent._summarise_changes(query, changed))


# --------------------------------------------------------------------------- #
# full multi-agent run
# --------------------------------------------------------------------------- #
def run_full(agent, query):
    hr("MULTIDBAGENT RESULT")
    result = agent.invoke(query)
    if not isinstance(result, dict):
        print(result)
        return

    print("\nmessage:\n" + (result.get("message") or "(none)"))

    qrows = result.get("qualitative_rows") or []
    print(f"\nqualitative_rows: {len(qrows)}")
    print_rows(qrows)

    rrows = result.get("reforms_rows") or []
    print(f"\nreforms_rows: {len(rrows)}")

    print(f"fig present : {result.get('fig') is not None}")
    print(f"images      : {len(result.get('images') or [])}")


# --------------------------------------------------------------------------- #
# main
# --------------------------------------------------------------------------- #
def main():
    ap = argparse.ArgumentParser(description="Test the QualitativeAgent without Streamlit.")
    ap.add_argument("query", nargs="?", help="A single query. Omit for interactive mode.")
    ap.add_argument("--full", action="store_true", help="Run the full MultiDBAgent pipeline.")
    ap.add_argument("--qual-db", help="Path to the qualitative DB (default: config.QUAL_DATA_PATH).")
    ap.add_argument("--no-narrative", action="store_true", help="Skip the summary LLM call (qual mode).")
    ap.add_argument("--changes", action="store_true",
                    help="Run the 'latest changes' listing (Changes class); empty country = all.")
    ap.add_argument("--top-n", type=int, default=10, help="How many top measures to return (default 10).")
    ap.add_argument("--columns", help='JSON override for column names, e.g. \'{"measure":"col"}\'.')
    ap.add_argument("--api-key", help="OpenAI key (else uses env var or streamlit secrets).")
    args = ap.parse_args()

    key = resolve_api_key(args.api_key)
    if key:
        os.environ["OPENAI_API_KEY"] = key
    else:
        print("WARNING: no OpenAI key found (set OPENAI_API_KEY, pass --api-key, "
              "or run from a dir with .streamlit/secrets.toml). API calls will fail.\n")

    columns = json.loads(args.columns) if args.columns else None

    # imports deferred so --help works even if the package/secrets aren't set up
    try:
        from src.qualitative_agent import QualitativeAgent
    except Exception as e:
        sys.exit(f"Failed to import src.qualitative_agent ({e}).\n"
                 "Run this from the project root, with .streamlit/secrets.toml present.")

    # resolve DB path
    qual_path = args.qual_db
    if qual_path is None:
        try:
            from src.config import QUAL_DATA_PATH
            qual_path = QUAL_DATA_PATH
        except Exception:
            sys.exit("No --qual-db given and config.QUAL_DATA_PATH is not defined.")

    print(f"Loading qualitative DB: {qual_path}")
    df_qual = read_table(qual_path)
    print(f"  {len(df_qual):,} rows, columns: {list(df_qual.columns)}")

    if args.full:
        from src.multi_agent import MultiDBAgent
        from src.data_loader import load_data
        from src.config import NEW_DATA_PATH, REFORMS_DATA_PATH
        print("Loading quantitative + reforms DBs ...")
        df_quant = load_data(NEW_DATA_PATH)
        df_reforms = load_data(REFORMS_DATA_PATH)
        agent = MultiDBAgent(df_quant, df_reforms, df_qual=df_qual)
        runner = lambda q: run_full(agent, q)
    else:
        agent = QualitativeAgent(df_qual, columns=columns, top_n=args.top_n)
        if args.changes:
            runner = lambda q: run_changes(agent, q, narrative=not args.no_narrative)
        else:
            runner = lambda q: run_qual(agent, q, narrative=not args.no_narrative)

    print(f"Agent ready (top_n={args.top_n}, mode="
          f"{'full' if args.full else 'qualitative'}).")

    # single-shot or interactive
    if args.query:
        runner(args.query)
        return

    print("\nInteractive mode — type a query, 'quit' or Ctrl-D to exit.")
    while True:
        try:
            q = input("\n> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not q:
            continue
        if q.lower() in ("quit", "exit", "q"):
            break
        try:
            runner(q)
        except Exception as e:
            print(f"ERROR: {type(e).__name__}: {e}")


if __name__ == "__main__":
    main()