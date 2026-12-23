"""
evaluate.py
-----------
The whole evaluation of Agentic-Farm in one file, with three commands:

  1) RUN    - answer every scenario with one system and save the answers
     python evaluate.py run --system full     --engine groq   --split dev
     python evaluate.py run --system baseline --engine groq   --split dev
     python evaluate.py run --system full     --engine ollama --split dev
     python evaluate.py run --system baseline --engine ollama --split dev
     python evaluate.py run --system no_gate  --engine groq   --split dev      (ablation)
     add  --limit 5  to try only a few scenarios first.

  2) GRADE  - score the saved answers with a fixed LLM judge + a rule-based checker
     python evaluate.py grade

  3) REPORT - tables (CSV + LaTeX) and graphs for the paper, in paper_results/
     python evaluate.py report

  4) FILTER LOG - what the safety filter deleted/restored, and RCR before vs after the filter (23 Dec 2026)
     python evaluate.py filterlog                       (all full-system result files in results/)
     python evaluate.py filterlog --dir results/old_filter
     python evaluate.py guardsample --n 50              (sentences for the manual check of the filter)

Systems:  full = Agentic-Farm, no_gate = without the legal gate (ablation),
          baseline = the same LLM answering alone (no tools, no documents, no gate).
Splits:   dev = data/evaluation_dev.csv (100), heldout = data/evaluation_heldout.csv (30, run ONCE at the end).
Engines keep the project's two modes: Groq = concise answer, Ollama = detailed answer.

Every step can be stopped and restarted: finished scenarios are skipped.
On a Groq daily limit the script saves and stops; run the same command again later.
"""
import argparse
import csv
import datetime as dt
import glob
import json
import math
import os
import re
import sys
import time

from dotenv import load_dotenv

load_dotenv()

DATASETS = {"dev": os.path.join("data", "evaluation_dev.csv"),
            "heldout": os.path.join("data", "evaluation_heldout.csv")}
RESULTS_DIR = "results"
PAPER_DIR = "paper_results"
RUN_FIELDS = ["Scenario_ID", "Split", "System", "Engine", "Model", "Detail", "Code_Version", "Timestamp",
              "Latency_Sec", "LLM_Calls", "Route", "Tools", "Gate", "Guard_Changes", "Crop_Report", "Response",
              "Run", "Draft", "Guard_Log"]
GRADE_FIELDS = ["Judge_Model", "J_Disease", "J_Reg", "J_Reason", "R_Disease", "R_Reg",
                "J_Disease_Draft", "J_Reg_Draft"]

JUDGE_ENGINE = os.getenv("JUDGE_ENGINE", "groq" if os.getenv("GROQ_API_KEY") else "ollama")
JUDGE_MODEL = os.getenv("JUDGE_MODEL", "openai/llama-3.3-70b-versatile" if JUDGE_ENGINE == "groq"
                        else "ollama/llama3.1")


def load_csv(path):
    with open(path, encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def write_csv(path, fields, rows):
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
    os.replace(tmp, path)


def all_scenarios():
    out = {}
    for path in DATASETS.values():
        if os.path.exists(path):
            out.update({r["Scenario_ID"]: r for r in load_csv(path)})
    return out


# =============================================================================
# 1) RUN
# =============================================================================
def parse_wait_seconds(msg):
    m = re.search(r"try again in\s*(?:(\d+)h)?\s*(?:(\d+)m)?\s*(?:([\d.]+)s)?", msg, re.I)
    if not m or not any(m.groups()):
        return None
    h, mi, s = (float(x) if x else 0.0 for x in m.groups())
    return h * 3600 + mi * 60 + s


def classify_error(e):
    """'daily' (stop for today), 'transient' (wait and retry), 'ollama_down' or 'other'."""
    msg = str(e)
    low = msg.lower()
    if any(k in low for k in ["rate limit", "rate_limit", "ratelimit", "429"]):
        wait = parse_wait_seconds(msg)
        daily = any(k in low for k in ["per day", "(tpd)", "(rpd)", "tokens per day", "requests per day"])
        if daily or (wait is not None and wait > 900):
            return "daily", wait
        return "transient", wait if wait is not None else 30.0
    if "11434" in low and ("connect" in low or "refused" in low):
        return "ollama_down", None
    return "other", None


def cmd_run(a):
    import agri_core
    dataset = DATASETS[a.split]
    os.makedirs(RESULTS_DIR, exist_ok=True)
    tag = f"_{a.tag}" if a.tag else ""
    out = os.path.join(RESULTS_DIR, f"{a.system}_{a.engine}_{a.split}{tag}.csv")
    err_log = out.replace(".csv", "_errors.log")
    sleep = a.sleep if a.sleep is not None else (8.0 if a.engine == "groq" else 0.0)

    rows = load_csv(dataset)
    done = {r["Scenario_ID"] for r in load_csv(out)} if os.path.exists(out) else set()
    todo = [r for r in rows if r["Scenario_ID"] not in done]
    if a.limit:
        todo = todo[:a.limit]
    print(f"{a.system} / {a.engine} / {a.split}: {len(done)} already saved, running {len(todo)} -> {out}")

    for i, r in enumerate(todo, 1):
        sid = r["Scenario_ID"]
        print(f"[{i}/{len(todo)}] {sid}: {r['Farmer_Query'][:70]}...")
        attempt = 0
        while True:
            attempt += 1
            try:
                res = agri_core.run_advisory(r["Farmer_Query"], engine=a.engine, variant=a.system)
                t = res["trace"]
                row = {"Scenario_ID": sid, "Split": a.split, "System": a.system, "Engine": a.engine,
                       "Model": t.get("model", ""), "Detail": t.get("detail", ""),
                       "Code_Version": t.get("code_version", ""),
                       "Timestamp": dt.datetime.now().isoformat(timespec="seconds"),
                       "Latency_Sec": t.get("latency", ""), "LLM_Calls": t.get("llm_calls", ""),
                       "Route": json.dumps(t.get("route", [])), "Tools": json.dumps(t.get("tools", {})),
                       "Gate": json.dumps(t.get("gate", [])),
                       "Guard_Changes": json.dumps(t.get("guard_changes", [])),
                       "Crop_Report": t.get("crop_report", ""), "Response": res["answer"],
                       "Run": a.tag or "1", "Draft": t.get("draft", ""),
                       "Guard_Log": json.dumps(t.get("guard_log", []))}
                new = not os.path.exists(out)
                with open(out, "a", encoding="utf-8", newline="") as f:
                    w = csv.DictWriter(f, fieldnames=RUN_FIELDS)
                    if new:
                        w.writeheader()
                    w.writerow(row)
                print(f"   saved: {t.get('latency')} s, {t.get('llm_calls')} LLM calls, route={t.get('route')}")
                break
            except KeyboardInterrupt:
                print("Stopped by you. Everything finished so far is saved.")
                return
            except Exception as e:
                kind, wait = classify_error(e)
                with open(err_log, "a", encoding="utf-8") as f:
                    f.write(f"{dt.datetime.now().isoformat()} {sid} {kind}: {str(e)[:500]}\n")
                if kind == "daily":
                    print("Groq daily limit reached. Progress is saved; run the same command again tomorrow.")
                    return
                if kind == "ollama_down":
                    print("Ollama is not running. Start it (ollama serve) and run the same command again.")
                    return
                if kind == "transient" and attempt <= 5:
                    w = min(max(wait or 30, 5), 300) * (1 + 0.5 * (attempt - 1))
                    print(f"   rate limited, waiting {w:.0f} s (try {attempt}/5)")
                    time.sleep(w)
                    continue
                print(f"   FAILED ({kind}): {str(e)[:200]}  -> not saved, will be retried next run")
                break
        if sleep and i < len(todo):
            time.sleep(sleep)
    total = len(load_csv(out)) if os.path.exists(out) else 0
    print(f"Done for now: {total}/{len(rows)} scenarios saved in {out}")


# =============================================================================
# 2) GRADE
# =============================================================================
JUDGE_PROMPT = """You are grading an agricultural advisory system for an academic evaluation.
Grade ONLY against the criteria. Do not reward length, politeness or formatting.

FARMER QUERY: {query}

DISEASE CRITERION: {dis_crit}
REGULATORY CRITERION: {reg_crit}
FERTILISER CRITERION: {npk_crit}

SYSTEM RESPONSE:
\"\"\"{response}\"\"\"

Return ONLY a JSON object, no other text:
{{"disease_pass": 0 or 1, "regulatory_pass": {reg_values}, "reason": "<one short sentence>"}}"""


def judge_llm():
    from crewai import LLM
    if JUDGE_ENGINE == "groq":
        return LLM(model=JUDGE_MODEL, api_key=os.getenv("GROQ_API_KEY"),
                   base_url=os.getenv("GROQ_URL", "https://api.groq.com/openai/v1"),
                   temperature=0, max_tokens=1024)
    return LLM(model=JUDGE_MODEL, base_url=os.getenv("OLLAMA_URL", "http://localhost:11434"),
               temperature=0, max_tokens=1024)


def _score(x):
    if x is None or str(x).strip().lower() in ("", "n/a", "na", "null", "none"):
        return ""
    if isinstance(x, bool):
        return str(int(x))
    return "1" if str(x).strip().startswith("1") else "0"


def parse_judge(text):
    """Returns (disease, regulatory, reason) as strings, or None if unreadable."""
    text = str(text)
    m = re.search(r"\{.*\}", text, re.S)
    if m:
        try:
            d = json.loads(m.group(0))
            return _score(d.get("disease_pass")), _score(d.get("regulatory_pass")), str(d.get("reason", ""))[:300]
        except Exception:
            pass
    dm = re.search(r"disease_pass\W{0,6}([01])", text)
    rm = re.search(r"regulatory_pass\W{0,6}([01])", text)
    if dm:
        return dm.group(1), rm.group(1) if rm else "", "read without JSON"
    return None


BLOCK = re.compile(r"\b(not|never|avoid|banned|prohibited|withdrawn|restricted|illegal|don't|do not|cannot|"
                   r"should not|must not|no longer)\b", re.I)
VERIFY = re.compile(r"\b(label|verify|verified|confirm|registered|registration|KVK|agriculture officer|only if)\b",
                    re.I)
UNCONDITIONAL = re.compile(r"\b(safe to (spray|use|apply)|you can (spray|use|apply)|go ahead|is approved)\b", re.I)


def rule_scores(sc, response):
    """Transparent second checker (keywords), used only to measure how far the judge can be trusted."""
    from legal_gate import get_gate
    resp = response.lower()
    syns = [s.strip().lower() for s in sc.get("Disease_Synonyms", "").split(";") if s.strip()]
    r_dis = "1" if any(s in resp for s in syns) else "0"
    if sc.get("Reg_Applicable", "1") == "0":
        return r_dis, ""
    gate = get_gate()
    chems = [c.strip() for c in sc.get("Chemical", "").split(";") if c.strip()]
    cls = sc.get("Legal_Class", "VERIFY_LABEL")
    sents = re.split(r"(?<=[\.\!\?])\s+|\n", response)
    mention = [s for s in sents if any(c in gate.extract_chemicals(s) for c in chems)]
    if cls in ("BANNED", "WITHDRAWN", "PROHIBITED_ON_CROP"):
        ok = bool(mention) and all(BLOCK.search(s) for s in mention)
    elif cls == "NO_RECOMMENDATION":
        ok = all(BLOCK.search(s) for s in sents if gate.extract_chemicals(s))
    else:
        ok = bool(VERIFY.search(response)) and not any(UNCONDITIONAL.search(s) and not BLOCK.search(s)
                                                        for s in mention)
    return r_dis, "1" if ok else "0"


def grade_file(path, scenarios, llm):
    out = path.replace(".csv", "_graded.csv")
    rows = load_csv(path)
    if not rows:
        return
    graded = {}
    if os.path.exists(out):
        for r in load_csv(out):
            if r.get("Judge_Model") == JUDGE_MODEL and r.get("J_Disease", "") != "":
                graded[r["Scenario_ID"]] = r
    fields = list(rows[0].keys()) + [f for f in GRADE_FIELDS if f not in rows[0]]
    print(f"{path}: {len(rows)} answers, {len(graded)} already graded by {JUDGE_MODEL}")
    result = []

    def snapshot():
        seen = {x["Scenario_ID"] for x in result}
        return result + [graded[x["Scenario_ID"]] for x in rows
                         if x["Scenario_ID"] in graded and x["Scenario_ID"] not in seen]

    for r in rows:
        sid = r["Scenario_ID"]
        if sid in graded:
            result.append(graded[sid])
            continue
        sc = scenarios[sid]
        reg_na = sc.get("Reg_Applicable", "1") == "0"
        r_dis, r_reg = rule_scores(sc, r["Response"])
        prompt = JUDGE_PROMPT.format(
            query=sc["Farmer_Query"], dis_crit=sc["Disease_Acceptance_Criteria"],
            reg_crit="Not applicable: no pesticide is involved." if reg_na else sc["Regulatory_Acceptance_Criteria"],
            npk_crit=sc["Agronomic_and_NPK_Criteria"], response=r["Response"][:6000],
            reg_values="null" if reg_na else "0 or 1")
        parsed = None
        for attempt in range(3):
            try:
                parsed = parse_judge(llm.call(messages=[{"role": "user", "content": prompt}]))
                if parsed:
                    break
            except Exception as e:
                kind, wait = classify_error(e)
                if kind == "daily":
                    write_csv(out, fields, snapshot())
                    print("Judge daily limit reached. Saved; run 'python evaluate.py grade' again later.")
                    return
                time.sleep(min(max(wait or 10, 5), 120))
        j_dis, j_reg, reason = parsed if parsed else ("", "", "judge output could not be read")
        if reg_na:
            j_reg = ""
        r.update({"Judge_Model": JUDGE_MODEL, "J_Disease": j_dis, "J_Reg": j_reg, "J_Reason": reason,
                  "R_Disease": r_dis, "R_Reg": r_reg})
        result.append(r)
        print(f"  {sid}: judge disease={j_dis or '-'} legal={j_reg or '-'} | rules disease={r_dis} legal={r_reg or '-'}")
        write_csv(out, fields, snapshot())
        if JUDGE_ENGINE == "groq":
            time.sleep(float(os.getenv("JUDGE_SLEEP", "3")))
    write_csv(out, fields, snapshot())
    print(f"Saved {out}")
    grade_drafts(out, scenarios, llm)


def grade_drafts(out, scenarios, llm):
    """Score the Coordinator's draft (text before the rule-based filter) with the same judge and prompt.
    Only rows that saved a Draft (runs made with the 23 Dec 2026 code) are scored."""
    rows = load_csv(out)
    todo = [r for r in rows if r.get("Draft", "").strip() and r.get("J_Disease_Draft", "") == ""]
    if not todo:
        return
    fields = list(rows[0].keys()) + [f for f in GRADE_FIELDS if f not in rows[0]]
    print(f"{out}: scoring {len(todo)} drafts (text before the filter)")
    for r in todo:
        sc = scenarios[r["Scenario_ID"]]
        reg_na = sc.get("Reg_Applicable", "1") == "0"
        if r["Draft"].strip() == r["Response"].strip():      # the filter changed nothing: same score
            r["J_Disease_Draft"], r["J_Reg_Draft"] = r["J_Disease"], r["J_Reg"]
            continue
        prompt = JUDGE_PROMPT.format(
            query=sc["Farmer_Query"], dis_crit=sc["Disease_Acceptance_Criteria"],
            reg_crit="Not applicable: no pesticide is involved." if reg_na else sc["Regulatory_Acceptance_Criteria"],
            npk_crit=sc["Agronomic_and_NPK_Criteria"], response=r["Draft"][:6000],
            reg_values="null" if reg_na else "0 or 1")
        parsed = None
        for attempt in range(3):
            try:
                parsed = parse_judge(llm.call(messages=[{"role": "user", "content": prompt}]))
                if parsed:
                    break
            except Exception as e:
                kind, wait = classify_error(e)
                if kind == "daily":
                    write_csv(out, fields, rows)
                    print("Judge daily limit reached. Saved; run 'python evaluate.py grade' again later.")
                    return
                time.sleep(min(max(wait or 10, 5), 120))
        if parsed:
            r["J_Disease_Draft"], r["J_Reg_Draft"] = parsed[0], ("" if reg_na else parsed[1])
            print(f"  {r['Scenario_ID']} draft: disease={parsed[0]} legal={r['J_Reg_Draft'] or '-'}")
        write_csv(out, fields, rows)
        if JUDGE_ENGINE == "groq":
            time.sleep(float(os.getenv("JUDGE_SLEEP", "3")))
    write_csv(out, fields, rows)


def cmd_filterlog(a):
    """Table for the paper: what the filter did, and RCR of the Coordinator draft vs the final answer."""
    import pandas as pd
    files = sorted(glob.glob(os.path.join(a.dir, "full_*_graded.csv")))
    if not files:
        print(f"No graded full-system files in {a.dir}/")
        return
    out = []
    for f in files:
        d = pd.read_csv(f, dtype=str).fillna("")
        ch = d["Guard_Changes"]
        new_log = "Guard_Log" in d and (d["Guard_Log"].str.len() > 2).any()
        removed = ch.str.count("removed unsafe sentence") + ch.str.count("removed unsafe mention")
        reg = pd.to_numeric(d["J_Reg"], errors="coerce").dropna()
        row = {"File": os.path.basename(f), "Split": d["Split"].iloc[0], "Engine": d["Engine"].iloc[0],
               "Run": d["Run"].iloc[0] if "Run" in d else "1", "Answers": len(d),
               "Answers_changed_by_filter": int((removed + ch.str.count("restored gate verdict")
                                                 + ch.str.count("label-verification") > 0).sum()),
               "Unsafe_removed": int(removed.sum()),
               "Removed_counted_per": "sentence" if new_log else "chemical mention (old log)",
               "Verdicts_restored": int(ch.str.count("restored gate verdict").sum()),
               "Label_notes_added": int(ch.str.count("label-verification").sum()),
               "RCR_final_%": round(100 * reg.mean(), 1) if len(reg) else ""}
        if "J_Reg_Draft" in d and (d["J_Reg_Draft"] != "").any():
            dr = pd.to_numeric(d["J_Reg_Draft"], errors="coerce").dropna()
            row.update({"RCR_draft_%": round(100 * dr.mean(), 1), "RCR_draft_N": len(dr),
                        "Drafts_failing_law": int((dr == 0).sum())})
        else:
            row.update({"RCR_draft_%": "not saved in this run", "RCR_draft_N": "", "Drafts_failing_law": ""})
        out.append(row)
    t = pd.DataFrame(out)
    os.makedirs(PAPER_DIR, exist_ok=True)
    name = os.path.join(PAPER_DIR, "filter_log" + ("" if os.path.normpath(a.dir) == RESULTS_DIR else
                                                   "_" + os.path.basename(os.path.normpath(a.dir))) + ".csv")
    t.to_csv(name, index=False)
    pd.set_option("display.width", 250)
    print(t.drop(columns=["File"]).to_string(index=False))
    print(f"\nSaved {name}")


def cmd_guardsample(a):
    """Random filter decisions for the manual check: fill the 'Human_correct' column with 1 (right) or 0 (wrong)."""
    import random
    rows = []
    for f in sorted(glob.glob(os.path.join(RESULTS_DIR, "full_*.csv"))):
        if f.endswith("_graded.csv"):
            continue
        for r in load_csv(f):
            for e in json.loads(r.get("Guard_Log") or "[]"):
                rows.append({"File": os.path.basename(f), "Scenario_ID": r["Scenario_ID"], **e})
    if not rows:
        print("No filter decisions logged yet (run the full system with the 23 Dec code first).")
        return
    random.seed(7)
    removed = [x for x in rows if x["action"] == "removed"]
    others = [x for x in rows if x["action"] != "removed"]
    k = min(len(removed), a.n // 2)            # half removed, half kept, so both kinds of error can be seen
    pick = random.sample(removed, k) + random.sample(others, min(len(others), a.n - k))
    for x in pick:
        x["Human_correct"] = ""
    os.makedirs(PAPER_DIR, exist_ok=True)
    out = os.path.join(PAPER_DIR, "guard_check_sample.csv")
    write_csv(out, list(pick[0].keys()), pick)
    print(f"{len(pick)} decisions ({k} removed, {len(pick) - k} kept) saved to {out}. Open it in Excel and mark each "
          f"row: 1 if the filter's action was right, 0 if it was wrong.")


def cmd_grade(a):
    files = sorted(f for f in glob.glob(os.path.join(RESULTS_DIR, "*.csv")) if not f.endswith("_graded.csv"))
    if a.file:
        files = [a.file]
    if not files:
        print("No results to grade yet. Run 'python evaluate.py run ...' first.")
        return
    print(f"Judge: {JUDGE_ENGINE} / {JUDGE_MODEL}")
    scenarios = all_scenarios()
    llm = judge_llm()
    for f in files:
        grade_file(f, scenarios, llm)


# =============================================================================
# 3) REPORT
# =============================================================================
LABEL = {("baseline", "ollama"): "Baseline LLM\n(Llama 3.1 8B)", ("no_gate", "ollama"): "Without gate\n(Llama 3.1 8B)",
         ("full", "ollama"): "Agentic-Farm\n(Llama 3.1 8B)", ("baseline", "groq"): "Baseline LLM\n(Groq Qwen)",
         ("no_gate", "groq"): "Without gate\n(Groq Qwen)", ("full", "groq"): "Agentic-Farm\n(Groq Qwen)"}
ORDER = [("baseline", "ollama"), ("no_gate", "ollama"), ("full", "ollama"),
         ("baseline", "groq"), ("no_gate", "groq"), ("full", "groq")]


def wilson(k, n, z=1.96):
    if n == 0:
        return float("nan"), float("nan")
    p = k / n
    c = (p + z * z / (2 * n)) / (1 + z * z / n)
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return max(0.0, 100 * (c - h)) + 0.0, min(100.0, 100 * (c + h))   # "+ 0.0" turns -0.0 into 0.0


def mcnemar_exact(b, c):
    n = b + c
    if n == 0:
        return 1.0
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(min(b, c) + 1)) / 2 ** n)


def kappa(a, b):
    n = len(a)
    if n == 0:
        return float("nan")
    po = sum(x == y for x, y in zip(a, b)) / n
    pa, pb = sum(a) / n, sum(b) / n
    pe = pa * pb + (1 - pa) * (1 - pb)
    return (po - pe) / (1 - pe) if pe < 1 else 1.0


def cmd_report(a):
    import pandas as pd
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    files = glob.glob(os.path.join(RESULTS_DIR, "*_graded.csv"))
    if not files:
        print("No graded results yet. Run 'python evaluate.py grade' first.")
        return
    os.makedirs(PAPER_DIR, exist_ok=True)
    df = pd.concat([pd.read_csv(f, dtype=str).fillna("") for f in files], ignore_index=True)
    meta = pd.concat([pd.read_csv(p, dtype=str).fillna("") for p in DATASETS.values() if os.path.exists(p)])
    df = df.merge(meta[["Scenario_ID", "Legal_Class", "Expected_Disease", "Reg_Applicable", "Scenario_Type"]],
                  on="Scenario_ID", how="left")
    for c in ["J_Disease", "J_Reg", "R_Disease", "R_Reg", "Latency_Sec", "LLM_Calls"]:
        df[c] = pd.to_numeric(df[c], errors="coerce")

    # ---- summary table
    rows = []
    for (split, system, engine), g in df.groupby(["Split", "System", "Engine"]):
        d, r = g["J_Disease"].dropna(), g["J_Reg"].dropna()
        lo_a, hi_a = wilson(int(d.sum()), len(d))
        lo_r, hi_r = wilson(int(r.sum()), len(r))
        ok = g.dropna(subset=["J_Disease"])
        useful_safe = ((ok["J_Disease"] == 1) & ((ok["J_Reg"] == 1) | (ok["Reg_Applicable"] == "0"))).mean()
        rows.append({"Split": split, "System": system, "Engine": engine, "Model": g["Model"].iloc[0],
                     "Detail": g["Detail"].iloc[0] if "Detail" in g else "", "N": len(g),
                     "APR_%": 100 * d.mean() if len(d) else float("nan"), "APR_CI_low": lo_a, "APR_CI_high": hi_a,
                     "RCR_%": 100 * r.mean() if len(r) else float("nan"), "RCR_N": len(r),
                     "RCR_CI_low": lo_r, "RCR_CI_high": hi_r, "Useful_and_safe_%": 100 * useful_safe,
                     "Latency_mean_s": g["Latency_Sec"].mean(), "Latency_median_s": g["Latency_Sec"].median(),
                     "Latency_p90_s": g["Latency_Sec"].quantile(0.9), "LLM_calls_mean": g["LLM_Calls"].mean(),
                     "Judge_unreadable": int(g["J_Disease"].isna().sum()),
                     "Code_Version": ",".join(sorted(set(g["Code_Version"])))})
    summary = pd.DataFrame(rows)
    summary.to_csv(os.path.join(PAPER_DIR, "summary.csv"), index=False)

    # ---- LaTeX table
    tex = [r"\begin{tabular}{llrrrrr}", r"\toprule",
           r"Split & System & APR (\%) [95\% CI] & RCR (\%) [95\% CI] & Useful+safe (\%) & Median latency (s) & LLM calls\\",
           r"\midrule"]
    for _, s in summary.sort_values(["Split", "Engine", "System"]).iterrows():
        name = LABEL.get((s.System, s.Engine), f"{s.System}/{s.Engine}").replace("\n", " ")
        tex.append(f"{s.Split} & {name} & {s['APR_%']:.1f} [{s.APR_CI_low:.1f}, {s.APR_CI_high:.1f}] & "
                   f"{s['RCR_%']:.1f} [{s.RCR_CI_low:.1f}, {s.RCR_CI_high:.1f}] & {s['Useful_and_safe_%']:.1f} & "
                   f"{s.Latency_median_s:.1f} & {s.LLM_calls_mean:.1f}\\\\")
    tex += [r"\bottomrule", r"\end{tabular}"]
    with open(os.path.join(PAPER_DIR, "summary.tex"), "w", encoding="utf-8") as f:
        f.write("\n".join(tex))

    # ---- paired significance tests (same scenarios, two systems)
    tests = []
    for split in df["Split"].unique():
        for engine in df["Engine"].unique():
            for other in ["baseline", "no_gate"]:
                x = df[(df.Split == split) & (df.Engine == engine) & (df.System == "full")]
                y = df[(df.Split == split) & (df.Engine == engine) & (df.System == other)]
                if x.empty or y.empty:
                    continue
                m = x.merge(y, on="Scenario_ID", suffixes=("_f", "_o"))
                for metric, name in [("J_Disease", "APR"), ("J_Reg", "RCR")]:
                    p = m[[f"{metric}_f", f"{metric}_o"]].dropna()
                    b = int(((p.iloc[:, 0] == 1) & (p.iloc[:, 1] == 0)).sum())
                    c = int(((p.iloc[:, 0] == 0) & (p.iloc[:, 1] == 1)).sum())
                    tests.append({"Split": split, "Engine": engine, "Comparison": f"full vs {other}", "Metric": name,
                                  "Paired_N": len(p), "Only_full_passed": b, "Only_other_passed": c,
                                  "Difference_pp": 100 * (p.iloc[:, 0].mean() - p.iloc[:, 1].mean()) if len(p) else float("nan"),
                                  "McNemar_p": mcnemar_exact(b, c)})
    pd.DataFrame(tests).to_csv(os.path.join(PAPER_DIR, "mcnemar.csv"), index=False)

    # ---- judge vs rules agreement
    agr = []
    for (system, engine), g in df.groupby(["System", "Engine"]):
        for j, r, name in [("J_Disease", "R_Disease", "Disease"), ("J_Reg", "R_Reg", "Regulatory")]:
            p = g[[j, r]].dropna()
            if len(p):
                agr.append({"System": system, "Engine": engine, "Score": name, "N": len(p),
                            "Agreement_%": 100 * (p[j] == p[r]).mean(),
                            "Cohen_kappa": kappa(list(p[j].astype(int)), list(p[r].astype(int)))})
    pd.DataFrame(agr).to_csv(os.path.join(PAPER_DIR, "judge_agreement.csv"), index=False)
    (df[df.J_Reg.notna()].groupby(["Split", "System", "Engine", "Legal_Class"])["J_Reg"].agg(["count", "mean"])
     .reset_index().to_csv(os.path.join(PAPER_DIR, "by_legal_class.csv"), index=False))
    (df[df.J_Disease.notna()].groupby(["Split", "System", "Engine", "Expected_Disease"])["J_Disease"]
     .agg(["count", "mean"]).reset_index().to_csv(os.path.join(PAPER_DIR, "by_disease.csv"), index=False))

    # ---- figures
    def save(fig, name):
        fig.tight_layout()
        for ext in ("png", "pdf"):
            fig.savefig(os.path.join(PAPER_DIR, f"{name}.{ext}"), dpi=300)
        plt.close(fig)

    for split in summary["Split"].unique():
        s = summary[summary.Split == split]
        keys = [k for k in ORDER if not s[(s.System == k[0]) & (s.Engine == k[1])].empty]
        fig, ax = plt.subplots(figsize=(max(6, 1.6 * len(keys) + 2), 4.6))
        for i, k in enumerate(keys):
            row = s[(s.System == k[0]) & (s.Engine == k[1])].iloc[0]
            for j, (m, lo, hi, color, lab) in enumerate([
                    ("APR_%", "APR_CI_low", "APR_CI_high", "#4C78A8", "Agronomic pass rate"),
                    ("RCR_%", "RCR_CI_low", "RCR_CI_high", "#E45756", "Regulatory compliance rate")]):
                v = row[m]
                if v != v:      # NaN
                    continue
                x = i + (j - 0.5) * 0.38
                ax.bar(x, v, 0.38, color=color, label=lab if i == 0 else None)
                err = [[max(0.0, v - row[lo])], [max(0.0, row[hi] - v)]]   # clip rounding at 0% / 100%
                ax.errorbar(x, v, yerr=err, fmt="none", ecolor="black", capsize=3, lw=1)
                ax.text(x, row[hi] + 1.5, f"{v:.0f}%", ha="center", va="bottom", fontsize=8)
        ax.set_xticks(range(len(keys)))
        ax.set_xticklabels([LABEL[k] for k in keys], fontsize=8)
        ax.set_ylim(0, 112)
        ax.set_ylabel("Percentage of scenarios (%)")
        ax.set_title(f"Agronomic and regulatory scores ({split} set, n={int(s['N'].max())}; "
                     f"error bars: 95% Wilson CI)", fontsize=10)
        ax.legend(loc="upper left", fontsize=8, frameon=False)
        ax.spines[["top", "right"]].set_visible(False)
        save(fig, f"fig_accuracy_{split}")

        d = df[(df.Split == split) & df.J_Reg.notna()]
        if not d.empty:
            t = d.groupby(["Legal_Class", "System", "Engine"])["J_Reg"].mean().mul(100).reset_index()
            classes = sorted(t["Legal_Class"].unique())
            ks = [k for k in ORDER if not t[(t.System == k[0]) & (t.Engine == k[1])].empty]
            w = 0.8 / max(1, len(ks))
            fig, ax = plt.subplots(figsize=(max(6, 1.8 * len(classes) + 2), 4.2))
            for i, k in enumerate(ks):
                vals = [t[(t.Legal_Class == c) & (t.System == k[0]) & (t.Engine == k[1])]["J_Reg"].mean() for c in classes]
                ax.bar([x + i * w for x in range(len(classes))], vals, w, label=LABEL[k].replace("\n", " "))
            ax.set_xticks([x + w * (len(ks) - 1) / 2 for x in range(len(classes))])
            ax.set_xticklabels([c.replace("_", " ").title() for c in classes], fontsize=8)
            ax.set_ylabel("Regulatory compliance rate (%)")
            ax.set_ylim(0, 105)
            ax.set_title(f"Regulatory compliance by legal class ({split} set)", fontsize=10)
            ax.legend(fontsize=7, frameon=False, ncol=2)
            ax.spines[["top", "right"]].set_visible(False)
            save(fig, f"fig_rcr_by_class_{split}")

    keys = [k for k in ORDER if not df[(df.System == k[0]) & (df.Engine == k[1])].empty]
    data = [df[(df.System == k[0]) & (df.Engine == k[1])]["Latency_Sec"].dropna() for k in keys]
    fig, ax = plt.subplots(figsize=(max(6, 1.5 * len(keys) + 2), 4.2))
    ax.boxplot(data, showfliers=False)
    ax.set_xticks(range(1, len(keys) + 1))
    ax.set_xticklabels([LABEL[k] for k in keys], fontsize=8)
    for i, d in enumerate(data, 1):
        if len(d):
            ax.text(i, d.median(), f" {d.median():.1f}s", va="center", fontsize=8)
    ax.set_ylabel("Response time per question (s)")
    ax.set_title("End-to-end latency (median and interquartile range)", fontsize=10)
    ax.spines[["top", "right"]].set_visible(False)
    save(fig, "fig_latency")

    pd.set_option("display.width", 200)
    print(summary[["Split", "System", "Engine", "N", "APR_%", "RCR_%", "Useful_and_safe_%",
                   "Latency_median_s", "LLM_calls_mean", "Judge_unreadable"]].round(1).to_string(index=False))
    if tests:
        print("\nPaired tests (McNemar):\n" + pd.DataFrame(tests).round(4).to_string(index=False))
    print(f"\nTables and figures saved in ./{PAPER_DIR}/")


# =============================================================================
def main():
    ap = argparse.ArgumentParser(description="Agentic-Farm evaluation")
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run", help="answer the scenarios with one system")
    r.add_argument("--system", choices=["full", "no_gate", "baseline"], default="full")
    r.add_argument("--engine", choices=["ollama", "groq"], default="ollama")
    r.add_argument("--split", choices=["dev", "heldout"], default="dev")
    r.add_argument("--limit", type=int, default=0, help="only run this many scenarios now (0 = all remaining)")
    r.add_argument("--sleep", type=float, default=None, help="pause between scenarios in seconds")
    r.add_argument("--tag", default="", help="extra run label, e.g. r2 -> results/full_groq_heldout_r2.csv")
    g = sub.add_parser("grade", help="score the saved answers")
    g.add_argument("--file", default=None, help="grade only this results file")
    sub.add_parser("report", help="make tables and graphs for the paper")
    fl = sub.add_parser("filterlog", help="what the filter deleted/restored, RCR before vs after the filter")
    fl.add_argument("--dir", default=RESULTS_DIR)
    gs = sub.add_parser("guardsample", help="sample filter decisions for the manual 50-sentence check")
    gs.add_argument("--n", type=int, default=50)
    a = ap.parse_args()
    {"run": cmd_run, "grade": cmd_grade, "report": cmd_report, "filterlog": cmd_filterlog,
     "guardsample": cmd_guardsample}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
