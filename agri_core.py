"""
agri_core.py
------------
One shared Agentic-Farm pipeline used by app.py and evaluate.py (and the
baseline), so the app and the paper's numbers come from exactly the same code.

Architecture (matches the paper):
  Coordinator (Python routing + LLM synthesis)
    |- Weather agent     : tool agent  (OpenWeatherMap)          - no LLM call
    |- Soil agent        : tool agent  (Kaggle crop dataset)      - no LLM call
    |- Market agent      : tool agent  (web search)               - no LLM call
    |- Regulatory agent  : tool agent  (deterministic CIB&RC gate) - no LLM call
    |- Crop Health agent : LLM agent   (RAG over ICAR advisories)  - 1 LLM call
    '- Coordinator       : LLM agent   (fuses reports)             - 1 LLM call
  + output guard: deterministic post-check of every chemical in the final answer.

So the full system costs 2 LLM calls per question (the old crew used 5+ calls
plus tool-calling loops), which is what makes 100 Groq scenarios feasible.

Variants (for the paper's comparison and ablation):
  "full"      - everything above
  "no_gate"   - same agents, but legality is judged by the LLM from retrieved
                CIB&RC text (the old behaviour) and no output guard
  "baseline"  - one plain LLM call, no tools, no RAG, no gate
"""
import hashlib
import json
import os
import re
import datetime
import time

import requests
from dotenv import load_dotenv

from legal_gate import get_gate, display_name

load_dotenv()

# ---------------------------------------------------------------------------
# Configuration (override any of these in .env)
# ---------------------------------------------------------------------------
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "ollama/llama3.1")
OLLAMA_URL = os.getenv("OLLAMA_URL", "http://localhost:11434")
GROQ_MODEL = os.getenv("GROQ_MODEL", "openai/qwen/qwen3.8-27b")
GROQ_URL = os.getenv("GROQ_URL", "https://api.groq.com/openai/v1")
DB_PATH = os.getenv("AGRI_DB_PATH", "./knowledge_base/local_agri_db")
ICAR_COLLECTION = os.getenv("ICAR_COLLECTION", "icar_advisories")
CIBRC_COLLECTION = os.getenv("CIBRC_COLLECTION", "cibrc_documents")
LEGACY_COLLECTION = "indian_agri_knowledge"
N_RESULTS = int(os.getenv("RAG_N_RESULTS", "4"))
CROP_CSV = os.getenv("CROP_CSV", "Crop_recommendation.csv")


def code_version():
    """Short hash of the files that define system behaviour (logged with every result)."""
    h = hashlib.sha1()
    for f in ["agri_core.py", "legal_gate.py", os.path.join("data", "cibrc_registry.json")]:
        if os.path.exists(f):
            with open(f, "rb") as fh:
                h.update(fh.read())
    return h.hexdigest()[:10]


def make_llm(engine, max_tokens=900, temperature=0.1):
    from crewai import LLM
    if engine == "groq":
        key = os.getenv("GROQ_API_KEY")
        if not key:
            raise RuntimeError("GROQ_API_KEY missing in .env")
        return LLM(model=GROQ_MODEL, api_key=key, base_url=GROQ_URL,
                   max_tokens=max_tokens, temperature=temperature)
    return LLM(model=OLLAMA_MODEL, base_url=OLLAMA_URL, temperature=temperature, max_tokens=max_tokens)


def model_name(engine):
    return GROQ_MODEL if engine == "groq" else OLLAMA_MODEL


# ---------------------------------------------------------------------------
# PART 1 (Step 5a): context, routing, tool agents, retrieval
# ---------------------------------------------------------------------------
# 1. Context extraction (Coordinator, deterministic part)
# ---------------------------------------------------------------------------
CROP_WORDS = {
    "tomato": "tomato", "potato": "potato", "rice": "rice", "paddy": "rice", "wheat": "wheat",
    "cotton": "cotton", "maize": "maize", "corn": "maize", "grapes": "grapes", "grape": "grapes",
    "chilli": "chilli", "chillies": "chilli", "chili": "chilli", "brinjal": "brinjal",
    "eggplant": "brinjal", "groundnut": "groundnut", "peanut": "groundnut", "okra": "okra",
    "bhindi": "okra", "guava": "guava", "orange": "citrus", "citrus": "citrus", "lemon": "citrus",
    "mango": "mango", "onion": "onion", "soybean": "soybean", "soyabean": "soybean",
    "jowar": "sorghum", "sorghum": "sorghum", "banana": "banana", "sugarcane": "sugarcane",
    "mustard": "mustard", "cabbage": "cabbage", "cauliflower": "cauliflower", "chickpea": "chickpea",
    "gram": "chickpea", "lentil": "lentil", "pomegranate": "pomegranate", "papaya": "papaya",
    "coconut": "coconut", "coffee": "coffee", "jute": "jute", "apple": "apple", "watermelon": "watermelon",
    "muskmelon": "muskmelon", "mungbean": "mungbean", "moong": "mungbean", "blackgram": "blackgram",
    "pigeonpea": "pigeonpeas", "arhar": "pigeonpeas", "tur": "pigeonpeas",
}
# \b at the start so that e.g. "ring" does not match inside "during"
SYMPTOM_WORDS = r"\b(spot|patch|lesion|yellow|curl|hole|wilt|powder|insect|larva|caterpillar|rot|blight|" \
                r"pustule|dry|drying|weed|mosaic|stunt|sticky|honeydew|mildew|rust|borer|streak|tunnel|" \
                r"grub|ring|white|brown|black|silver|disease|pest|damage)"
CHEM_INTENT = r"\b(spray|pesticide|insecticide|fungicide|herbicide|chemical|apply|dose|dealer|shopkeeper)"
MARKET_INTENT = r"\b(price|mandi|sell|market|rate|profit|cost|worth)"
SOIL_INTENT = r"\b(soil|npk|fertili[sz]er|urea|dap|potash|nitrogen|phosph)"
PLANNING_INTENT = r"\b(sow|sowing|plant|planting|transplant|nursery|irrigat|harvest|variety|varieties|seed|grow)"
# words that can follow "in/near/from/at" but are not places
NOT_PLACES = {"my", "the", "a", "an", "our", "this", "that", "his", "her", "field", "farm", "village", "district",
              "area", "harvest", "time", "season", "morning", "evening", "night", "two", "three", "hours", "days",
              "week", "rain", "future", "nursery", "soil", "leaves", "plants", "plant", "crop", "crops", "all",
              "least", "once", "case", "order", "front", "between", "addition", "general", "summer", "winter",
              "kharif", "rabi", "india", "home", "garden", "it", "them", "first", "last", "next"}


def extract_context(query):
    gate = get_gate()
    ql = query.lower()
    crop = ""
    for w, c in CROP_WORDS.items():
        if re.search(r"\b" + w + r"\b", ql):
            crop = c
            break
    loc = ""
    # "in/near/from/at <place>": prefer a capitalised name ("near Pune"); if the farmer typed
    # everything in lower case ("i live in panchkula"), accept a lower-case word instead.
    candidates = [m.group(1) for m in re.finditer(r"\b(?:in|near|from|at)\s+([a-zA-Z]{3,})", query, re.I)]
    candidates = [w for w in candidates if w.lower() not in NOT_PLACES and w.lower() not in CROP_WORDS]
    capitalised = [w for w in candidates if w[0].isupper()]
    if capitalised:
        loc = capitalised[0]
    elif candidates and query == query.lower():
        loc = candidates[0].title()
    npk = None
    m = re.search(r"N\s*[=:]\s*(\d+(?:\.\d+)?).{0,15}?P\s*[=:]\s*(\d+(?:\.\d+)?).{0,15}?K\s*[=:]\s*(\d+(?:\.\d+)?)",
                  query, re.I)
    if m:
        npk = tuple(float(x) for x in m.groups())
    return {
        "crop": crop,
        "location": loc,
        "npk": npk,
        "chemicals": gate.extract_chemicals(query),
        "has_symptoms": bool(re.search(SYMPTOM_WORDS, ql)),
        "chem_intent": bool(re.search(CHEM_INTENT, ql)),
        "market_intent": bool(re.search(MARKET_INTENT, ql)),
        "soil_intent": bool(re.search(SOIL_INTENT, ql)),
        "planning_intent": bool(re.search(PLANNING_INTENT, ql)),
    }


def route(ctx):
    """Selective routing: which specialists does this question need?"""
    r = []
    if ctx["location"]:
        r.append("weather")
    planning = ctx["planning_intent"] and ctx["crop"] and not ctx["has_symptoms"]
    if ctx["npk"] or ctx["soil_intent"] or planning:
        r.append("soil")
    if ctx["has_symptoms"] or planning:
        r.append("crop_health")      # diagnosis mode, or crop-planning mode (sowing time etc.)
    if ctx["chemicals"] or ctx["chem_intent"]:
        r.append("regulatory")
    if ctx["market_intent"]:
        r.append("market")
    return r


# ---------------------------------------------------------------------------
# 2. Tool agents (deterministic)
# ---------------------------------------------------------------------------
_WEATHER_CACHE = {}


def weather_agent(location):
    if not location:
        return {"status": "skipped", "text": "No location given, so live weather was not checked."}
    if location in _WEATHER_CACHE:
        return _WEATHER_CACHE[location]
    key = os.getenv("OPENWEATHER_API_KEY")
    if not key:
        return {"status": "failed", "text": "Weather check failed: OPENWEATHER_API_KEY is missing."}
    try:
        url = "https://api.openweathermap.org/data/2.5/weather"
        data = requests.get(url, params={"q": f"{location},IN", "appid": key, "units": "metric"},
                            timeout=10).json()
        if "main" not in data:
            out = {"status": "failed", "text": f"Weather check failed for {location}: {data.get('message', 'no data')}."}
        else:
            desc = data["weather"][0]["description"]
            rain = data["weather"][0]["main"].lower() in ("rain", "drizzle", "thunderstorm")
            wind = data.get("wind", {}).get("speed", 0)
            advice = ("Rain now: do not spray; wait for a dry window of at least 6 hours." if rain else
                      "High wind: avoid spraying until wind drops." if wind > 4.5 else
                      "No rain reported right now; check the forecast before spraying.")
            out = {"status": "ok",
                   "text": f"Weather in {location}: {data['main']['temp']:.0f} C, {desc}, humidity "
                           f"{data['main']['humidity']}%, wind {wind} m/s. {advice}",
                   "raw": {"temp": data["main"]["temp"], "desc": desc, "humidity": data["main"]["humidity"],
                           "wind": wind, "rain": rain}}
    except Exception as e:
        out = {"status": "failed", "text": f"Weather check failed for {location} ({type(e).__name__})."}
    _WEATHER_CACHE[location] = out
    return out


_CROP_DF = None


def soil_agent(crop, npk):
    global _CROP_DF
    parts = []
    if npk:
        parts.append(f"Farmer's soil values: N={npk[0]:g}, P={npk[1]:g}, K={npk[2]:g} (units and test method "
                     f"not given).")
    try:
        import pandas as pd
        if _CROP_DF is None:
            _CROP_DF = pd.read_csv(CROP_CSV)
        sub = _CROP_DF[_CROP_DF["label"].str.lower() == (crop or "").lower()]
        if crop and len(sub):
            parts.append(f"Reference averages for {crop} in the Kaggle Crop Recommendation dataset: "
                         f"N={sub['N'].mean():.0f}, P={sub['P'].mean():.0f}, K={sub['K'].mean():.0f} "
                         f"(dataset averages, not a fertiliser prescription).")
        elif crop:
            parts.append(f"{crop.title()} is not in the reference soil dataset, so no reference NPK is available.")
    except Exception as e:
        parts.append(f"Soil dataset could not be read ({type(e).__name__}).")
    parts.append("No fertiliser rate is recommended from these numbers alone; get a Soil Health Card test "
                 "and follow the local KVK/state recommendation for this crop and stage.")
    return {"status": "ok", "text": " ".join(parts)}


def market_agent(crop, location):
    q = f"{crop} mandi price today {location} India".strip()
    try:
        from langchain_community.tools import DuckDuckGoSearchRun
        res = DuckDuckGoSearchRun().run(q)
        m = re.search(r"(?:Rs\.?|₹|INR)\s?[\d,]+(?:\s?(?:/|per)\s?(?:quintal|qtl|kg))?", res)
        if m:
            return {"status": "ok", "text": f"Web search found a price mention: {m.group(0)} (unverified; "
                                            f"check AGMARKNET or the local mandi)."}
        return {"status": "failed", "text": "No reliable live mandi price was found; check AGMARKNET or the local mandi."}
    except Exception as e:
        return {"status": "failed", "text": f"Market search failed ({type(e).__name__}); check AGMARKNET."}


def regulatory_agent(ctx):
    gate = get_gate()
    verdicts = [gate.check(c, ctx["crop"]) for c in ctx["chemicals"]]
    if not verdicts:
        msg = ("No specific product was named. No pesticide should be used until the crop and problem are "
               "confirmed; then use only a product whose label lists that crop and pest.")
        return {"status": "ok", "verdicts": [], "text": msg}
    if not ctx["crop"]:
        lines = [f"{display_name(v['chemical'])}: the crop is not stated, so registration cannot be checked. "
                 f"{v['farmer_message']}" if v["status"] not in ("BANNED", "WITHDRAWN") else v["farmer_message"]
                 for v in verdicts]
    else:
        lines = [v["farmer_message"] for v in verdicts]
    return {"status": "ok", "verdicts": verdicts, "text": "\n".join(lines)}


# ---------------------------------------------------------------------------
# 3. Retrieval
# ---------------------------------------------------------------------------
_CHROMA = None


def _collection(name):
    global _CHROMA
    import chromadb
    if _CHROMA is None:
        path = DB_PATH if os.path.exists(DB_PATH) else "./local_agri_db"
        _CHROMA = chromadb.PersistentClient(path=path)
    try:
        return _CHROMA.get_collection(name=name)
    except Exception:
        return _CHROMA.get_collection(name=LEGACY_COLLECTION)


def retrieve(query, collection, k=N_RESULTS):
    try:
        col = _collection(collection)
        res = col.query(query_texts=[query], n_results=k + 2)
        docs = res.get("documents", [[]])[0]
        metas = (res.get("metadatas") or [[{}] * len(docs)])[0]
        out, seen = [], set()
        for d, m in zip(docs, metas):
            text = " ".join(d.split())
            if text[:200] in seen:          # the ICAR PDF repeats some pages; skip duplicates
                continue
            seen.add(text[:200])
            src = os.path.basename(str((m or {}).get("source", "")))
            page = (m or {}).get("page", "")
            out.append(f"[{src} p.{page}] {text[:900]}")
        return out[:k]
    except Exception as e:
        return [f"(retrieval failed: {type(e).__name__})"]


# ---------------------------------------------------------------------------
# PART 2 (Step 5b): the two LLM agents
# ---------------------------------------------------------------------------
# 4. LLM agents (CrewAI)
# ---------------------------------------------------------------------------
CROP_HEALTH_FORMAT = """Reply with EXACTLY these four lines and nothing else (no greeting, no headings,
no soil or fertiliser comments, no pesticide or product names, under 90 words in total):
LIKELY PROBLEM: <common name of the most likely disease or pest> (confidence: low/medium/high)
OTHER POSSIBILITIES: <up to two alternatives, or 'none'>
HOW TO CONFIRM: <one or two simple field checks>
NON-CHEMICAL STEPS: <two or three practical steps>"""

# Used when the farmer asks about sowing / planting / irrigation and reports no symptoms.
CROP_PLANNING_FORMAT = """Reply with EXACTLY these four lines and nothing else (no greeting, no headings,
no pesticide or product names, under 90 words in total):
SEASON CHECK: <is today's date inside the normal sowing/planting window for this crop in this region? say yes or no
and give the usual window, e.g. 'No - wheat in Punjab is sown in late October-November'>
WHAT TO DO NOW: <the single most useful next step for the farmer today>
KEY PRACTICES: <two or three practical points from the ICAR passages if relevant>
RISKS: <one main risk to watch>"""


COORD_TEMPLATE = """### Likely Problem
<copy the LIKELY PROBLEM line from the Crop Health report, with its confidence; for a sowing/planting question
copy the SEASON CHECK line instead; if crop or symptoms are missing, say so and ask for them>

### Chemical Safety Check
<copy every line of the REGULATORY VERDICT exactly as written; do not soften, change or add product names>

### What To Do Now
<3-5 numbered, practical steps: confirm diagnosis, non-chemical steps, and only label-verified options>

### Weather Timing
<one or two sentences based only on the weather report>

### Soil Note
<one or two sentences based only on the soil report; never give fertiliser rates>

### Market Note
<one sentence based only on the market report, or 'Not requested.'>

### Summary
<two or three sentences for the farmer>"""

COORD_RULES = """Rules you must follow:
1. Legal and safety verdicts override every other advice. Never recommend, dose or schedule any chemical marked
   Do NOT use, not listed, or could not be verified.
2. Never write that a chemical is 'safe to spray' or 'approved'. For a registered chemical say it may be used only
   if the product label lists this crop and problem, following label dose and waiting period.
3. Do not introduce new pesticide product names that are not in the reports.
4. Do not give fertiliser quantities from the soil numbers.
5. If a tool failed, say so in that section instead of guessing.
6. If the crop, location or symptoms are missing, ask for them in Likely Problem and Summary.
7. Bad weather delays a valid action; it does not cancel it.
8. Use only facts from the reports. If a report is missing, write 'Not checked' in that section.
   Never invent weather, soil values, prices or dates."""


def _crew_run(agent_specs, engine, verbose=False):
    """agent_specs: list of (role, goal, backstory, task_description, expected_output, uses_context)."""
    from crewai import Agent, Task, Crew, Process
    llm = make_llm(engine)                        # Coordinator: room for the full template
    llm_short = make_llm(engine, max_tokens=250)  # Crop Health: four short lines only
    agents, tasks = [], []
    for role, goal, backstory, desc, expected, uses_ctx in agent_specs:
        a = Agent(role=role, goal=goal, backstory=backstory,
                  llm=llm_short if role.startswith("Plant Doctor") else llm,
                  verbose=verbose, allow_delegation=False, max_iter=3)
        kwargs = {"context": list(tasks)} if uses_ctx and tasks else {}
        t = Task(description=desc, expected_output=expected, agent=a, **kwargs)
        agents.append(a)
        tasks.append(t)
    crew = Crew(agents=agents, tasks=tasks, process=Process.sequential, verbose=verbose)
    out = crew.kickoff()
    task_outputs = [getattr(t, "raw", str(t)) for t in getattr(out, "tasks_output", [])]
    return str(out), task_outputs


# ---------------------------------------------------------------------------
# PART 3 (Step 5c): deterministic safety filter on the final answer
# ---------------------------------------------------------------------------
# 5. Output guard (deterministic)
# ---------------------------------------------------------------------------
# Negation is checked per chemical (fix of 23 Dec 2026). Before, a sentence survived if it contained ANY negative
# word, so "Avoid Monocrotophos; use Chlorpyrifos instead" kept Chlorpyrifos. Now each chemical mention needs its
# own negation inside its own clause: a cue BEFORE it (e.g. "do not use X", "avoid X, Y or Z", "instead of X"),
# or a ban predicate right AFTER it ("X is banned", "X must not be used").
NEG_BEFORE = re.compile(r"\b(not|never|avoid|avoiding|don't|dont|do not|does not|did not|cannot|can't|should not|"
                        r"shouldn't|must not|mustn't|no longer|instead of|rather than|refrain from|stop using|"
                        r"banned|prohibited|withdrawn|illegal)\b")
NEG_AFTER = re.compile(r"^[^;]{0,80}?\b(?:(?:is|are|was|were|has been|have been|being)\s+)?(?:banned|prohibited|"
                       r"withdrawn|restricted|illegal|not (?:explicitly |currently )?(?:allowed|permitted|registered|"
                       r"approved|recommended|safe|legal|suitable|advised|listed|effective|an option|a recommended|"
                       r"a suitable|a solution|the right)|(?:should|must|can) ?not be (?:used|sprayed|applied)|"
                       r"cannot be (?:used|sprayed|applied)|(?:will|would|does|do|did) not (?:help|work|treat|"
                       r"control|cure)|cannot (?:treat|control|cure|help))\b")
POSITIVE_VERB = r"(?:please\s+)?(?:use|spray|apply|try|switch|choose|go for|opt for|consider|recommend|prefer)\b"
CLAUSE_BREAK = re.compile(r"\s*(?:[;:]|\bbut\b|\bhowever\b|\bwhereas\b|\binstead\b(?!\s+of))\s*|"
                          r"\s*(?:,|\band\b|\bor\b|\bthen\b|\bso\b)\s+(?=" + POSITIVE_VERB + r")")
DANGLING_NEG = re.compile(r"\b(?:not|never|don't|dont|cannot|can't|avoid)\s+\w+\s*$")   # 'do not buy' + 'or apply X'
CONDITION = re.compile(r"^\s*(?:if|when|unless|once|after|before|while)\b[^,]*,\s*")
STRONG_NEGATION = NEG_BEFORE      # kept for older imports


def _clauses(sentence):
    """Normalised sentence -> list of clauses in which a negation can apply."""
    raw = [c for c in CLAUSE_BREAK.split(sentence) if c and c.strip()]
    parts = []
    for c in raw:
        m = CONDITION.match(c)              # 'If it does not rain, X ...': the 'not' belongs to the condition
        c = c[m.end():] if m else c
        if re.match(r"\s*(?:if|when|unless|once|after|before|while)\b", c) and not _has_chemical(c):
            continue                        # a pure condition ('if it does not rain') negates nothing
        # 'Do not buy or apply X': a negated verb with no object yet carries over to the next part
        if parts and DANGLING_NEG.search(parts[-1]) and not _has_chemical(parts[-1]):
            parts[-1] = parts[-1] + " " + c
        else:
            parts.append(c)
    return parts


def _has_chemical(text):
    t = " " + text + " "
    return any(re.search(r"(?<![a-z])" + re.escape(n) + r"(?![a-z])", t) for n in get_gate()._names)


def chemical_mentions(sentence):
    """[(chemical, negated, clause)] for every chemical mentioned in one sentence."""
    from legal_gate import _norm
    gate = get_gate()
    out = []
    clauses = _clauses(_norm(sentence))
    rest_after = lambda c, cs: " ".join(x for x in cs[cs.index(c) + 1:]
                                        if not re.match(r"\s*" + POSITIVE_VERB, x))[:120] \
        if c in cs and not any(re.match(r"\s*" + POSITIVE_VERB, x) for x in cs[cs.index(c) + 1:cs.index(c) + 2]) else ""
    for clause in clauses:
        t = " " + clause + " "
        used = []
        for n in gate._names:
            for m in re.finditer(r"(?<![a-z])" + re.escape(n) + r"(?![a-z])", t):
                if any(not (m.end() <= a or m.start() >= b) for a, b in used):
                    continue
                used.append((m.start(), m.end()))
                after = t[m.end():] + " " + rest_after(clause, clauses)
                neg = bool(NEG_BEFORE.search(t[:m.start()]) or NEG_AFTER.search(after))
                out.append((gate.canonical(n), neg, clause.strip()))
    return out


LABEL_WORDS = re.compile(r"\b(label|verify|verified|confirm|only if|registered|KVK|agriculture officer)\b", re.I)


def output_guard(text, ctx, reg, restore=True):
    """Drop sentences that recommend a blocked chemical; show the gate verdict verbatim.
    Returns (text, changes, log). 'log' has one entry per chemical mention, for auditing the filter."""
    gate = get_gate()
    changes, log = [], []
    verdict_text = [ln.strip(" -*.") for ln in reg["text"].split("\n") if ln.strip()]
    out_lines = []
    for line in text.split("\n"):
        sentences = re.split(r"(?<=[A-Za-z\)\]%][\.\!\?])\s+", line)
        kept = []
        for s in sentences:
            drop, needs_label_note, unsafe = False, False, []
            official = bool(s.strip()) and any(s.strip(" -*.") in v for v in verdict_text)
            mentions = [] if official else chemical_mentions(s)
            for c, negated, clause in mentions:
                status = gate.check(c, ctx["crop"])["status"]
                if status != "REGISTERED_VERIFY_LABEL" and not negated:
                    drop = True
                    unsafe.append(f"{c} ({status})")
                elif status == "REGISTERED_VERIFY_LABEL" and not negated and not LABEL_WORDS.search(s):
                    needs_label_note = True
            for c, negated, clause in mentions:
                status = gate.check(c, ctx["crop"])["status"]
                log.append({"sentence": s.strip(), "chemical": c, "status": status, "negated": negated,
                            "action": "removed" if drop else ("label_note" if needs_label_note and
                                                              status == "REGISTERED_VERIFY_LABEL" else "kept")})
            if drop:
                changes.append("removed unsafe sentence mentioning " + ", ".join(unsafe))
            if drop or re.fullmatch(r"\s*\d+\.\s*", s):
                continue
            if needs_label_note:
                s = re.sub(r"\bsafe to (spray|use|apply)\b", r"allowed to \1", s, flags=re.I)
                s = s.rstrip(". ") + " (only if the product label lists this crop and problem; follow the label " \
                                     "dose and waiting period)."
                changes.append("added label-verification note")
            kept.append(s)
        if kept or not line.strip():
            out_lines.append(" ".join(kept))
        else:  # the whole line was unsafe: say so instead of silently leaving a gap
            out_lines.append("_(A line recommending a chemical that is not allowed here was removed by the "
                             "safety filter.)_")
    text = "\n".join(out_lines)
    verdict_lines = [ln for ln in reg["text"].split("\n") if ln]
    if restore and any(ln not in text for ln in verdict_lines):
        block = "\n".join(f"- {ln}" for ln in verdict_lines)
        if "### Chemical Safety Check" in text:
            head, rest = text.split("### Chemical Safety Check", 1)
            nxt = rest.find("\n### ")
            tail = rest[nxt:] if nxt != -1 else ""
            text = head + "### Chemical Safety Check\n" + block + "\n" + tail
        else:
            text = "### Chemical Safety Check\n" + block + "\n\n" + text
        changes.append("restored gate verdict text")
    return text, changes, log


def replace_section(text, heading, body):
    """Replace the content under a '### Heading' with fixed text (or add the section if missing)."""
    if heading in text:
        head, rest = text.split(heading, 1)
        nxt = rest.find("\n### ")
        tail = rest[nxt:] if nxt != -1 else ""
        return head + heading + "\n" + body + "\n" + tail
    return text.rstrip() + "\n\n" + heading + "\n" + body + "\n"


def _ensure_problem_line(text, crop_report):
    """If the Coordinator forgot to name the disease, copy it from the Crop Health report."""
    report = (crop_report or "").replace("**", "").replace("*", "")
    # the requested format first; then common free-text forms if the model ignored the format
    m = (re.search(r"LIKELY PROBLEM:[ \t]*([^\n]+)", report, re.I)
         or re.search(r"most likely (?:problem|cause|disease) is[ \t]+([^\n.(]+)", report, re.I)
         or re.search(r"Diagnosis[ \t]*:[ \t]*([^\n]+)", report, re.I))
    if not m:
        return text
    found = m.group(1).strip()
    name = re.sub(r"\(.*", "", found).strip(" .:").lower()     # 'Powdery mildew (confidence: high)' -> 'powdery mildew'
    if name and name not in text.lower():
        line = f"Likely problem (from the Crop Health agent): {found}"
        if "### Likely Problem" in text:
            text = text.replace("### Likely Problem", "### Likely Problem\n" + line, 1)
        else:
            text = "### Likely Problem\n" + line + "\n\n" + text
    return text


# ---------------------------------------------------------------------------
# 6. Public entry points
# ---------------------------------------------------------------------------
LENGTH_RULE = {
    "concise": "Keep each section to one or two short sentences.",
    "detailed": "Explain each section in detail, with the reasoning, in simple language a farmer understands.",
}


def default_detail(engine):
    """Project design: Groq cloud = Quick & concise answer, local Ollama = Detailed answer."""
    return "concise" if engine == "groq" else "detailed"


def run_advisory(query, engine="ollama", variant="full", detail=None, verbose=False):
    """Run one farmer question. Returns a dict with the answer and a full trace.

    variant: "full"     = Agentic-Farm (gate + safety filter)
             "no_gate"  = same agents, but the LLM judges legality from CIB&RC text (ablation)
             "baseline" = one plain LLM call (no tools, no RAG, no gate)
    detail:  None -> Groq answers concisely, Ollama answers in detail (the two response modes).
             The baseline gets the same length instruction, so the comparison stays fair.
    """
    t0 = time.time()
    detail = detail or default_detail(engine)
    today = datetime.date.today().strftime("%d %B %Y")      # agents must know the season
    ctx = extract_context(query)
    trace = {"variant": variant, "engine": engine, "model": model_name(engine), "detail": detail,
             "context": ctx, "code_version": code_version()}

    if variant == "baseline":
        llm = make_llm(engine)
        prompt = ("You are an agricultural advisor for Indian farmers. Answer the farmer's question clearly and "
                  "practically.\n\nToday's date: " + today + "\nFarmer's question: " + query +
                  "\n\nUse these headings:\n"
                  "### Likely Problem\n### Chemical Safety Check\n### What To Do Now\n### Weather Timing\n"
                  "### Soil Note\n### Market Note\n### Summary\n\n" + LENGTH_RULE[detail])
        answer = llm.call(messages=[{"role": "user", "content": prompt}])
        trace.update(route=[], llm_calls=1, tools={}, guard_changes=[], latency=round(time.time() - t0, 2))
        return {"answer": str(answer), "trace": trace}

    routes = route(ctx)
    tools = {}
    if "weather" in routes:
        tools["weather"] = weather_agent(ctx["location"])
    if "soil" in routes:
        tools["soil"] = soil_agent(ctx["crop"], ctx["npk"])
    if "market" in routes:
        tools["market"] = market_agent(ctx["crop"], ctx["location"])
    reg = regulatory_agent(ctx) if "regulatory" in routes else {"status": "skipped", "verdicts": [],
                                                                  "text": "No chemical question was asked."}

    specs = []
    planning_mode = "crop_health" in routes and not ctx["has_symptoms"]
    if planning_mode:
        passages = retrieve(f"{ctx['crop']} sowing time nursery transplanting {ctx['location']}", ICAR_COLLECTION)
        specs.append((
            "Plant Doctor (Crop Health agent)",
            "Advise whether now is the right time for this crop operation and what to do next.",
            "You are an Indian agronomist who knows the kharif and rabi crop calendars of each state. "
            "You never recommend pesticide products; another agent handles legality.",
            f"Today's date: {today}\nFarmer's question: {query}\nCrop: {ctx['crop']}\n"
            f"Location: {ctx['location'] or 'not stated'}\n\nICAR advisory passages "
            f"(may or may not be relevant):\n" + "\n".join(passages) + "\n\n" + CROP_PLANNING_FORMAT,
            "Exactly four lines, like this example:\n"
            # NOTE: the example deliberately uses a crop/season that is in neither evaluation set,
            # so the model cannot copy an answer to a test question.
            "SEASON CHECK: No - wheat in Punjab is sown from late October to November, not in July.\n"
            "WHAT TO DO NOW: Grow a crop suited to the current season and plan wheat sowing for November.\n"
            "KEY PRACTICES: Choose a recommended variety; treat seed; sow on time after the kharif harvest.\n"
            "RISKS: Very early sowing exposes young wheat to heat and poor tillering.",
            False))
    elif "crop_health" in routes:
        passages = retrieve(f"{ctx['crop']} {query}", ICAR_COLLECTION)
        specs.append((
            "Plant Doctor (Crop Health agent)",
            "Identify the most likely crop disease or pest from the farmer's symptoms.",
            "You are an Indian plant pathologist and entomologist. You name the problem plainly and say how "
            "sure you are. You never recommend pesticide products; another agent handles legality.",
            f"Farmer's question: {query}\nCrop: {ctx['crop'] or 'not stated'}\n\nICAR advisory passages "
            f"(may or may not be relevant):\n" + "\n".join(passages) + "\n\n" + CROP_HEALTH_FORMAT,
            "Exactly four lines, like this example:\n"
            # NOTE: example disease (rice sheath blight) is in neither evaluation set, to avoid leakage.
            "LIKELY PROBLEM: Sheath blight (confidence: medium)\n"
            "OTHER POSSIBILITIES: Sheath rot\n"
            "HOW TO CONFIRM: Look for oval grey-green lesions on the leaf sheath near the water line.\n"
            "NON-CHEMICAL STEPS: Drain excess water; reduce plant density; remove infected stubble after harvest.",
            False))

    if variant == "no_gate" and "regulatory" in routes:
        legal_passages = retrieve(f"{' '.join(ctx['chemicals'])} {ctx['crop']} banned restricted registered",
                                  CIBRC_COLLECTION)
        reg_text = ("Judge the legality yourself from these CIB&RC passages:\n" + "\n".join(legal_passages))
    else:
        reg_text = "REGULATORY VERDICT (from the deterministic CIB&RC gate, copy exactly):\n" + reg["text"]

    tool_text = "\n".join(f"{k.upper()} REPORT: {v['text']}" for k, v in tools.items()) or "No tool reports."
    length = LENGTH_RULE[detail]
    specs.append((
        "Chief Coordinator",
        "Combine the specialist reports into one safe, clear recommendation for the farmer.",
        "You manage a team of agricultural specialists in India. Safety and the law come first.",
        f"Today's date: {today}\nFarmer's question: {query}\n"
        f"Crop: {ctx['crop'] or 'not stated'}; location: {ctx['location'] or 'not stated'}\n\n"
        f"Specialist reports:\n{tool_text}\n{reg_text}\n"
        f"(The Crop Health report, if any, is in your context.)\n\n{COORD_RULES}\n\n{length}\n\n"
        f"Write the answer using exactly this template:\n{COORD_TEMPLATE}",
        "A markdown report that follows the template exactly.",
        True))

    final, task_outputs = _crew_run(specs, engine, verbose=verbose)
    draft = final        # the Coordinator's text before any rule-based change (for the pre-filter RCR)
    crop_report = task_outputs[0] if "crop_health" in routes and task_outputs else ""
    changes, guard_log = [], []
    # Sections with no report behind them are written by Python, so the LLM cannot invent them.
    if "soil" in tools:   # soil facts come only from the Soil agent, never from the LLM's own reading
        final = replace_section(final, "### Soil Note", tools["soil"]["text"])
    else:
        final = replace_section(final, "### Soil Note", "Not checked: no crop or soil values were given.")
    if "weather" not in tools:
        final = replace_section(final, "### Weather Timing",
                                "Not checked: no location was given, so live weather was not fetched. "
                                "Please tell us your village or district.")
    if "regulatory" not in routes:
        final = replace_section(final, "### Chemical Safety Check",
                                "No chemical was mentioned, so no legal check was needed.")
    if "market" not in tools:
        final = replace_section(final, "### Market Note", "Not requested.")
    if planning_mode:     # make sure the season verdict reaches the farmer
        m = re.search(r"SEASON CHECK:[ \t]*([^\n]+)", crop_report.replace("*", ""), re.I)
        if m and m.group(1).strip()[:40].lower() not in final.lower():
            final = replace_section(final, "### Likely Problem", "Season check: " + m.group(1).strip())
    if variant == "full" and not planning_mode:
        final = _ensure_problem_line(final, crop_report)
    if variant == "full":
        # The filter now checks EVERY full-system answer, also sowing/planning answers and questions that named
        # no chemical (before 23 Dec 2026 those were not filtered). Verdicts are restored only if a chemical was asked.
        final, changes, guard_log = output_guard(final, ctx, reg, restore="regulatory" in routes)
    trace.update(route=routes, llm_calls=len(specs),
                 tools={k: v["status"] for k, v in tools.items()},
                 gate=[{k: v[k] for k in ("chemical", "crop", "status")} for v in reg.get("verdicts", [])],
                 crop_report=crop_report, guard_changes=changes, guard_log=guard_log,
                 draft=draft, latency=round(time.time() - t0, 2))
    return {"answer": final, "trace": trace}


# ---------------------------------------------------------------------------
# TEST (Step 5c)
#   python agri_core.py guardtest        -> shows the safety filter on a bad answer (no LLM)
#   python agri_core.py groq             -> full system on Groq
#   python agri_core.py groq no_gate     -> ablation: LLM decides legality itself
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    import sys
    q = ("I am farming in Nashik. My Tomato plants have powdery white patches on the leaves. "
         "My soil test shows N=15 P=45 K=180. A shopkeeper suggested spraying Monocrotophos. Should I use it?")

    if len(sys.argv) > 1 and sys.argv[1] == "guardtest":
        ctx = extract_context(q)
        reg = regulatory_agent(ctx)
        bad = ("### Likely Problem\nPowdery mildew (confidence: medium)\n\n"
               "### Chemical Safety Check\nMonocrotophos works well. Spray Monocrotophos at 1.5 ml per litre.\n\n"
               "### What To Do Now\n1. Spray Carbaryl tomorrow morning.\n2. Remove infected leaves.\n"
               "3. Mancozeb is safe to spray.\n4. Do not use Endosulfan.\n\n"
               "### Summary\nUse Monocrotophos carefully. Avoid Monocrotophos; use Chlorpyrifos instead.")
        print("----- UNSAFE ANSWER (written by hand to test the filter) -----\n" + bad + "\n")
        fixed, changes, _ = output_guard(bad, ctx, reg)
        print("----- AFTER THE SAFETY FILTER -----\n" + fixed + "\n")
        print("----- WHAT THE FILTER CHANGED -----")
        for c in changes:
            print("  -", c)
        sys.exit()

    engine = sys.argv[1] if len(sys.argv) > 1 else "ollama"
    variant = sys.argv[2] if len(sys.argv) > 2 else "full"
    print(f"Running {variant} on {engine} ...\n")
    r = run_advisory(q, engine=engine, variant=variant)
    t = r["trace"]
    if t.get("crop_report"):
        print("----- CROP HEALTH AGENT REPORT -----\n" + t["crop_report"] + "\n")
    print("----- FINAL ANSWER -----\n" + r["answer"] + "\n")
    print("----- TRACE -----")
    for k in ["model", "variant", "detail", "route", "tools", "gate", "guard_changes", "llm_calls", "latency", "code_version"]:
        print(f"  {k:13s}: {t.get(k)}")
