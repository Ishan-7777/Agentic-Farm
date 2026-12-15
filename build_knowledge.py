"""
build_knowledge.py
------------------
Builds everything the agents read from the PDFs in ./knowledge_base.
Run it once, and again only if you add or replace PDFs.

    python build_knowledge.py                    -> rebuild the vector database
    python build_knowledge.py --registry-only    -> rebuild data/cibrc_registry.json only
    python build_knowledge.py --registry         -> both
    (The registry needs Poppler's pdftotext; without it the supplied registry is kept.)

PART A  Vector database (ChromaDB, folder knowledge_base/local_agri_db)
        Two separate collections, so each agent searches only its own documents:
          icar_advisories  <- ICAR agro-advisory PDF      (used by the Crop Health agent)
          cibrc_documents  <- all CIB&RC PDFs             (used only in the 'no_gate' ablation)
        Every chunk keeps its source file name and page number.

PART B  Pesticide registry (data/cibrc_registry.json, used by legal_gate.py)
          - crops each pesticide is registered for  <- CIB&RC "Major Uses of Pesticides" PDFs
          - banned / withdrawn / refused names      <- CIB&RC banned-list PDF
"""
import json
import os
import re
import sys
from collections import defaultdict

KB_DIR = "./knowledge_base"
DB_DIR = "./knowledge_base/local_agri_db"
REGISTRY_OUT = os.path.join("data", "cibrc_registry.json")

MUP_FILES = [
    "updated_mup_insecticide_as_on_31.03.2026_c.pdf",
    "2._chemical_mup_fungicide_as_on_31.03.2026_0.pdf",
    "3._bio_pesticide_mup_biofungicide_as_on_31.03.2026.pdf",
    "4._herbicides_mup_as_on_31.03.2026.pdf",
    "5._pgr_mup_as_on_31.03.2026.pdf",
    "6._mup_bio_insecticide_31.03.2026.pdf",
]
BANNED_FILE = "list_of_pesticides_which_are_banned_refused_registration_and_restricted_in_use.pdf"


# =====================================================================
# PART A - vector database
# =====================================================================
def build_vector_db():
    import chromadb
    from langchain_community.document_loaders import PyPDFLoader
    from langchain_text_splitters import RecursiveCharacterTextSplitter

    splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
    client = chromadb.PersistentClient(path=DB_DIR)

    pdfs = sorted(p for p in os.listdir(KB_DIR) if p.lower().endswith(".pdf"))
    groups = {
        "icar_advisories": [p for p in pdfs if "icar" in p.lower()],
        "cibrc_documents": [p for p in pdfs if "icar" not in p.lower()],
    }
    for name, files in groups.items():
        try:
            client.delete_collection(name=name)          # start clean if re-run
        except Exception:
            pass
        col = client.create_collection(name=name, metadata={"hnsw:space": "cosine"})
        total = 0
        for f in files:
            pages = PyPDFLoader(os.path.join(KB_DIR, f)).load()
            chunks = splitter.split_documents(pages)
            for i in range(0, len(chunks), 100):          # batches keep RAM low
                batch = chunks[i:i + 100]
                col.add(
                    documents=[c.page_content for c in batch],
                    metadatas=[{"source": f, "page": int(c.metadata.get("page", 0)) + 1} for c in batch],
                    ids=[f"{name}_{f}_{i + j}" for j in range(len(batch))],
                )
            total += len(chunks)
            print(f"  [{name}] {f}: {len(pages)} pages -> {len(chunks)} chunks")
        print(f"  {name}: {total} chunks saved\n")


# =====================================================================
# PART B - pesticide registry
# =====================================================================
CROP_ALIASES = {
    "rice": "rice", "paddy": "rice", "wheat": "wheat", "maize": "maize", "corn": "maize",
    "cotton": "cotton", "tomato": "tomato", "potato": "potato", "chilli": "chilli",
    "chillies": "chilli", "chilies": "chilli", "chili": "chilli", "brinjal": "brinjal",
    "groundnut": "groundnut", "grape": "grapes", "grapes": "grapes", "okra": "okra",
    "bhindi": "okra", "bhendi": "okra", "cabbage": "cabbage", "cauliflower": "cauliflower",
    "onion": "onion", "garlic": "garlic", "mustard": "mustard", "rapeseed": "mustard",
    "soybean": "soybean", "soyabean": "soybean", "sugarcane": "sugarcane", "gram": "chickpea",
    "chickpea": "chickpea", "bengal": "chickpea", "redgram": "pigeonpea", "red": "pigeonpea",
    "pigeonpea": "pigeonpea", "arhar": "pigeonpea", "blackgram": "blackgram", "black": "blackgram",
    "urd": "blackgram", "greengram": "greengram", "green": "greengram", "moong": "greengram",
    "beans": "beans", "bean": "beans", "pea": "pea", "peas": "pea", "apple": "apple",
    "mango": "mango", "citrus": "citrus", "orange": "citrus", "lime": "citrus", "tea": "tea",
    "coffee": "coffee", "tobacco": "tobacco", "jute": "jute", "sorghum": "sorghum",
    "jowar": "sorghum", "bajra": "pearl millet", "pearl": "pearl millet", "ragi": "finger millet",
    "sunflower": "sunflower", "safflower": "safflower", "castor": "castor", "cucumber": "cucumber",
    "banana": "banana", "pomegranate": "pomegranate", "guava": "guava", "coconut": "coconut",
    "cardamom": "cardamom", "pepper": "black pepper", "ber": "ber", "cumin": "cumin", "rose": "rose",
    "watermelon": "watermelon", "muskmelon": "muskmelon", "papaya": "papaya", "barley": "barley",
    "lentil": "lentil", "sesame": "sesame", "linseed": "linseed", "rubber": "rubber",
    "arecanut": "arecanut", "cashew": "cashew", "cucurbits": "cucurbits", "gourd": "cucurbits",
    "turmeric": "turmeric", "ginger": "ginger", "carrot": "carrot", "radish": "radish",
    "turnip": "turnip", "capsicum": "capsicum", "litchi": "litchi", "peach": "peach",
}
FORMULATION = r"(EC|SC|SL|WP|WG|WDG|DF|DP|DS|FS|GR|G|CS|ME|EW|OD|SE|SP|SG|WS|AS|LF|ZC|SS|WSP|ULV|TB|Granules?|Dust|Powder|Bait)"
HEADER_RE = re.compile(r"^\s{0,2}([A-Za-z][A-Za-z0-9 ,\-\.\(\)/']{2,90}?)\s*\d[\d\.]*\s*%")


def pdf_text(path):
    """Text of a PDF with the table columns kept, using Poppler's pdftotext -layout.

    pypdf is NOT used here on purpose: in testing, pypdf's layout mode mixed up the
    sections of the banned-list PDF and wrongly marked Chlorpyrifos, Carbofuran and
    Cypermethrin as banned. A wrong legal list is worse than no list, so we stop instead.
    """
    import shutil
    import subprocess
    exe = shutil.which("pdftotext")
    if not exe:
        raise SystemExit(
            "pdftotext (Poppler) is not installed, so the registry was NOT rebuilt.\n"
            "Keep using the supplied data/cibrc_registry.json, or install Poppler for Windows\n"
            "and add its 'bin' folder to PATH, then run this again.")
    out = subprocess.run([exe, "-layout", path, "-"], capture_output=True, text=True,
                         encoding="utf-8", errors="replace")
    return out.stdout


def norm_name(name):
    n = re.sub(r"\s+", " ", name.lower().strip(" .,-"))
    for a, b in {"chlorpyriphos": "chlorpyrifos", "sulfur": "sulphur", "dichlorovos": "dichlorvos",
                 "endosulfron": "endosulfan", "azadiractin": "azadirachtin"}.items():
        n = n.replace(a, b)
    return n


def header_ingredients(line):
    """'Mancozeb 63% + Carbendazim 12% WS' -> ['mancozeb', 'carbendazim']"""
    names = []
    for part in line.split("+"):
        m = re.match(r"\s*([A-Za-z][A-Za-z \-\.,'/\(\)]*?)\s*\d", part)
        if m:
            nm = re.sub(r"\b(w/w|w/v|min|based|ec|sc)\b", "", norm_name(m.group(1))).strip(" .,-")
            if 3 <= len(nm) <= 60:
                names.append(nm)
    return names


def crop_at_line_start(line):
    head = line[:22].strip().lower()
    word = re.sub(r"[^a-z]", "", re.split(r"[\s\(\)/,]+", head)[0]) if head else ""
    return CROP_ALIASES.get(word)


def parse_mup(text):
    """Return rows of (product, ingredients, crop, target_text)."""
    rows, product, ingredients, crop, buf = [], None, [], None, []

    def flush():
        if product and crop:
            rows.append((product, list(ingredients), crop, " ".join(" ".join(buf).split())[:160]))

    for raw in text.splitlines():
        line = raw.rstrip()
        if not line.strip():
            continue
        if HEADER_RE.match(line) and re.search(FORMULATION, line):      # new product heading
            flush()
            product, ingredients, crop, buf = " ".join(line.split())[:120], header_ingredients(line), None, []
            continue
        c = crop_at_line_start(line)
        if c and product:                                               # new crop row
            flush()
            crop, buf = c, [line[22:60]]
        elif crop:                                                       # continuation of pest text
            buf.append(line[8:60])
    flush()
    return rows


def parse_banned(text):
    sec_i, _, rest = text.partition("II. PESTICIDES REFUSED REGISTRATION")
    sec_ii = rest.split("III. PESTICIDES RESTRICTED")[0]
    banned = sec_i.split("Pesticide / Pesticide formulations banned for use but continued")[0]
    export_only = sec_i.split("continued to manufacture for")[-1].split("Pesticides Withdrawn")[0]
    withdrawn = sec_i.split("Pesticides Withdrawn")[-1]

    def names(block):
        found = set()
        for m in re.finditer(r"(?:^|\s)\d{1,2}\.\s+([A-Z][A-Za-z0-9 ,\-\(\)\.']+?)(?=\s*\(|\s*\*|\s*$|\s{2,})",
                             block, re.M):
            nm = norm_name(m.group(1))
            if 2 < len(nm) < 60 and not nm.startswith(("s.o", "dated")):
                found.add(nm)
        return sorted(found)

    return {"banned": names(banned), "banned_use_export_only": names(export_only),
            "withdrawn": names(withdrawn), "refused_registration": names(sec_ii)}


def build_registry():
    reg = defaultdict(lambda: {"products": set(), "crops": defaultdict(set), "sources": set()})
    for f in MUP_FILES:
        path = os.path.join(KB_DIR, f)
        if not os.path.exists(path):
            print(f"  ! {f} not found, skipped")
            continue
        rows = parse_mup(pdf_text(path))
        print(f"  {f}: {len(rows)} crop rows")
        for product, ings, crop, target in rows:
            for ing in ings:
                reg[ing]["products"].add(product)
                if target:
                    reg[ing]["crops"][crop].add(target)
                else:
                    reg[ing]["crops"][crop]
                reg[ing]["sources"].add(f)
    banned = parse_banned(pdf_text(os.path.join(KB_DIR, BANNED_FILE)))
    # Safety check: the 31.07.2026 list has 49 banned names; registered products must never appear.
    wrong = {"chlorpyrifos", "mancozeb", "cypermethrin", "carbofuran", "imidacloprid"} & set(banned["banned"])
    if len(banned["banned"]) != 49 or wrong:
        raise SystemExit(f"Banned list looks wrong ({len(banned['banned'])} names, unexpected: {sorted(wrong)}). "
                         f"Registry NOT saved; keep the existing data/cibrc_registry.json.")
    out = {
        "_note": "Built by build_knowledge.py from CIB&RC PDFs (MUP as on 31.03.2026; banned list updated "
                 "31.07.2026). Crop/target extraction is approximate; the MUP says it is for guidance only.",
        "ingredients": {k: {"products": sorted(v["products"])[:25],
                            "crops": {c: sorted(t)[:6] for c, t in sorted(v["crops"].items())},
                            "sources": sorted(v["sources"])}
                        for k, v in sorted(reg.items())},
        "banned_list": banned,
    }
    os.makedirs("data", exist_ok=True)
    if os.path.exists(REGISTRY_OUT):
        os.replace(REGISTRY_OUT, REGISTRY_OUT.replace(".json", "_previous.json"))
    with open(REGISTRY_OUT, "w", encoding="utf-8") as fh:
        json.dump(out, fh, indent=1, ensure_ascii=False)
    print(f"  saved {REGISTRY_OUT}: {len(out['ingredients'])} active ingredients, "
          f"{len(banned['banned'])} banned names")


if __name__ == "__main__":
    if "--registry" in sys.argv or "--registry-only" in sys.argv:
        print("PART B: pesticide registry")
        build_registry()
    if "--registry-only" not in sys.argv:
        print("PART A: vector database (this takes a few minutes)")
        build_vector_db()
    print("Done.")
