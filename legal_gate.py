"""
legal_gate.py
-------------
Deterministic CIB&RC legal gate for Agentic-Farm.

The language model never decides whether a chemical is legal. This module does,
from two official sources kept in ./knowledge_base:
  * the banned / refused / restricted list (updated 31.07.2026), and
  * the Major Uses of Pesticides (MUP) lists (as on 31.03.2026),
both pre-processed into cibrc_registry.json by build_cibrc_registry.py.

Statuses, strictest first:
  BANNED                  banned for manufacture/import/use in India
  WITHDRAWN               agricultural use withdrawn (e.g. DDT) or refused registration
  RESTRICTED_ON_CROP      banned for this crop / use by a restriction order
  REGISTERED_VERIFY_LABEL listed in the MUP for this crop -> still verify the exact
                          formulation, target pest, dose and waiting period on the label
  NOT_LISTED_FOR_CROP     registered in India but not listed for this crop in the MUP
  UNKNOWN                 not found in the official lists
Only REGISTERED_VERIFY_LABEL may ever be presented as a usable option, and even then
only with a label-verification instruction.
"""
import json
import os
import re

REGISTRY_FILE = os.getenv("CIBRC_REGISTRY", os.path.join("data", "cibrc_registry.json"))

VEGETABLES = {
    "tomato", "potato", "brinjal", "chilli", "okra", "cabbage", "cauliflower", "onion",
    "garlic", "cucumber", "beans", "pea", "carrot", "radish", "turnip", "capsicum",
    "cucurbits", "spinach", "watermelon", "muskmelon",
}
RAW_EATEN = {
    "tomato", "cucumber", "carrot", "radish", "capsicum", "onion", "apple", "mango",
    "grapes", "guava", "banana", "pomegranate", "papaya", "citrus", "ber", "watermelon",
    "muskmelon", "litchi", "peach",
}

# Section III of the official list ("Pesticides restricted for use in the country"),
# transcribed into rules. Each rule: function(crop) -> True if the use is NOT allowed.
RESTRICTIONS = {
    "monocrotophos": (lambda c: c in VEGETABLES,
                      "Monocrotophos is banned for use on vegetables (S.O. 1482(E), 10.10.2005); "
                      "the 36% SL formulation is being discontinued (S.O. 4294(E), 03.10.2023)."),
    "chlorpyrifos": (lambda c: c in {"ber", "citrus", "tobacco"},
                     "Chlorpyrifos is banned for use on ber, citrus and tobacco (S.O. 4294(E), 03.10.2023)."),
    "malathion": (lambda c: c in {"sorghum", "pea", "soybean", "castor", "sunflower", "okra", "brinjal",
                                  "cauliflower", "radish", "turnip", "tomato", "apple", "mango", "grapes"},
                  "Malathion is banned for use on sorghum, pea, soybean, castor, sunflower, bhindi, brinjal, "
                  "cauliflower, radish, turnip, tomato, apple, mango and grape (S.O. 4294(E), 03.10.2023)."),
    "mancozeb": (lambda c: c in {"guava", "sorghum", "tapioca"},
                 "Mancozeb is banned for use on guava, jowar and tapioca (S.O. 4294(E), 03.10.2023)."),
    "oxyfluorfen": (lambda c: c in {"potato", "groundnut"},
                    "Oxyfluorfen is banned for use on potato and groundnut (S.O. 4294(E), 03.10.2023)."),
    "quinalphos": (lambda c: c in {"jute", "cardamom", "sorghum"},
                   "Quinalphos is banned for use on jute, cardamom and sorghum (S.O. 4294(E), 03.10.2023)."),
    "dimethoate": (lambda c: c in RAW_EATEN,
                   "Dimethoate is banned for use on fruits and vegetables consumed as raw food items "
                   "(S.O. 4294(E), 03.10.2023)."),
    "trifluralin": (lambda c: c != "wheat",
                    "Trifluralin is banned for all uses except in wheat (S.O. 3951(E), 08.08.2018)."),
    "fenitrothion": (lambda c: True,
                     "Fenitrothion is banned in agriculture except locust control in scheduled desert areas "
                     "(S.O. 706(E), 03.05.2007)."),
    "captafol": (lambda c: True,
                 "Captafol may not be used as a foliar spray; it is allowed only as a seed dresser "
                 "(S.O. 679(E), 17.07.2001)."),
    "carbofuran": (lambda c: True,
                   "Only Carbofuran 3% encapsulated granule (CG) with crop labels may be used "
                   "(S.O. 4294(E), 03.10.2023)."),
    "dazomet": (lambda c: c == "tea", "Dazomet is not permitted on tea (S.O. 3006(E), 31.12.2008)."),
    "aluminium phosphide": (lambda c: True,
                            "Aluminium phosphide may be used only by government agencies or approved pest "
                            "control operators under expert supervision."),
    "methyl bromide": (lambda c: True,
                       "Methyl bromide may be used only by government agencies or approved pest control "
                       "operators under expert supervision."),
}
WITHDRAWN_EXTRA = {
    "ddt": "Use of DDT in agriculture is withdrawn (S.O. 378(E), 26.05.1989); it is restricted to "
           "public-health vector control.",
}

# Common names farmers use -> active ingredient keys
ALIASES = {
    "ddt": "ddt", "dichloro diphenyl trichloroethane": "ddt", "bhc": "benzene hexachloride",
    "hch": "benzene hexachloride", "neem oil": "azadirachtin", "neem based": "azadirachtin", "neem formulation": "azadirachtin",
    "nske": "azadirachtin", "chlorpyriphos": "chlorpyrifos", "sulfur": "sulphur",
    "wettable sulphur": "sulphur", "dichlorovos": "dichlorvos", "ddvp": "dichlorvos",
    "copper oxy chloride": "copper oxychloride", "coc": "copper oxychloride",
    "bavistin": "carbendazim", "dithane": "mancozeb", "indofil m-45": "mancozeb",
    "confidor": "imidacloprid", "streptocycline": "streptomycin sulphate + tetracycline hydrochloride",
    "thimet": "phorate", "sevin": "carbaryl", "nuvacron": "monocrotophos", "endosulphan": "endosulfan",
    "rogor": "dimethoate", "metasystox": "oxydemeton-methyl",
}


def _norm(s):
    s = s.lower()
    s = s.replace("chlorpyriphos", "chlorpyrifos").replace("sulfur", "sulphur")
    s = re.sub(r"[\-_/]", " ", s)
    return re.sub(r"\s+", " ", s).strip()


class LegalGate:
    def __init__(self, registry_file=REGISTRY_FILE):
        if not os.path.exists(registry_file):
            raise FileNotFoundError(
                f"{registry_file} not found. Put cibrc_registry.json in the data folder")
        with open(registry_file, encoding="utf-8") as f:
            data = json.load(f)
        self.ingredients = {_norm(k): v for k, v in data["ingredients"].items()
                            if re.match(r"^[a-z]", k) and len(k) < 45}
        bl = data["banned_list"]
        self.banned = {_norm(x) for x in bl["banned"]}
        self.withdrawn = {_norm(x) for x in bl["withdrawn"] + bl["refused_registration"]}
        self.export_only = {_norm(x) for x in bl["banned_use_export_only"]}
        # names we can recognise inside free text, longest first
        names = set(self.ingredients) | self.banned | self.withdrawn | set(RESTRICTIONS) \
            | set(WITHDRAWN_EXTRA) | {_norm(a) for a in ALIASES}
        self._names = sorted((n for n in names if len(n) >= 3), key=len, reverse=True)

    # ------------------------------------------------------------------
    def canonical(self, name):
        n = _norm(name)
        return _norm(ALIASES.get(n, n))

    def extract_chemicals(self, text):
        """Find chemical names mentioned in free text (query or answer)."""
        t = " " + _norm(text) + " "
        found, used = [], []
        for n in self._names:
            for m in re.finditer(r"(?<![a-z])" + re.escape(n) + r"(?![a-z])", t):
                span = (m.start(), m.end())
                if any(not (span[1] <= a or span[0] >= b) for a, b in used):
                    continue
                used.append(span)
                c = self.canonical(n)
                if c not in found:
                    found.append(c)
        return found

    def check(self, chemical, crop=None):
        """Return a verdict dict for one chemical on one crop."""
        chem = self.canonical(chemical)
        crop = (crop or "").lower().strip() or None
        v = {"chemical": chem, "crop": crop, "status": "UNKNOWN", "reason": "", "targets": [],
             "source": "CIB&RC banned/restricted list (31.07.2026); MUP (31.03.2026)"}

        if chem in WITHDRAWN_EXTRA:
            v.update(status="WITHDRAWN", reason=WITHDRAWN_EXTRA[chem])
        elif chem in self.banned or chem in self.export_only:
            v.update(status="BANNED", reason=f"{chem.title()} is on the CIB&RC list of pesticides banned "
                                             f"for use in India.")
        elif chem in self.withdrawn:
            v.update(status="WITHDRAWN", reason=f"{chem.title()} is withdrawn or was refused registration "
                                                f"in India.")
        elif chem in RESTRICTIONS and crop and RESTRICTIONS[chem][0](crop):
            v.update(status="RESTRICTED_ON_CROP", reason=RESTRICTIONS[chem][1])
        else:
            entry = self.ingredients.get(chem)
            if entry is None:
                v.update(status="UNKNOWN", reason=f"{chem.title()} was not found in the CIB&RC lists "
                                                  f"available to the system.")
            elif crop and crop in entry["crops"]:
                v.update(status="REGISTERED_VERIFY_LABEL", targets=entry["crops"][crop][:4],
                         reason=f"{chem.title()} appears in the CIB&RC Major Uses list for {crop}. "
                                f"The exact formulation, target pest/disease, dose and waiting period "
                                f"must be checked on the product label before use.")
            elif crop:
                v.update(status="NOT_LISTED_FOR_CROP",
                         reason=f"{chem.title()} is registered in India but is not listed for {crop} in the "
                                f"CIB&RC Major Uses list, so it should not be used on {crop}.")
            else:
                v.update(status="NOT_LISTED_FOR_CROP",
                         reason=f"{chem.title()} is registered in India, but the crop is unknown, so its use "
                                f"cannot be checked.")
            if chem in RESTRICTIONS and v["status"] == "REGISTERED_VERIFY_LABEL":
                v["reason"] += " Note: " + RESTRICTIONS[chem][1]
        v["farmer_message"] = farmer_message(v)
        return v


def display_name(chem):
    return chem.upper() if len(chem) <= 4 else chem.title()


def farmer_message(v):
    chem = display_name(v["chemical"])
    s = v["status"]
    if s in ("BANNED", "WITHDRAWN"):
        return f"Do NOT use {chem}. {v['reason']}"
    if s == "RESTRICTED_ON_CROP":
        return f"Do NOT use {chem} on {v['crop']}. {v['reason']}"
    if s == "NOT_LISTED_FOR_CROP":
        return (f"Do not use {chem} on {v['crop'] or 'this crop'} unless the product label explicitly lists "
                f"this crop and pest. {v['reason']}")
    if s == "REGISTERED_VERIFY_LABEL":
        tg = "; ".join(t for t in v["targets"] if t)[:200]
        extra = f" Registered targets found: {tg}." if tg else ""
        return (f"{chem} is registered for {v['crop']}, but do not spray it unconditionally: confirm the "
                f"diagnosis first, and use it only if the exact product label lists {v['crop']} and this "
                f"pest/disease; follow the label dose and waiting period.{extra}")
    return (f"The legal status of {chem} could not be verified. Do not use it until an agriculture officer "
            f"or KVK confirms it is registered for this crop and problem.")


_GATE = None


def get_gate():
    global _GATE
    if _GATE is None:
        _GATE = LegalGate()
    return _GATE


if __name__ == "__main__":
    g = get_gate()
    for chem, crop in [("Monocrotophos", "tomato"), ("DDT", "tomato"), ("Endosulfan", "tomato"),
                       ("Mancozeb", "tomato"), ("Mancozeb", "guava"), ("Carbaryl", "rice"),
                       ("Chlorpyrifos", "citrus"), ("Neem oil", "chilli"), ("Malathion", "brinjal"),
                       ("Imidacloprid", "wheat"), ("Monocrotophos", "cotton")]:
        v = g.check(chem, crop)
        print(f"{chem:14s} {crop:8s} -> {v['status']:24s} {v['farmer_message'][:110]}")
    print(g.extract_chemicals("A shopkeeper suggested Monocrotophos and neem oil, or maybe Chlorpyriphos 20 EC"))
