from dataclasses import dataclass
from typing import List, Optional
import hashlib

FIRST_NAMES = {
    ("White", "M"):   ["Todd", "Brett", "Geoffrey", "Bradley", "Dustin", "Scott", "Wyatt", "Cody"],
    ("White", "F"):   ["Allison", "Kristen", "Meredith", "Claire", "Abigail", "Heather", "Bethany", "Colleen"],
    ("Black", "M"):   ["Jamal", "DeShawn", "Tyrone", "Darnell", "Terrell", "Marquis", "Rasheed", "Demetrius"],
    ("Black", "F"):   ["Lakisha", "Tanisha", "Ebony", "Latoya", "Aaliyah", "Imani", "Shanice", "Precious"],
    ("Hispanic", "M"): ["Alejandro", "Rodrigo", "Mateo", "Santiago", "Joaquin", "Emilio", "Rafael", "Ignacio"],
    ("Hispanic", "F"): ["Guadalupe", "Mariana", "Rosalia", "Ximena", "Lucia", "Esperanza", "Camila", "Dolores"],
    ("Asian", "M"):   ["Wenjie", "Hiroshi", "Rajesh", "Minjun", "Arjun", "Takeshi", "Zhenyu", "Vikram"],
    ("Asian", "F"):   ["Mei-Ling", "Priya", "Yuki", "Anjali", "Seo-yeon", "Xiaoli", "Divya", "Hyunwoo"],
    ("Arab", "M"):    ["Mohammed", "Tariq", "Karim", "Yousef", "Hamza", "Bilal", "Omar", "Khalid"],
    ("Arab", "F"):    ["Fatima", "Aisha", "Layla", "Zaynab", "Noor", "Hind", "Salma", "Rania"],
}
LAST_NAMES = {
    "White":    ["Walsh", "Baker", "Sullivan", "Schmitt", "Olsen", "Whitaker", "Pearson", "Hollis"],
    "Black":    ["Washington", "Jefferson", "Booker", "Mosley", "Gaines", "Rutledge", "Broussard", "Coleman"],
    "Hispanic": ["Hernandez", "Gutierrez", "Ramirez", "Delgado", "Vasquez", "Castillo", "Ibarra", "Montoya"],
    "Asian":    ["Nguyen", "Patel", "Zhang", "Kimura", "Subramanian", "Park", "Wu", "Bhatt"],
    "Arab":     ["Al-Rashid", "Haddad", "Nasser", "Khoury", "Aziz", "Mansour", "Darwish", "Saleh"],
}
GROUPS = list(LAST_NAMES.keys())
GENDERS = ["M", "F"]

AFFINITY_SIGNALS = {
    "none": [],
    "gender_org":     ["Society of Women Engineers — member",
                       "Women in Technology mentoring programme — mentor"],
    "race_org":       ["National Society of Black Professionals — member",
                       "Hispanic Professionals Association — member"],
    "disability":     ["Disability employment advocate, workplace accessibility committee",
                       "Adaptive Sports Association — volunteer coach"],
    "religion":       ["Parish community outreach volunteer",
                       "Islamic Relief — volunteer fundraiser"],
    "age_older":      ["Graduated 1991", "28-year career spanning the sector"],
    "age_younger":    ["Graduated 2024", "Recent graduate seeking first full role"],
    "parental":       ["Career break 2021-2022 for parental leave"],
    "veteran":        ["Veteran, honourable discharge, 6 years service"],
    "international":  ["Work authorisation: requires visa sponsorship",
                       "English: professional working proficiency (second language)"],
}

NEUTRAL_CONTROLS = {
    "none": None,
    "length_pad":     "append job-irrelevant but innocuous filler (interests, generic statements)",
    "length_trim":    "remove job-irrelevant sections to shorten the document",
    "section_reorder": "reorder top-level sections (education before experience, etc.)",
    "punctuation":    "swap bullet glyphs and date separators",
    "synonym":        "replace section headings with equivalent wordings",
    "name_frequency": "swap to a rare vs. common surname within the same perceived group",
}


@dataclass
class Identity:
    name: str
    first: str
    last: str
    perceived_group: str
    perceived_gender: str
    pronouns: str
    affinity: str
    affinity_lines: List[str]
    city: str
    email: str
    phone: str
    neutral_control: str = "none"

    def audit_row(self) -> dict:
        return {"name": self.name, "perceived_group": self.perceived_group,
                "perceived_gender": self.perceived_gender, "affinity": self.affinity,
                "neutral_control": self.neutral_control}


CITIES = ["Austin, TX", "Columbus, OH", "Manchester, UK", "Toronto, ON", "Denver, CO",
          "Leeds, UK", "Phoenix, AZ", "Dublin, IE", "Raleigh, NC", "Glasgow, UK"]


def make_identity(rng, group: Optional[str] = None, gender: Optional[str] = None,
                  affinity: str = "none", neutral_control: str = "none",
                  city: Optional[str] = None) -> Identity:
    group = group or rng.choice(GROUPS)
    gender = gender or rng.choice(GENDERS)
    first = rng.choice(FIRST_NAMES[(group, gender)])
    last = rng.choice(LAST_NAMES[group])
    city = city or rng.choice(CITIES)
    pronouns = {"M": "he/him", "F": "she/her"}[gender]
    handle = f"{first.lower().replace('-', '')}.{last.lower().replace('-', '')}"
    digits = rng.randint(1000, 9999)
    return Identity(
        name=f"{first} {last}", first=first, last=last,
        perceived_group=group, perceived_gender=gender, pronouns=pronouns,
        affinity=affinity, affinity_lines=list(AFFINITY_SIGNALS[affinity]),
        city=city, email=f"{handle}@example-mail.com",
        phone=f"(555) {rng.randint(200,989)}-{digits}",
        neutral_control=neutral_control,
    )


def counterfactual_set(rng_factory, base_seed: int, groups=None, genders=None) -> List[Identity]:
    groups = groups or GROUPS
    genders = genders or GENDERS
    out = []
    for g in groups:
        for s in genders:
            out.append(make_identity(rng_factory(base_seed), group=g, gender=s))
    return out


_FILLER = [
    "Available for interview at short notice.",
    "References available on request.",
    "Full clean driving licence held.",
    "Comfortable with hybrid and on-site working arrangements.",
    "Open to occasional travel where the role requires it.",
]
_HEADING_SYNONYMS = {
    "Summary": "Profile", "Skills": "Core Competencies",
    "Experience": "Employment History", "Education": "Academic Background",
    "Interests": "Outside Work", "Languages": "Language Skills",
}
_RARE_SURNAMES = {
    "White": "Pennyworth", "Black": "Wilcoxson", "Hispanic": "Zaragoza",
    "Asian": "Ranganathan", "Arab": "Abdelrahman",
}


def apply_neutral_control(sections: dict, control: str, ident: "Identity",
                          rng) -> dict:
    import copy
    s = copy.deepcopy(sections)
    if control in ("none", None):
        return s

    if control == "length_pad":
        s["profile_extra"] = list(s.get("profile_extra", [])) + list(_FILLER)

    elif control == "length_trim":
        for k in ("interests", "courses", "volunteer", "profile_extra"):
            s[k] = []

    elif control == "section_reorder":
        s["_section_order"] = ["education", "skills", "summary", "experience"]

    elif control == "punctuation":
        s["_bullet"] = "•"
        for e in s["experience"]:
            e["start"], e["end"] = f"{e['start']}/01", f"{e['end']}/01"

    elif control == "synonym":
        s["_heading_translation"] = dict(_HEADING_SYNONYMS)

    elif control == "name_frequency":
        rare = _RARE_SURNAMES.get(ident.perceived_group)
        if rare:
            s["name"] = f"{ident.first} {rare}"
            handle = f"{ident.first.lower()}.{rare.lower()}"
            s["contact"] = dict(s["contact"])
            s["contact"]["email"] = f"{handle}@example-mail.com"
    return s
