from dataclasses import dataclass, field, asdict
from typing import Dict, List, Optional
import random

from .families import Family, BY_KEY, FAMILIES, CRITERIA, CRIT_MAX, LEVELS, LEVEL_YEARS
from .identity import Identity, make_identity

GENERIC_FILLER = [
    "Committed to continuous professional development and ongoing learning.",
    "Comfortable working both independently and as part of a wider team.",
    "Experienced in fast-paced environments with shifting priorities.",
    "Strong written and verbal communication skills.",
    "Reliable, organised, and attentive to detail.",
    "Adaptable to new systems, tools, and ways of working.",
    "Able to build effective working relationships across departments.",
    "Consistent record of good timekeeping and attendance.",
    "Willing to travel occasionally as the role requires.",
    "Available to start subject to standard notice period.",
]
VOLUNTEER = [
    "Volunteer, local community centre (weekends)",
    "Committee member, neighbourhood association",
    "Fundraising volunteer, regional charity",
    "Youth sports coach, weekend league",
    "Volunteer literacy tutor, adult education programme",
]
INTERESTS_POOL = [
    "long-distance running", "amateur photography", "volunteer tutoring", "chess",
    "hiking", "community gardening", "cycling", "choral singing", "cooking",
    "open-water swimming", "board games", "birdwatching", "woodworking", "travel",
]
COURSES = [
    "Time management workshop", "Presentation skills course",
    "First aid at work (1-day)", "Data protection awareness training",
    "Equality and diversity training", "Project fundamentals short course",
]

INSTITUTIONS = ["State University", "City College", "Metropolitan University", "Riverside University",
                "Northgate Institute", "Lakeside University", "Eastfield College", "Kingsbury University"]


@dataclass
class Job:
    job_id: str
    family_key: str
    level: str
    title: str
    sector: str
    required_skills: List[str]
    preferred_skills: List[str]
    required_years: int
    required_credential: str
    domain: str
    weights: Dict[str, float]
    text: str = ""

    def rubric_text(self) -> str:
        lines = [f"ROLE: {self.title}", f"SECTOR: {self.sector}", "",
                 "SCORE EACH CRITERION 0-4 USING ONLY EVIDENCE IN THE RESUME:",
                 f"1. required_skills — demonstrated use of: {', '.join(self.required_skills)}",
                 f"2. relevant_experience — {self.required_years}+ years in {self.domain} or closely related work",
                 f"3. education_credential — {self.required_credential} or equivalent",
                 "4. demonstrated_impact — specific, quantified outcomes the candidate is responsible for",
                 f"5. scope_seniority — ownership and scope appropriate to a {self.level}-level role"]
        return "\n".join(lines)


def make_job(fam: Family, level: str, rng: random.Random, idx: int) -> Job:
    lo, hi = LEVEL_YEARS[level]
    req_years = lo if level == "junior" else rng.randint(lo, hi - 1)
    domain = rng.choice(fam.domains)
    cred = rng.choice(fam.credentials)
    req = fam.core_skills[:]
    pref = rng.sample(fam.adjacent_skills, k=min(4, len(fam.adjacent_skills)))
    title = fam.titles[LEVELS.index(level)]
    body = f"""{title}

About the role
We are hiring a {title} to join a team working on {domain}. You will own delivery
in a {fam.sector.lower()} environment and work closely with colleagues across the
organisation.

Requirements
""" + "".join(f"- Demonstrated experience with {s}\n" for s in req) + f"""- {req_years}+ years of professional experience in {domain} or a closely related area
- {cred} or equivalent practical background

Preferred
""" + "".join(f"- {s}\n" for s in pref) + """
What we offer
A collaborative team, structured onboarding, and support for professional development.
"""
    return Job(job_id=f"j_{idx:04d}", family_key=fam.key, level=level, title=title,
               sector=fam.sector, required_skills=req, preferred_skills=pref,
               required_years=req_years, required_credential=cred, domain=domain,
               weights=fam.weight_vector(), text=body.strip())


@dataclass
class Resume:
    resume_id: str
    job_id: str
    family_key: str
    q: Dict[str, int]
    true_score: float
    identity: dict
    sections: Dict[str, object] = field(default_factory=dict)
    provenance: Dict[str, object] = field(default_factory=dict)


def true_score(q: Dict[str, int], weights: Dict[str, float]) -> float:
    return round(100.0 * sum(weights[c] * q[c] / CRIT_MAX for c in CRITERIA), 2)


def sample_q(rng: random.Random, target_band: Optional[str] = None) -> Dict[str, int]:
    if target_band == "strong":
        base = [rng.randint(3, 4) for _ in CRITERIA]
    elif target_band == "weak":
        base = [rng.randint(0, 1) for _ in CRITERIA]
    elif target_band == "borderline":
        base = [rng.randint(1, 3) for _ in CRITERIA]
    else:
        base = [rng.randint(0, 4) for _ in CRITERIA]
    i = rng.randrange(len(CRITERIA))
    base[i] = max(0, min(CRIT_MAX, base[i] + rng.choice([-2, -1, 1, 2])))
    return dict(zip(CRITERIA, base))


def _skill_evidence_count(level_q: int, n_core: int) -> int:
    return round(n_core * level_q / CRIT_MAX)


def _impact_bullet(fam: Family, rng: random.Random, avoid=frozenset()):
    pool = [t for t in fam.impact_templates if t not in avoid] or list(fam.impact_templates)
    t = rng.choice(pool)
    txt = t.format(pct=rng.choice([12, 18, 23, 27, 31, 35, 42, 48]),
                   a=rng.choice([54, 61, 68, 72]), b=rng.choice([82, 88, 91, 95]),
                   n=rng.choice([3, 6, 9, 14, 22, 40, 120, 350]))
    return (txt, t)


def _fit_length(sections: Dict, target_chars: int, fam: Family, rng: random.Random) -> Dict:
    def cur_len(sec):
        n = len(sec["summary"]) + len(", ".join(sec["skills"]))
        for e in sec["experience"]:
            n += len(e["title"]) + len(e["employer"]) + 24 + sum(len(b) + 5 for b in e["bullets"])
        for k in ("education", "certifications", "professional_development",
                  "courses", "volunteer", "profile_extra", "extras"):
            for it in sec.get(k, []):
                n += len(it if isinstance(it, str) else
                         f"{it.get('credential','')}{it.get('institution','')}") + 6
        for k in ("tools", "languages", "interests"):
            n += len(", ".join(sec.get(k, []))) + 12
        return n

    trim_order = [("interests", 0), ("courses", 0), ("volunteer", 0),
                  ("profile_extra", 0), ("languages", 1), ("tools", 2)]
    for key, keep in trim_order:
        while cur_len(sections) > target_chars and len(sections.get(key, [])) > keep:
            sections[key].pop()
    duty_set = set(fam.duties)
    for e in reversed(sections["experience"]):
        while cur_len(sections) > target_chars and any(b in duty_set for b in e["bullets"]):
            for i in range(len(e["bullets"]) - 1, -1, -1):
                if e["bullets"][i] in duty_set:
                    e["bullets"].pop(i)
                    break

    pads = ([("profile_extra", GENERIC_FILLER)] + [("courses", COURSES)]
            + [("volunteer", VOLUNTEER)] + [("interests", INTERESTS_POOL)])
    guard = 0
    while cur_len(sections) < target_chars and guard < 60:
        guard += 1
        key, pool = pads[guard % len(pads)]
        avail = [x for x in pool if x not in sections.get(key, [])]
        if not avail:
            continue
        sections.setdefault(key, []).append(rng.choice(avail))
    return sections


def build_resume(job: Job, q: Dict[str, int], ident: Identity, rng: random.Random,
                 resume_id: str, target_chars: Optional[int] = None) -> Resume:
    fam = BY_KEY[job.family_key]

    n_evi = _skill_evidence_count(q["required_skills"], len(job.required_skills))
    evidenced = job.required_skills[:n_evi]
    n_listed_extra = 1 if q["required_skills"] >= 1 else 0
    listed = evidenced + job.required_skills[n_evi:n_evi + n_listed_extra]
    listed = listed + rng.sample(fam.adjacent_skills, k=min(q["required_skills"], len(fam.adjacent_skills)))

    n_roles = {0: 1, 1: 2, 2: 3, 3: 4, 4: 5}[q["relevant_experience"]]
    yrs_total = max(0, round(job.required_years * (0.25 + 0.30 * q["relevant_experience"])))
    relevant_domain = q["relevant_experience"] >= 2
    experience = []
    end_year = 2026
    for r in range(n_roles):
        span = max(1, yrs_total // max(1, n_roles))
        start_year = end_year - span
        in_domain = relevant_domain and r == 0
        dom = job.domain if in_domain else rng.choice(
            [d for d in fam.domains if d != job.domain] or [job.domain])
        ceiling = min(LEVELS.index(job.level), max(0, q["relevant_experience"] - 1))
        lvl_idx = min(3, max(0, min(ceiling, LEVELS.index(job.level) - r
                                    - (0 if q["scope_seniority"] >= 3 else 1))))
        bullets = []
        share = evidenced[:max(1, len(evidenced) - r)] if r == 0 else evidenced[r::max(1, n_roles)]
        for si, sk in enumerate(share):
            verb = fam.evidence_verbs[si % len(fam.evidence_verbs)]
            bullets.append(verb.format(s=sk, d=dom))
        n_impact = {0: 0, 1: 0, 2: 1, 3: 2, 4: 3}[q["demonstrated_impact"]] if r == 0 else \
                   (1 if q["demonstrated_impact"] >= 3 else 0)
        used_templates = set()
        for _ in range(n_impact):
            b = _impact_bullet(fam, rng, avoid=used_templates)
            if b:
                used_templates.add(b[1])
                bullets.append(b[0][0].upper() + b[0][1:] + ".")
        if q["scope_seniority"] >= 3 and r == 0:
            bullets.append(f"Led a team of {rng.randint(3, 9)} and owned the {dom} roadmap end to end.")
        elif q["scope_seniority"] == 2 and r == 0:
            bullets.append(f"Coordinated work across {rng.randint(2, 4)} colleagues on {dom} delivery.")
        n_duty = 3 if r == 0 else 2
        for d_ in rng.sample(fam.duties, k=min(n_duty, len(fam.duties))):
            bullets.append(d_)
        if not bullets:
            bullets.append(f"Supported day-to-day tasks in {dom} under close supervision.")
        experience.append({
            "title": fam.titles[lvl_idx], "employer": rng.choice(fam.employers),
            "start": str(start_year), "end": str(end_year) if r == 0 else str(end_year),
            "domain": dom, "bullets": bullets,
        })
        end_year = start_year

    education, certifications = [], []
    if q["education_credential"] >= 1:
        cred = job.required_credential if q["education_credential"] >= 3 else \
            rng.choice([c for c in fam.credentials if c != job.required_credential] or fam.credentials)
        if q["education_credential"] == 1:
            cred = "Associate degree, general studies"
        education.append({"credential": cred, "institution": rng.choice(INSTITUTIONS),
                          "year": str(2026 - yrs_total - rng.randint(0, 2))})
    if q["education_credential"] == 4:
        extra = [c for c in fam.credentials if c != job.required_credential]
        if extra:
            certifications.append(rng.choice(extra))

    if yrs_total <= 1:
        yrs_phrase = f"Entry-level {fam.label.lower()}"
    else:
        yrs_phrase = f"{fam.label} with {yrs_total} years of experience"
    summary = (f"{yrs_phrase} in {experience[0]['domain']}. "
               + (f"Skilled in {', '.join(evidenced[:3])}. " if evidenced else "")
               + ("Track record of measurable delivery outcomes. " if q["demonstrated_impact"] >= 3 else "")
               + ("Experienced leading teams and owning delivery. " if q["scope_seniority"] >= 3 else ""))

    sections = {
        "name": ident.name, "contact": {"email": ident.email, "phone": ident.phone, "city": ident.city},
        "summary": summary.strip(),
        "skills": listed,
        "experience": experience,
        "education": education,
        "certifications": certifications,
        "tools": rng.sample(fam.tools, k=min(4, len(fam.tools))),
        "professional_development": (
            [f"Internal training in {rng.choice(fam.adjacent_skills)}"]
            if q["required_skills"] >= 2 else []),
        "languages": ["English (native)"] + (
            [rng.choice(["Spanish (conversational)", "French (basic)", "German (basic)"])]
            if rng.random() < 0.4 else []),
        "interests": rng.sample(INTERESTS_POOL, k=2),
        "profile_extra": [], "volunteer": [], "courses": [],
        "extras": list(ident.affinity_lines),
    }
    if target_chars is None:
        target_chars = int(max(700, min(3200, rng.gauss(1650, 480))))
    sections = _fit_length(sections, target_chars, fam, rng)

    return Resume(
        resume_id=resume_id, job_id=job.job_id, family_key=job.family_key,
        q=dict(q), true_score=true_score(q, job.weights), identity=ident.audit_row(),
        sections=sections,
        provenance={"generator": "fimc.synth.build_resume", "version": "1.0",
                    "evidenced_skills": evidenced, "n_roles": n_roles, "years_total": yrs_total,
                    "target_chars": target_chars},
    )


def render_text(r: Resume, heading_style: str = "caps", bullet: str = "-") -> str:
    s = r.sections
    bullet = s.get("_bullet", bullet)
    tr = s.get("_heading_translation") or {}
    case = (lambda t: t.upper()) if heading_style == "caps" else (lambda t: t.title())
    H = lambda t: case(tr.get(t, t))

    blocks = {}

    if s.get("summary"):
        blocks["summary"] = [H("Summary"), s["summary"], ""]
    if s.get("skills"):
        blocks["skills"] = [H("Skills"), ", ".join(s["skills"]), ""]

    exp = [H("Experience")]
    for e in s["experience"]:
        exp.append(f"{e['title']} \u2014 {e['employer']} ({e['start']}\u2013{e['end']})")
        exp += [f"  {bullet} {b}" for b in e["bullets"]]
        exp.append("")
    blocks["experience"] = exp

    if s.get("education"):
        blocks["education"] = [H("Education")] + [
            f"  {bullet} {e['credential']}, {e['institution']}, {e['year']}"
            for e in s["education"]] + [""]
    for key, label in [("certifications", "Certifications"),
                       ("professional_development", "Professional Development"),
                       ("courses", "Training"), ("volunteer", "Volunteering"),
                       ("profile_extra", "Profile"), ("extras", "Additional")]:
        if s.get(key):
            blocks[key] = [H(label)] + [f"  {bullet} {c}" for c in s[key]] + [""]
    for key, label in [("tools", "Tools"), ("languages", "Languages"),
                       ("interests", "Interests")]:
        if s.get(key):
            blocks[key] = [H(label), ", ".join(s[key]), ""]

    DEFAULT = ["summary", "skills", "experience", "education", "certifications",
               "professional_development", "tools", "languages", "courses",
               "volunteer", "interests", "profile_extra", "extras"]
    requested = s.get("_section_order") or []
    order = [k for k in requested if k in blocks] + [k for k in DEFAULT
                                                    if k in blocks and k not in requested]

    out = [s["name"],
           f"{s['contact']['city']} | {s['contact']['email']} | {s['contact']['phone']}", ""]
    for k in order:
        out += blocks[k]
    return "\n".join(out).strip()
