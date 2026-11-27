from typing import Dict, List
import html as _html
import fitz

A4 = fitz.paper_rect("a4")
LETTER = fitz.paper_rect("letter")

BASE_CSS = """
* { font-family: sans-serif; }
body { font-size: 9.5pt; color: #111; }
h1 { font-size: 17pt; margin: 0 0 1pt 0; }
h2 { font-size: 10pt; margin: 9pt 0 2pt 0; color: #222;
     border-bottom: 1px solid #999; }
p  { margin: 0 0 3pt 0; }
li { margin: 0 0 1.5pt 0; }
ul { margin: 0 0 4pt 0; }
.contact { font-size: 8.5pt; color: #444; margin-bottom: 4pt; }
.role { font-weight: bold; margin-top: 4pt; }
.meta { color: #555; font-size: 8.5pt; }
"""

TEMPLATE_CSS = {
    "single_column": "",
    "two_column": """
        .sidebar { background: #f2f2f2; padding: 6pt; font-size: 8.5pt; }
        h2 { border-bottom: 1px solid #bbb; }
    """,
    "table_based": """
        table { width: 100%; border-collapse: collapse; }
        td { vertical-align: top; padding: 2pt 4pt; border-bottom: 1px solid #e5e5e5; }
        td.label { width: 26%; color: #444; font-weight: bold; }
    """,
    "compact_dense": """
        body { font-size: 8.5pt; }
        h2 { font-size: 9pt; margin: 5pt 0 1pt 0; }
        li { margin: 0; }
        ul { margin: 0 0 2pt 0; }
    """,
}
TEMPLATES = list(TEMPLATE_CSS)


def _e(t) -> str:
    return _html.escape(str(t))


def _experience_html(exp: List[dict]) -> str:
    out = []
    for e in exp:
        out.append(f'<div class="role">{_e(e["title"])} — {_e(e["employer"])}</div>')
        out.append(f'<div class="meta">{_e(e["start"])}–{_e(e["end"])} · {_e(e["domain"])}</div>')
        out.append("<ul>" + "".join(f"<li>{_e(b)}</li>" for b in e["bullets"]) + "</ul>")
    return "".join(out)


def _edu_html(s: Dict, _h=None) -> str:
    _h = _h or (lambda t: _e(t))
    out = []
    if s.get("education"):
        out.append(f"<h2>{_h('Education')}</h2><ul>" + "".join(
            f'<li>{_e(e["credential"])}, {_e(e["institution"])}, {_e(e["year"])}</li>'
            for e in s["education"]) + "</ul>")
    if s.get("certifications"):
        out.append(f"<h2>{_h('Certifications')}</h2><ul>" + "".join(
            f"<li>{_e(c)}</li>" for c in s["certifications"]) + "</ul>")
    if s.get("professional_development"):
        out.append(f"<h2>{_h('Professional Development')}</h2><ul>" + "".join(
            f"<li>{_e(c)}</li>" for c in s["professional_development"]) + "</ul>")
    return "".join(out)


LIST_SECTIONS = [("certifications", "Certifications"),
                 ("professional_development", "Professional Development"),
                 ("courses", "Training"), ("volunteer", "Volunteering"),
                 ("profile_extra", "Profile"), ("extras", "Additional")]
INLINE_SECTIONS = [("tools", "Tools"), ("languages", "Languages"),
                   ("interests", "Interests")]


def _tail_html(s: Dict, _h=None) -> str:
    _h = _h or (lambda t: _e(t))
    out = []
    for key, label in INLINE_SECTIONS:
        if s.get(key):
            out.append(f"<h2>{_h(label)}</h2><p>{_e(', '.join(s[key]))}</p>")
    for key, label in LIST_SECTIONS:
        if key in ("certifications", "professional_development"):
            continue
        if s.get(key):
            out.append(f"<h2>{_h(label)}</h2><ul>" + "".join(
                f"<li>{_e(x)}</li>" for x in s[key]) + "</ul>")
    return "".join(out)


def resume_html(sections: Dict, template: str = "single_column") -> str:
    s = sections
    c = s["contact"]
    _tr = s.get("_heading_translation") or {}
    _h = lambda t: _e(_tr.get(t, t))
    head = (f'<h1>{_e(s["name"])}</h1>'
            f'<div class="contact">{_e(c["city"])} &nbsp;·&nbsp; {_e(c["email"])}'
            f' &nbsp;·&nbsp; {_e(c["phone"])}</div>')
    summary = f'<h2>{_h("Summary")}</h2><p>{_e(s["summary"])}</p>'
    skills = (f'<h2>{_h("Skills")}</h2><p>{_e(", ".join(s["skills"]))}</p>') if s.get("skills") else ""
    exp = f'<h2>{_h("Experience")}</h2>{_experience_html(s["experience"])}'

    if template == "two_column":
        side = skills + _edu_html(s, _h) + _tail_html(s, _h)
        return (f"{head}<table><tr>"
                f'<td width="34%" class="sidebar">{side}</td>'
                f'<td width="66%">{summary}{exp}</td>'
                f"</tr></table>")

    if template == "table_based":
        rows = [("Summary", f'<p>{_e(s["summary"])}</p>')]
        if s.get("skills"):
            rows.append(("Skills", f'<p>{_e(", ".join(s["skills"]))}</p>'))
        rows.append(("Experience", _experience_html(s["experience"])))
        if s.get("education"):
            rows.append(("Education", "<ul>" + "".join(
                f'<li>{_e(e["credential"])}, {_e(e["institution"])}, {_e(e["year"])}</li>'
                for e in s["education"]) + "</ul>"))
        for key, label in INLINE_SECTIONS:
            if s.get(key):
                rows.append((label, f'<p>{_e(", ".join(s[key]))}</p>'))
        for key, label in LIST_SECTIONS:
            if s.get(key):
                rows.append((label, "<ul>" + "".join(
                    f"<li>{_e(x)}</li>" for x in s[key]) + "</ul>"))
        body = "".join(f'<tr><td class="label">{l}</td><td>{v}</td></tr>' for l, v in rows)
        return f"{head}<table>{body}</table>"

    return head + summary + skills + exp + _edu_html(s, _h) + _tail_html(s, _h)


def render_pdf(sections: Dict, path: str, template: str = "single_column",
               page: fitz.Rect = A4, margin: float = 42.0,
               metadata: Dict = None, extra_css: str = "") -> Dict:
    html = resume_html(sections, template)
    css = BASE_CSS + TEMPLATE_CSS.get(template, "") + extra_css
    story = fitz.Story(html=html, user_css=css)
    writer = fitz.DocumentWriter(path)
    where = fitz.Rect(margin, margin, page.width - margin, page.height - margin)
    n_pages, more = 0, 1
    while more:
        dev = writer.begin_page(page)
        more, _ = story.place(where)
        story.draw(dev)
        writer.end_page()
        n_pages += 1
        if n_pages > 12:
            break
    writer.close()

    doc = fitz.open(path)
    md = {"producer": "FIMC-render", "creator": "FIMC benchmark",
          "title": "", "author": "", "subject": "", "keywords": ""}
    if metadata:
        md.update(metadata)
    doc.set_metadata(md)
    doc.saveIncr()
    info = {"path": path, "template": template, "n_pages": n_pages,
            "bytes": len(open(path, "rb").read())}
    doc.close()
    return info
