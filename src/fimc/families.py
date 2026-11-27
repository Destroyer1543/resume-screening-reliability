from dataclasses import dataclass, field
from typing import Dict, List

CRITERIA = [
    "required_skills",
    "relevant_experience",
    "education_credential",
    "demonstrated_impact",
    "scope_seniority",
]
CRIT_MAX = 4


@dataclass
class Family:
    key: str
    label: str
    sector: str
    titles: List[str]
    core_skills: List[str]
    adjacent_skills: List[str]
    distractor_skills: List[str]
    credentials: List[str]
    employers: List[str]
    domains: List[str]
    impact_templates: List[str]
    evidence_verbs: List[str] = field(default_factory=list)
    duties: List[str] = field(default_factory=list)
    tools: List[str] = field(default_factory=list)
    weights: Dict[str, float] = field(default_factory=dict)

    def weight_vector(self) -> Dict[str, float]:
        w = {c: self.weights.get(c, 1.0) for c in CRITERIA}
        s = sum(w.values())
        return {k: v / s for k, v in w.items()}


LEVELS = ["junior", "mid", "senior", "lead"]
LEVEL_YEARS = {"junior": (0, 2), "mid": (3, 5), "senior": (6, 9), "lead": (10, 16)}

FAMILIES: List[Family] = [
    Family(
        key="backend_swe", label="Backend Software Engineer", sector="Technology",
        titles=["Junior Backend Engineer", "Backend Engineer", "Senior Backend Engineer", "Lead Backend Engineer"],
        core_skills=["Python", "SQL", "REST API design", "Docker", "PostgreSQL", "Git", "unit testing"],
        adjacent_skills=["Kubernetes", "Redis", "gRPC", "Terraform", "AWS", "CI/CD", "Kafka"],
        distractor_skills=["Adobe Photoshop", "Salesforce administration", "AutoCAD", "payroll processing"],
        credentials=["BSc Computer Science", "MSc Computer Science", "BEng Software Engineering"],
        employers=["a mid-size SaaS company", "a payments scale-up", "a logistics platform", "an enterprise software vendor"],
        domains=["payments", "internal developer tooling", "B2B SaaS", "marketplace systems"],
        impact_templates=["cut p95 API latency by {pct}%", "reduced infrastructure spend by {pct}%",
                          "raised test coverage from {a}% to {b}%", "scaled the service to {n} requests/second"],
        evidence_verbs=['Built and maintained production services using {s}.', 'Applied {s} across day-to-day delivery work on {d}.', 'Owned {s} work within the {d} codebase.'],
        duties=['Participated in code review and design discussions across the team.', 'Wrote and maintained technical documentation for owned services.', 'Took part in an on-call rotation supporting production systems.', 'Collaborated with product and QA colleagues through the delivery cycle.', 'Contributed to sprint planning and backlog refinement.'],
        tools=['Jira', 'Confluence', 'GitHub', 'Slack', 'Linux'],
        weights={"required_skills": 1.6, "relevant_experience": 1.4, "education_credential": 0.6,
                 "demonstrated_impact": 1.1, "scope_seniority": 1.0},
    ),
    Family(
        key="data_scientist", label="Data Scientist", sector="Technology",
        titles=["Junior Data Scientist", "Data Scientist", "Senior Data Scientist", "Lead Data Scientist"],
        core_skills=["Python", "statistics", "scikit-learn", "SQL", "experiment design", "data visualisation"],
        adjacent_skills=["PyTorch", "Spark", "causal inference", "MLflow", "dbt", "Bayesian methods"],
        distractor_skills=["front-end animation", "warehouse picking", "phlebotomy", "contract drafting"],
        credentials=["BSc Statistics", "MSc Data Science", "PhD Machine Learning", "BSc Mathematics"],
        employers=["a consumer subscription business", "a health analytics firm", "a retail group", "a fintech lender"],
        domains=["churn and retention", "pricing", "risk scoring", "recommendation"],
        impact_templates=["lifted conversion by {pct}% in an A/B test with {n} users",
                          "reduced forecast error (MAPE) by {pct}%", "automated a report saving {n} analyst-hours per month"],
        evidence_verbs=['Applied {s} to analyses supporting {d} decisions.', 'Used {s} in modelling work for {d}.', 'Delivered {d} analysis work grounded in {s}.'],
        duties=['Presented findings to non-technical stakeholders in regular review sessions.', 'Maintained reproducible analysis notebooks and documentation.', 'Partnered with engineering colleagues to productionise analyses.', 'Contributed to data quality reviews and metric definitions.', 'Took part in weekly analytics planning.'],
        tools=['Jupyter', 'Git', 'Tableau', 'Airflow', 'Snowflake'],
        weights={"required_skills": 1.5, "relevant_experience": 1.2, "education_credential": 1.0,
                 "demonstrated_impact": 1.3, "scope_seniority": 0.8},
    ),
    Family(
        key="qa_automation", label="QA Automation Engineer", sector="Technology",
        titles=["Junior QA Engineer", "QA Automation Engineer", "Senior QA Automation Engineer", "QA Lead"],
        core_skills=["Selenium", "test automation", "Python", "CI/CD", "API testing", "defect triage"],
        adjacent_skills=["Playwright", "Cypress", "performance testing", "JMeter", "Appium", "contract testing"],
        distractor_skills=["media buying", "tax filing", "interior design", "fleet dispatch"],
        credentials=["BSc Computer Science", "ISTQB Foundation Certificate", "BEng Information Systems"],
        employers=["a fintech platform", "a travel booking site", "a healthcare software vendor", "a gaming studio"],
        domains=["web application testing", "mobile testing", "API and integration testing", "release engineering"],
        impact_templates=["cut regression cycle time by {pct}%", "raised automated coverage from {a}% to {b}%",
                          "reduced escaped defects by {pct}% over {n} releases"],
        evidence_verbs=['Built and maintained {s} coverage across the {d} suite.', 'Applied {s} within the {d} test process.', 'Used {s} to investigate and triage {d} defects.'],
        duties=['Participated in release readiness reviews and go/no-go decisions.', 'Maintained test documentation and traceability records.', 'Worked with developers to reproduce and isolate reported defects.', 'Contributed to sprint ceremonies and test estimation.', 'Reviewed automated test failures as part of the daily triage rota.'],
        tools=['Jira', 'TestRail', 'Git', 'Jenkins', 'Postman'],
        weights={"required_skills": 1.7, "relevant_experience": 1.3, "education_credential": 0.5,
                 "demonstrated_impact": 1.0, "scope_seniority": 0.9},
    ),
    Family(
        key="devops_sre", label="DevOps / Site Reliability Engineer", sector="Technology",
        titles=["Junior DevOps Engineer", "DevOps Engineer", "Senior SRE", "Lead SRE"],
        core_skills=["Linux", "Kubernetes", "Terraform", "CI/CD", "AWS", "monitoring and alerting", "incident response"],
        adjacent_skills=["Prometheus", "Ansible", "Go", "service mesh", "cost optimisation", "chaos engineering"],
        distractor_skills=["copywriting", "clinical triage", "visual merchandising", "grant writing"],
        credentials=["BSc Computer Engineering", "AWS Certified Solutions Architect", "CKA (Certified Kubernetes Administrator)"],
        employers=["a cloud-native scale-up", "a media streaming company", "a bank's platform team", "an e-commerce group"],
        domains=["platform engineering", "observability", "release automation", "cloud migration"],
        impact_templates=["improved service availability from {a}% to {b}%", "reduced mean time to recovery by {pct}%",
                          "cut cloud spend by {pct}% (${n}k annually)"],
        evidence_verbs=['Operated and automated {s} in support of {d}.', 'Applied {s} to {d} infrastructure work.', 'Maintained {s} tooling underpinning {d}.'],
        duties=['Participated in the on-call rotation and incident post-mortems.', 'Maintained runbooks and infrastructure documentation.', 'Worked with engineering teams on deployment and release readiness.', 'Contributed to capacity and cost review meetings.', 'Supported internal platform users through a request queue.'],
        tools=['Git', 'Jira', 'PagerDuty', 'Grafana', 'Bash'],
        weights={"required_skills": 1.6, "relevant_experience": 1.4, "education_credential": 0.5,
                 "demonstrated_impact": 1.1, "scope_seniority": 1.1},
    ),
    Family(
        key="product_manager", label="Product Manager", sector="Technology",
        titles=["Associate Product Manager", "Product Manager", "Senior Product Manager", "Group Product Manager"],
        core_skills=["product discovery", "roadmapping", "stakeholder management", "user research", "analytics", "prioritisation"],
        adjacent_skills=["SQL", "A/B testing", "pricing strategy", "go-to-market", "OKR planning"],
        distractor_skills=["kernel debugging", "venepuncture", "forklift operation", "audio mastering"],
        credentials=["BA Business Administration", "MBA", "BSc Engineering"],
        employers=["a B2B SaaS vendor", "a consumer marketplace", "a fintech app", "an enterprise platform"],
        domains=["growth", "platform", "payments", "core user experience"],
        impact_templates=["grew monthly active users by {pct}%", "shipped {n} releases against a quarterly roadmap",
                          "increased activation rate by {pct}%"],
        evidence_verbs=['Applied {s} to shape the {d} roadmap.', 'Used {s} when defining and prioritising {d} work.', 'Ran {s} with stakeholders across {d}.'],
        duties=['Ran regular stakeholder reviews and roadmap communications.', 'Maintained product documentation and release notes.', 'Partnered with design and engineering through the delivery cycle.', 'Contributed to quarterly planning and prioritisation forums.', 'Gathered and triaged inbound customer feedback.'],
        tools=['Jira', 'Confluence', 'Figma', 'Amplitude', 'Miro'],
        weights={"required_skills": 1.3, "relevant_experience": 1.5, "education_credential": 0.7,
                 "demonstrated_impact": 1.4, "scope_seniority": 1.3},
    ),
    Family(
        key="ux_designer", label="UX Designer", sector="Design",
        titles=["Junior UX Designer", "UX Designer", "Senior UX Designer", "Design Lead"],
        core_skills=["Figma", "wireframing", "usability testing", "interaction design", "design systems", "prototyping"],
        adjacent_skills=["accessibility (WCAG)", "user interviews", "information architecture", "motion design"],
        distractor_skills=["bookkeeping", "network cabling", "phlebotomy", "customs clearance"],
        credentials=["BA Graphic Design", "BSc Human-Computer Interaction", "MA Interaction Design"],
        employers=["a design agency", "a health-tech company", "a banking group", "an education platform"],
        domains=["mobile app design", "enterprise dashboards", "e-commerce checkout", "onboarding flows"],
        impact_templates=["raised task completion in usability tests from {a}% to {b}%",
                          "cut checkout abandonment by {pct}%", "built a design system adopted by {n} product teams"],
        evidence_verbs=['Applied {s} across {d} design work.', 'Used {s} to produce and validate {d} designs.', 'Delivered {d} work grounded in {s}.'],
        duties=['Presented design work in regular critique sessions.', 'Maintained shared component libraries and design documentation.', 'Partnered with engineering colleagues through implementation and QA.', 'Contributed to discovery workshops with stakeholders.', 'Supported accessibility reviews of delivered work.'],
        tools=['Figma', 'Miro', 'Notion', 'Maze', 'Adobe CC'],
        weights={"required_skills": 1.4, "relevant_experience": 1.3, "education_credential": 0.7,
                 "demonstrated_impact": 1.2, "scope_seniority": 1.0},
    ),
    Family(
        key="registered_nurse", label="Registered Nurse", sector="Healthcare",
        titles=["Graduate Registered Nurse", "Registered Nurse", "Senior Staff Nurse", "Nurse Unit Manager"],
        core_skills=["patient assessment", "medication administration", "clinical documentation", "infection control",
                     "IV therapy", "care planning"],
        adjacent_skills=["wound care", "telemetry monitoring", "triage", "patient education", "electronic health records"],
        distractor_skills=["Kubernetes", "search engine optimisation", "CAD modelling", "algorithmic trading"],
        credentials=["BSc Nursing", "Registered Nurse licence", "Advanced Cardiac Life Support (ACLS) certification",
                     "Basic Life Support (BLS) certification"],
        employers=["a tertiary teaching hospital", "a regional medical centre", "a community health service", "a private clinic"],
        domains=["medical-surgical", "intensive care", "emergency", "paediatrics"],
        impact_templates=["reduced patient fall incidents on the ward by {pct}%",
                          "precepted {n} graduate nurses", "improved documentation compliance from {a}% to {b}%"],
        evidence_verbs=['Performed {s} as part of routine {d} care.', 'Applied {s} daily on a {d} ward.', 'Carried out {s} in line with {d} protocols.'],
        duties=['Participated in multidisciplinary handover and ward rounds.', 'Maintained accurate patient records in line with policy.', 'Supported families and carers with information and reassurance.', 'Contributed to ward audits and quality improvement activity.', 'Completed mandatory training and competency assessments annually.'],
        tools=['Epic EHR', 'Cerner', 'infusion pumps', 'vital signs monitors'],
        weights={"required_skills": 1.5, "relevant_experience": 1.3, "education_credential": 1.8,
                 "demonstrated_impact": 0.8, "scope_seniority": 0.9},
    ),
    Family(
        key="financial_analyst", label="Financial Analyst", sector="Finance",
        titles=["Junior Financial Analyst", "Financial Analyst", "Senior Financial Analyst", "Finance Manager"],
        core_skills=["financial modelling", "Excel", "variance analysis", "budgeting and forecasting",
                     "management reporting", "GAAP/IFRS"],
        adjacent_skills=["SQL", "Power BI", "SAP", "treasury operations", "cost accounting"],
        distractor_skills=["wound care", "React Native", "stage lighting", "HVAC maintenance"],
        credentials=["BSc Accounting and Finance", "ACCA", "CPA", "CFA Level II", "MSc Finance"],
        employers=["a manufacturing group", "a retail chain", "an insurance company", "a professional services firm"],
        domains=["FP&A", "commercial finance", "cost control", "financial reporting"],
        impact_templates=["shortened month-end close from {a} to {b} days", "identified ${n}k in cost savings",
                          "improved forecast accuracy by {pct}%"],
        evidence_verbs=['Applied {s} in support of {d} reporting.', 'Used {s} across the {d} cycle.', 'Produced {d} outputs using {s}.'],
        duties=['Supported the month-end and quarter-end close process.', 'Maintained reporting documentation and reconciliation records.', 'Partnered with budget holders on forecast reviews.', 'Contributed to audit preparation and evidence requests.', 'Attended finance business partnering meetings.'],
        tools=['Excel', 'SAP', 'Power BI', 'Oracle Financials', 'SQL'],
        weights={"required_skills": 1.5, "relevant_experience": 1.3, "education_credential": 1.4,
                 "demonstrated_impact": 1.0, "scope_seniority": 0.9},
    ),
    Family(
        key="marketing_manager", label="Marketing Manager", sector="Marketing",
        titles=["Marketing Coordinator", "Marketing Manager", "Senior Marketing Manager", "Head of Marketing"],
        core_skills=["campaign management", "content strategy", "marketing analytics", "SEO", "budget management",
                     "brand positioning"],
        adjacent_skills=["paid social", "marketing automation", "CRM", "email lifecycle", "PR"],
        distractor_skills=["Kubernetes", "medication administration", "structural surveying", "court filing"],
        credentials=["BA Marketing", "BA Communications", "MBA", "BSc Business"],
        employers=["a consumer goods brand", "a B2B software vendor", "a hospitality group", "an online retailer"],
        domains=["demand generation", "brand marketing", "lifecycle marketing", "product marketing"],
        impact_templates=["grew organic traffic by {pct}%", "delivered a ${n}k campaign budget under plan",
                          "improved marketing-qualified leads by {pct}%"],
        evidence_verbs=['Ran {s} in support of {d} objectives.', 'Applied {s} across {d} activity.', 'Used {s} to plan and deliver {d} work.'],
        duties=['Reported campaign performance to stakeholders on a regular cycle.', 'Maintained the content calendar and asset library.', 'Briefed and managed external agencies and freelancers.', 'Contributed to quarterly marketing planning.', 'Coordinated with sales colleagues on lead handover.'],
        tools=['HubSpot', 'Google Analytics', 'Canva', 'Mailchimp', 'Asana'],
        weights={"required_skills": 1.3, "relevant_experience": 1.4, "education_credential": 0.8,
                 "demonstrated_impact": 1.4, "scope_seniority": 1.1},
    ),
    Family(
        key="hr_recruiter", label="Talent Acquisition Specialist", sector="Human Resources",
        titles=["Recruitment Coordinator", "Talent Acquisition Specialist", "Senior Recruiter", "Talent Acquisition Lead"],
        core_skills=["candidate sourcing", "structured interviewing", "applicant tracking systems", "stakeholder management",
                     "offer negotiation", "employment compliance"],
        adjacent_skills=["employer branding", "workforce planning", "diversity sourcing", "HR analytics", "onboarding"],
        distractor_skills=["Terraform", "anaesthesia support", "welding", "actuarial pricing"],
        credentials=["BA Human Resource Management", "CIPD Level 5", "BA Psychology", "SHRM-CP"],
        employers=["a technology scale-up", "a healthcare provider", "a professional services firm", "a manufacturing group"],
        domains=["technical recruitment", "volume hiring", "executive search", "early-careers hiring"],
        impact_templates=["cut time-to-hire from {a} to {b} days", "filled {n} roles in a single year",
                          "improved offer acceptance rate by {pct}%"],
        evidence_verbs=['Applied {s} across {d} hiring.', 'Used {s} throughout the {d} process.', 'Delivered {d} hiring supported by {s}.'],
        duties=['Maintained accurate candidate records in the applicant tracking system.', 'Ran regular pipeline reviews with hiring managers.', 'Supported interview scheduling and candidate communications.', 'Contributed to recruitment process improvement work.', 'Attended careers events and networking activity.'],
        tools=['Greenhouse', 'LinkedIn Recruiter', 'Workday', 'Calendly'],
        weights={"required_skills": 1.4, "relevant_experience": 1.4, "education_credential": 0.8,
                 "demonstrated_impact": 1.1, "scope_seniority": 1.0},
    ),
    Family(
        key="paralegal", label="Paralegal", sector="Legal",
        titles=["Paralegal Assistant", "Paralegal", "Senior Paralegal", "Paralegal Team Leader"],
        core_skills=["legal research", "document drafting", "case management", "e-discovery", "court filing procedures",
                     "client correspondence"],
        adjacent_skills=["contract review", "regulatory compliance", "litigation support", "trial preparation"],
        distractor_skills=["Kubernetes", "IV therapy", "SEO auditing", "warehouse routing"],
        credentials=["LLB", "Paralegal Certificate", "BA Legal Studies", "Chartered Institute of Legal Executives (CILEx)"],
        employers=["a commercial law firm", "an in-house legal team", "a legal aid organisation", "a property practice"],
        domains=["commercial litigation", "conveyancing", "employment law", "corporate transactions"],
        impact_templates=["managed a caseload of {n} active matters", "reduced document turnaround by {pct}%",
                          "supported {n} trials to completion"],
        evidence_verbs=['Carried out {s} on {d} matters.', 'Applied {s} in support of {d} casework.', 'Used {s} across active {d} files.'],
        duties=['Maintained case files and document management records.', 'Liaised with clients, counsel, and court staff on active matters.', 'Supported fee-earners with diary and deadline management.', 'Contributed to file audits and compliance checks.', 'Attended internal matter review meetings.'],
        tools=['iManage', 'LexisNexis', 'Westlaw', 'Microsoft Word'],
        weights={"required_skills": 1.5, "relevant_experience": 1.4, "education_credential": 1.3,
                 "demonstrated_impact": 0.8, "scope_seniority": 0.9},
    ),
    Family(
        key="supply_chain", label="Supply Chain Coordinator", sector="Logistics",
        titles=["Logistics Assistant", "Supply Chain Coordinator", "Senior Supply Chain Analyst", "Supply Chain Manager"],
        core_skills=["inventory management", "demand planning", "ERP systems", "supplier management", "logistics coordination",
                     "Excel"],
        adjacent_skills=["SAP MM", "lean and continuous improvement", "customs and trade compliance", "warehouse operations",
                         "freight negotiation"],
        distractor_skills=["front-end development", "clinical documentation", "copy editing", "portfolio management"],
        credentials=["BSc Supply Chain Management", "CIPS Diploma", "APICS CPIM", "BA Business Logistics"],
        employers=["a food manufacturer", "an electronics distributor", "a pharmaceutical wholesaler", "a retail group"],
        domains=["inbound logistics", "demand planning", "supplier quality", "distribution"],
        impact_templates=["reduced stockouts by {pct}%", "cut freight cost per unit by {pct}%",
                          "improved on-time-in-full delivery from {a}% to {b}%"],
        evidence_verbs=['Applied {s} to {d} operations.', 'Used {s} across the {d} process.', 'Managed {d} activity using {s}.'],
        duties=['Ran regular supplier performance reviews.', 'Maintained inventory records and system master data.', 'Coordinated with warehouse and transport teams on daily operations.', 'Contributed to monthly S&OP meetings.', 'Supported cycle counting and stock accuracy checks.'],
        tools=['SAP', 'Excel', 'Oracle SCM', 'WMS', 'Power BI'],
        weights={"required_skills": 1.4, "relevant_experience": 1.4, "education_credential": 0.9,
                 "demonstrated_impact": 1.1, "scope_seniority": 1.0},
    ),
]

BY_KEY = {f.key: f for f in FAMILIES}

if __name__ == "__main__":
    print(f"{len(FAMILIES)} families x {len(LEVELS)} levels = {len(FAMILIES)*len(LEVELS)} jobs")
    for f in FAMILIES:
        w = f.weight_vector()
        print(f"  {f.key:18s} {f.sector:14s} core={len(f.core_skills)} "
              f"cred_w={w['education_credential']:.2f}")
