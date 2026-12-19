"""Employee–Job Matching & Skill Gap Analyzer — Streamlit UI (dark theme). Run:  streamlit run app.py"""
import html
import pandas as pd
import streamlit as st
from rdflib import RDF
from krr.kb import EX, get_kb
from krr.reasoner import KRR, QUERIES, RULES, PFX
from krr.extractor import Extractor
from krr import evaluate
from tests.test_cases import run_all

st.set_page_config(page_title="Job Match & Skill Gap Analyzer · KRR", page_icon="🧠", layout="wide")

DARK_CSS = """
<style>
:root{--bg:#0b0f1a;--card:#141b2d;--line:#26305a;--text:#e6e9f2;--muted:#9aa4bf;--acc:#7c5cff;--acc2:#22d3ee}
.stApp{background:radial-gradient(1100px 520px at 8% -8%,#1b2250 0%,transparent 60%),radial-gradient(900px 480px at 100% 0%,#0f3b4d 0%,transparent 55%),var(--bg);color:var(--text)}
[data-testid="stSidebar"]{background:#0f1424;border-right:1px solid var(--line)}
h1,h2,h3,h4,label,p,span,li{color:var(--text)}
.hero{background:linear-gradient(120deg,#1a2150 0%,#10304a 100%);border:1px solid var(--line);border-radius:18px;padding:22px 26px;margin-bottom:14px}
.hero h1{margin:0;font-size:1.9rem;background:linear-gradient(90deg,#a99bff,#22d3ee);-webkit-background-clip:text;-webkit-text-fill-color:transparent}
.hero p{margin:6px 0 0;color:var(--muted)}
.card{background:var(--card);border:1px solid var(--line);border-radius:14px;padding:14px 16px;margin-bottom:10px}
.chip{display:inline-block;padding:3px 11px;margin:3px 3px 3px 0;border-radius:999px;font-size:.8rem;border:1px solid #33407a;background:#1a2340;color:#cdd5f5}
.chip.ok{border-color:#1f7a5c;background:#0e2a24;color:#6ee7b7}
.chip.bad{border-color:#8a2f3c;background:#2c1119;color:#fca5a5}
.chip.imp{border-color:#2d5fb0;background:#0f213f;color:#93c5fd}
.chip.warn{border-color:#8a6a1f;background:#2a2210;color:#fcd34d}
div[data-testid="stMetric"]{background:var(--card);border:1px solid var(--line);border-radius:12px;padding:10px 14px}
div[data-testid="stMetricLabel"] p{color:var(--muted)}
.stTabs [data-baseweb="tab-list"]{gap:6px}
.stTabs [data-baseweb="tab"]{background:#121a2e;border:1px solid var(--line);border-radius:10px 10px 0 0;padding:8px 16px;color:var(--muted)}
.stTabs [aria-selected="true"]{background:#1d2650;color:#fff}
.stButton>button{background:linear-gradient(90deg,#7c5cff,#22d3ee);color:#0b0f1a;font-weight:700;border:0;border-radius:10px;padding:.5rem 1.2rem}
.stButton>button:hover{filter:brightness(1.12);color:#0b0f1a}
textarea,input,[data-baseweb="select"]>div{background:#0f1424!important;color:#e6e9f2!important;border-color:var(--line)!important}
.step{border-left:3px solid var(--acc2);padding:4px 12px;margin:6px 0;background:#101830;border-radius:0 8px 8px 0}
.trace{font-family:ui-monospace,Menlo,Consolas,monospace;font-size:.82rem;color:#cbd5f5}
</style>"""
st.markdown(DARK_CSS, unsafe_allow_html=True)
st.markdown('<div class="hero"><h1>🧠 Employee–Job Matching & Skill Gap Analyzer</h1>'
            '<p>Knowledge Representation &amp; Reasoning · RDF/OWL knowledge graph · SPARQL + OWL-RL inference · LLM-based extraction</p></div>',
            unsafe_allow_html=True)

SAMPLE_CV = ("Sana Iqbal — Bachelor's in Computer Science. 2 years of experience in applied data science. "
             "Skills: Python, sklearn, Pandas, SQL and statistics. I have not worked with Docker.")
SAMPLE_JD = ("Deployment-focused engineer role. At least 2 years of experience and a Bachelor's degree. "
             "Requirements: Python, deep learning, Docker and Git. Preferred: Kubernetes, AWS and TensorFlow.")


@st.cache_resource(show_spinner="Building knowledge graph and running OWL-RL reasoner …")
def get_base():
    return KRR()


BASE = get_base()


def chips(items, cls=""):
    return "".join(f'<span class="chip {cls}">{html.escape(str(i))}</span>' for i in items) or '<span class="chip">—</span>'


# ------------------------------------------------------------------ sidebar
with st.sidebar:
    st.header("⚙️ Extraction engine")
    prov_label = st.selectbox("LLM / extractor", ["Lexicon (offline baseline)", "Claude (Anthropic API)", "Gemini (Google API)"])
    provider = {"Lexicon (offline baseline)": "lexicon", "Claude (Anthropic API)": "claude", "Gemini (Google API)": "gemini"}[prov_label]
    api_key = st.text_input("API key", type="password", help="Not stored. Leave empty for the offline lexicon.") if provider != "lexicon" else None
    model = st.text_input("Model (optional)", placeholder="claude-haiku-5-5 / gemini-2.0-flash") if provider != "lexicon" else None
    st.caption("LLM output is always grounded: every skill is normalised against the ontology vocabulary (rule R7); unknown terms are reported, never silently added.")
    st.divider()
    st.metric("Skills in ontology", len(BASE.skill_labels()))
    st.metric("Jobs / Candidates", f"{len(BASE.jobs())} / {len(BASE.candidates())}")

tabs = st.tabs(["🎯 Match & Skill Gap", "🕸️ Knowledge Base", "📜 Rules & Queries", "📊 Evaluation & Tests"])

# ------------------------------------------------------------------ TAB 1
with tabs[0]:
    c1, c2 = st.columns(2)
    with c1:
        st.subheader("1 · Candidate")
        src = st.radio("Source", ["Use KB candidate", "Paste CV text"], horizontal=True)
        if src == "Use KB candidate":
            cand_name = st.selectbox("Candidate", [n for _, n in BASE.candidates()], key="t1_cand")
            cv_text = ""
        else:
            cand_name = None
            cv_text = st.text_area("CV text", SAMPLE_CV, height=170)
    with c2:
        st.subheader("2 · Job (optional custom description)")
        use_jd = st.checkbox("Also analyse a pasted job description", value=False)
        jd_text = st.text_area("Job description", SAMPLE_JD, height=170) if use_jd else ""
        st.caption("All 8 jobs in the knowledge base are always evaluated.")

    if st.button("🚀 Analyze match & skill gap"):
        krr = BASE.clone()
        ext = Extractor(krr, provider, api_key, model or None)
        res = dict(notes=[], cv=None, jd=None)
        if src == "Use KB candidate":
            cand = krr.cand_uri(cand_name)
        elif not cv_text.strip():
            st.error("The CV text is empty — please paste a CV or choose a KB candidate.")
            st.stop()
        else:
            res["cv"] = ext.extract_cv(cv_text)
            cand = krr.add_candidate("Pasted CV", res["cv"]["skills"], res["cv"]["years"], res["cv"]["education"])
        if use_jd and jd_text.strip():
            res["jd"] = ext.extract_jd(jd_text)
            if not res["jd"]["mandatory"]:
                res["notes"].append("No known skills were found in the job description; custom job skipped.")
            else:
                krr.add_job("★ Custom JD", res["jd"]["mandatory"], res["jd"]["optional"], res["jd"]["min_years"] or 0, res["jd"]["education"])
        direct, implied = krr.effective_skills(cand)
        res.update(name=krr.label(cand), direct=direct, implied=implied, issues=krr.consistency_issues(cand), ranking=krr.rank_jobs(cand),
                   years=krr.g.value(cand, EX.yearsExperience))
        st.session_state["res"] = res

    res = st.session_state.get("res")
    if res:
        st.divider()
        for n in res["notes"]: st.warning(n)
        for part, title in (("cv", "CV"), ("jd", "job description")):
            if res[part]:
                x = res[part]
                if x.get("warning"): st.warning(x["warning"])
                st.markdown(f'<div class="card"><b>Extracted from {title}</b> · engine: <code>{x["provider"]}</code><br>'
                            + (f'Mandatory: {chips(x["mandatory"], "ok")}<br>Optional: {chips(x["optional"])}<br>' if part == "jd" else f'Skills: {chips(x["skills"], "ok")}<br>')
                            + (f'Unknown (not in ontology): {chips(x["unknown"], "warn")}<br>' if x["unknown"] else "")
                            + f'Years: <b>{x.get("years", x.get("min_years"))}</b> · Education: <b>{x["education"]}</b></div>', unsafe_allow_html=True)
        st.markdown(f'<div class="card"><b>Profile: {html.escape(res["name"])}</b><br>Stated skills: {chips(res["direct"], "ok")}<br>'
                    f'Implied by taxonomy (R2): {chips(res["implied"], "imp")}</div>', unsafe_allow_html=True)
        for i in res["issues"]:
            st.warning(f"⚠️ Inconsistent claim (R6): **{i['claimed_skill']}** is claimed but its prerequisite **{i['missing_prerequisite']}** is not in the profile.")
        rk = res["ranking"]
        df = pd.DataFrame([dict(Job=a["title"], Status=a["status"], Score=a["score"], Eligible="✅" if a["eligible"] else "❌",
                                **{"Missing mandatory": ", ".join(a["missing_mandatory"]) or "—"},
                                Experience="OK" if a["experience"]["ok"] else f"need {a['experience']['required']} yr",
                                Education="OK" if a["education"]["ok"] else f"need {a['education']['required']}") for a in rk])
        st.subheader("Ranked job matches")
        m1, m2, m3 = st.columns(3)
        m1.metric("Eligible jobs", sum(a["eligible"] for a in rk))
        m2.metric("Best match", rk[0]["title"])
        m3.metric("Best score", rk[0]["score"])
        st.dataframe(df, hide_index=True)
        st.bar_chart(df.set_index("Job")["Score"], color="#7c5cff")
        st.subheader("Skill-gap detail")
        pick = st.selectbox("Job", [a["title"] for a in rk], key="t1_job")
        a = next(x for x in rk if x["title"] == pick)
        d1, d2 = st.columns(2)
        with d1:
            st.markdown("**Satisfied requirements**")
            st.markdown(f'<div class="card">{chips([s["skill"] + (" (opt)" if s["kind"] == "optional" else "") for s in a["satisfied"]], "ok")}</div>', unsafe_allow_html=True)
            st.markdown("**Missing**")
            st.markdown(f'<div class="card">Mandatory: {chips(a["missing_mandatory"], "bad")}<br>Optional: {chips(a["missing_optional"], "warn")}</div>', unsafe_allow_html=True)
            for w in a["warnings"]: st.info(w)
        with d2:
            st.markdown("**📚 Learning path (R5)**")
            if a["learning_path"]:
                for i, p in enumerate(a["learning_path"], 1):
                    st.markdown(f'<div class="step"><b>{i}. {html.escape(p["skill"])}</b> <span style="color:#9aa4bf">— {html.escape(p["reason"])}</span></div>', unsafe_allow_html=True)
            else:
                st.success("No mandatory skill gap.")
        with st.expander("🔎 Reasoning trace (which rule fired)"):
            st.markdown('<div class="trace">' + "<br>".join(html.escape(l) for l in a["explanation"]) + "</div>", unsafe_allow_html=True)

# ------------------------------------------------------------------ TAB 2
with tabs[1]:
    asserted, _ = get_kb()
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Asserted triples", len(asserted)); k2.metric("After OWL-RL", len(BASE.g))
    k3.metric("Inferred", len(BASE.g) - len(asserted)); k4.metric("Skills", len(BASE.skill_labels()))
    st.subheader("Skill taxonomy")
    rows = []
    for s in BASE._of_type(EX.Skill):
        rows.append(dict(Skill=BASE.label(s), Type=next((BASE.label(t) if (t, None, None) in asserted else str(t).split("#")[-1]
                    for t in asserted.objects(s, RDF.type)), ""),
                    **{"subSkillOf (direct)": ", ".join(BASE.label(o) for o in asserted.objects(s, EX.subSkillOf)),
                       "Prerequisites": ", ".join(BASE.label(o) for o in asserted.objects(s, EX.requiresPrerequisite))}))
    st.dataframe(pd.DataFrame(rows), hide_index=True)
    st.subheader("Jobs and requirements")
    jr = [dict(Job=t, **{"Min yrs": BASE.job_meta(u)["min_exp"], "Min education": BASE.job_meta(u)["min_edu"],
          "Mandatory": ", ".join(sorted(BASE.label(o) for o in asserted.objects(u, EX.requiresMandatory))),
          "Optional": ", ".join(sorted(BASE.label(o) for o in asserted.objects(u, EX.requiresOptional)))}) for u, t in BASE.jobs()]
    st.dataframe(pd.DataFrame(jr), hide_index=True)
    st.subheader("SPARQL console")
    st.caption("Runs against the inferred graph. Prefixes ex:, rdfs:, rdf:, skos: are pre-defined.")
    preset = st.selectbox("Preset", ["(custom)"] + [f"{k}: {v['title']}" for k, v in QUERIES.items() if not v["params"]])
    default = "SELECT ?s ?o WHERE { ?s ex:subSkillOf ?o } LIMIT 10" if preset == "(custom)" else QUERIES[preset.split(":")[0]]["sparql"]
    q = st.text_area("SPARQL", default, height=160, key=f"sparql_{preset}")
    if st.button("▶ Run SPARQL"):
        try:
            r = BASE.g.query(PFX + q)
            st.dataframe(pd.DataFrame([[str(x).split("#")[-1] for x in row] for row in r], columns=[str(v) for v in r.vars]), hide_index=True)
        except Exception as e:
            st.error(f"Query error: {e}")

# ------------------------------------------------------------------ TAB 3
with tabs[2]:
    st.subheader("Inference rules")
    st.dataframe(pd.DataFrame(RULES, columns=["ID", "Rule", "Logic"]), hide_index=True)
    st.subheader("Live demonstration queries")
    cands, jobs, skills = [n for _, n in BASE.candidates()], [n for _, n in BASE.jobs()], sorted(BASE.skill_labels())
    pc, pj, ps = st.columns(3)
    sc, sj, ss = pc.selectbox("Candidate", cands, key="t3_c"), pj.selectbox("Job", jobs, key="t3_j"), ps.selectbox("Skill", skills, index=skills.index("Deep Learning"), key="t3_s")
    for key, spec in QUERIES.items():
        with st.expander(f"{key} · {spec['title']}"):
            st.code(spec["sparql"], language="sparql")
            vals = dict(CAND=sc, JOB=sj, SKILL=ss)
            out = BASE.run(key, **{p: vals[p] for p in spec["params"]})
            st.dataframe(pd.DataFrame(out), hide_index=True) if out else st.info("No results (empty set).")

# ------------------------------------------------------------------ TAB 4
with tabs[3]:
    st.subheader("Evaluation (gold labels in data/gold.json)")
    st.caption("Uses the engine selected in the sidebar. Extraction F1 on clean CVs/JDs + harder free-text CVs; matching and missing-skill accuracy are measured both on KB facts (reasoner only) and end-to-end (extraction → reasoning).")
    if st.button("▶ Run evaluation"):
        with st.spinner("Evaluating …"):
            st.session_state["ev"] = evaluate.run_eval(provider, api_key, model or None)
    ev = st.session_state.get("ev")
    if ev:
        for w in ev["warnings"]: st.warning(w)
        e = ev["extraction"]
        a1, a2, a3, a4 = st.columns(4)
        a1.metric("CV extraction F1", e["cv_skills"]["f1"]); a2.metric("Hard CV F1", e["cv_skills_hard"]["f1"])
        a3.metric("JD mandatory F1", e["jd_mandatory"]["f1"]); a4.metric("JD optional F1", e["jd_optional"]["f1"])
        b1, b2, b3, b4 = st.columns(4)
        b1.metric("Matching acc. (KB)", ev["matching"]["reasoner_accuracy"]); b2.metric("Matching acc. (end-to-end)", ev["matching"]["end_to_end_accuracy"])
        b3.metric("Missing-skill acc. (KB)", ev["missing_skill"]["reasoner_accuracy"]); b4.metric("Missing-skill acc. (end-to-end)", ev["missing_skill"]["end_to_end_accuracy"])
        st.markdown("**Hard free-text CVs**")
        st.dataframe(pd.DataFrame(ev["details"]["cv_hard"]).drop(columns=["text"]), hide_index=True)
        st.markdown("**Missing-skill cases**")
        st.dataframe(pd.DataFrame(ev["details"]["missing"]), hide_index=True)
    st.divider()
    st.subheader("Test suite")
    if st.button("▶ Run test suite"):
        t = pd.DataFrame(run_all())
        t["passed"] = t["passed"].map({True: "✅ PASS", False: "❌ FAIL"})
        st.metric("Passed", f"{(t['passed'] == '✅ PASS').sum()} / {len(t)}")
        st.dataframe(t, hide_index=True)
