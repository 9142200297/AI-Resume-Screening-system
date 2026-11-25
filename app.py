"""
AI Resume Screening System - Streamlit user interface.

Run with:  streamlit run app.py

Files:
  app.py       -> this file (pages, navigation, charts)
  matching.py  -> TF-IDF + cosine similarity + skill matching
  style.css    -> custom styling
"""
from __future__ import annotations

import html
from collections import Counter
from datetime import datetime
from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st

from matching import DEFAULT_SKILLS, find_skills, screen_resumes

# Must be the first Streamlit command
st.set_page_config(
    page_title="AI Resume Screening System",
    page_icon="📄",
    layout="wide",
    initial_sidebar_state="expanded",
)

BASE_DIR = Path(__file__).parent
INDIGO, PURPLE, NAVY = "#4F46E5", "#7C3AED", "#1E1B4B"
BAND_ORDER = ["High", "Medium", "Low"]
BAND_COLORS = ["#16A34A", "#4F46E5", "#94A3B8"]

PAGES = [
    ("Dashboard", ":material/dashboard:"),
    ("Resume Screening", ":material/upload_file:"),
    ("Candidate Results", ":material/groups:"),
    ("Analytics", ":material/bar_chart:"),
    ("Settings", ":material/settings:"),
]

SCORE_NOTE = (
    "Scores show **text similarity** (TF-IDF + cosine similarity) between a resume and the "
    "job description. They are not a hiring probability or a judgement of a person."
)


# =====================================================================
# 1. STATE + SMALL HELPERS
# =====================================================================
def init_state():
    """Create session-state values once so data survives page navigation."""
    defaults = {
        "page": "Dashboard",
        "queued_files": {},          # {file_name: pdf_bytes}
        "uploader_key": 0,           # changing this resets the uploader widget
        "jd_text": "",
        "results": None,             # DataFrame of the latest screening
        "problems": [],              # files that could not be screened
        "history": [],               # one entry per screening run
        "total_processed": 0,
        "last_jd_skills": [],
        "skills": list(DEFAULT_SKILLS),
        "strong_threshold": 40,
        "moderate_threshold": 20,
        "anonymize": False,
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


def load_css():
    css_path = BASE_DIR / "style.css"
    try:
        st.markdown(f"<style>{css_path.read_text(encoding='utf-8')}</style>", unsafe_allow_html=True)
    except FileNotFoundError:
        st.warning("style.css was not found next to app.py, so the default look is being used.")


def go_to(page: str):
    st.session_state.page = page


def band_for(score: float) -> str:
    if score >= st.session_state.strong_threshold:
        return "High"
    if score >= st.session_state.moderate_threshold:
        return "Medium"
    return "Low"


def with_names(df: pd.DataFrame) -> pd.DataFrame:
    """Add a 'name' column: file name, or Candidate ID when anonymize is on."""
    out = df.copy()
    out["name"] = out["id"] if st.session_state.anonymize else out["file"]
    out["band"] = out["score"].apply(band_for)
    return out


def esc(value) -> str:
    return html.escape(str(value))


def chips(items, kind: str) -> str:
    return "".join(f'<span class="chip chip-{kind}">{esc(i)}</span>' for i in items)


def kpi_card(label: str, value, hint: str) -> str:
    return (f'<div class="kpi-card"><div class="kpi-label">{esc(label)}</div>'
            f'<div class="kpi-value">{esc(value)}</div><div class="kpi-hint">{esc(hint)}</div></div>')


def page_header(title: str, subtitle: str):
    st.markdown(f'<div class="page-header"><h1>{esc(title)}</h1><p>{esc(subtitle)}</p></div>',
                unsafe_allow_html=True)


def empty_state(title: str, message: str, cta_label: str | None = None, cta_page: str | None = None):
    st.markdown(f'<div class="empty-state"><div class="empty-icon">📭</div><h3>{esc(title)}</h3>'
                f'<p>{esc(message)}</p></div>', unsafe_allow_html=True)
    if cta_label and cta_page:
        st.button(cta_label, key=f"cta_{cta_page}_{title}", type="primary",
                  on_click=go_to, args=(cta_page,))


def render_problems(problems: list[dict]):
    if not problems:
        return
    lines = []
    for p in problems:
        name = p["id"] if st.session_state.anonymize else p["file"]
        lines.append(f"- **{name}**: {p['reason']}")
    st.warning(f"{len(problems)} file(s) could not be screened:\n\n" + "\n".join(lines))


# =====================================================================
# 2. CHART HELPERS (Altair)
# =====================================================================
def finish_chart(chart: alt.Chart, height: int) -> alt.Chart:
    return (chart.properties(height=height)
            .configure_view(strokeWidth=0)
            .configure_axis(labelColor="#475569", titleColor="#334155",
                            gridColor="#E2E8F0", labelFontSize=12, titleFontSize=12))


def hbar_chart(data: pd.DataFrame, category: str, value: str, value_title: str,
               color: str = INDIGO, domain: list | None = None, integer: bool = False):
    height = int(min(max(150, 34 * len(data) + 50), 520))
    axis = alt.Axis(tickMinStep=1) if integer else alt.Axis()
    scale = alt.Scale(domain=domain) if domain else alt.Undefined
    chart = alt.Chart(data).mark_bar(color=color, cornerRadiusEnd=4).encode(
        x=alt.X(f"{value}:Q", title=value_title, scale=scale, axis=axis),
        y=alt.Y(f"{category}:N", sort="-x", title=None),
        tooltip=[category, value],
    )
    st.altair_chart(finish_chart(chart, height), theme=None)


def skill_counts(series) -> pd.DataFrame:
    counter = Counter(skill for skills in series for skill in skills)
    return pd.DataFrame(counter.most_common(15), columns=["skill", "count"])


# =====================================================================
# 3. SIDEBAR
# =====================================================================
def render_sidebar():
    with st.sidebar:
        st.markdown(
            '<div class="brand"><div class="brand-logo">AI</div><div>'
            '<div class="brand-name">Resume Screening</div>'
            '<div class="brand-sub">AI-powered system</div></div></div>'
            '<div class="nav-label">MENU</div>', unsafe_allow_html=True)

        for name, icon in PAGES:
            active = st.session_state.page == name
            st.button(name, icon=icon, key=f"nav_{name}",
                      type="primary" if active else "secondary",
                      on_click=go_to, args=(name,))

        queued = len(st.session_state.queued_files)
        st.markdown(
            f'<div class="sidebar-footer"><b>{queued}</b> resume(s) queued<br>'
            'Files are processed in memory on your computer and are not saved.<br><br>'
            'Scores = text similarity, not hiring probability.</div>', unsafe_allow_html=True)


# =====================================================================
# 4. PAGES
# =====================================================================
def page_dashboard():
    st.markdown(
        '<div class="hero"><h1>Welcome to the AI Resume Screening System</h1>'
        '<p>Upload PDF resumes, paste a job description, and rank resumes by text similarity '
        'using TF-IDF and cosine similarity. Everything runs locally on your computer.</p></div>',
        unsafe_allow_html=True)

    df = st.session_state.results
    has_data = df is not None and len(df) > 0

    c1, c2, c3 = st.columns(3)
    c1.markdown(kpi_card("Total resumes processed", st.session_state.total_processed,
                         f"{len(st.session_state.history)} screening run(s) this session"),
                unsafe_allow_html=True)
    c2.markdown(kpi_card("Avg. text-similarity score",
                         f"{df['score'].mean():.1f}%" if has_data else "-",
                         "Latest screening" if has_data else "Run a screening to see this"),
                unsafe_allow_html=True)
    c3.markdown(kpi_card("Avg. matching skills",
                         f"{df['matched'].apply(len).mean():.1f}" if has_data else "-",
                         f"of {len(st.session_state.last_jd_skills)} job skills detected (latest run)"
                         if has_data else "Run a screening to see this"),
                unsafe_allow_html=True)

    if not has_data:
        empty_state("No screenings yet",
                    "Upload resumes and paste a job description to see your dashboard come to life.",
                    "Start screening", "Resume Screening")
        return

    data = with_names(df)
    left, right = st.columns([3, 2])
    with left:
        with st.container(border=True, key="card_chart"):
            st.markdown('<div class="panel-title">Text-similarity scores (top 10, latest run)</div>',
                        unsafe_allow_html=True)
            hbar_chart(data.nlargest(10, "score")[["name", "score"]], "name", "score",
                       "Text similarity (%)", domain=[0, 100])
    with right:
        with st.container(border=True, key="card_top"):
            st.markdown('<div class="panel-title">Top matches</div>', unsafe_allow_html=True)
            rows = "".join(
                f'<div class="match-row"><div class="match-top"><span class="match-name">{esc(r["name"])}</span>'
                f'<span class="match-score">{r["score"]:.1f}%</span></div>'
                f'<div class="mini-bar"><span style="width:{min(r["score"], 100):.1f}%"></span></div></div>'
                for r in data.head(5).to_dict("records"))
            st.markdown(rows, unsafe_allow_html=True)
            st.button("View all results", on_click=go_to, args=("Candidate Results",), key="dash_view_all")

    with st.container(border=True, key="card_recent"):
        st.markdown('<div class="panel-title">Recent screening runs</div>', unsafe_allow_html=True)
        history = pd.DataFrame(list(reversed(st.session_state.history))[:5])
        st.dataframe(history, hide_index=True)
    st.caption(SCORE_NOTE)


def page_screening():
    page_header("Resume Screening",
                "Upload resumes, describe the role, and run the analysis.")

    # ---- Step 1: upload -------------------------------------------------
    with st.container(border=True, key="card_upload"):
        st.markdown('<div class="panel-title">1. Upload resumes (PDF)</div>', unsafe_allow_html=True)
        uploaded = st.file_uploader(
            "Drag and drop PDF resumes here", type=["pdf"], accept_multiple_files=True,
            key=f"uploader_{st.session_state.uploader_key}")

        if uploaded:
            for f in uploaded:  # same file name replaces the older copy
                st.session_state.queued_files[f.name] = f.getvalue()
            st.session_state.uploader_key += 1  # clears the uploader widget
            st.toast(f"{len(uploaded)} file(s) added")
            st.rerun()

        queue = st.session_state.queued_files
        if queue:
            st.markdown(f'<div class="panel-title">Selected files ({len(queue)})</div>',
                        unsafe_allow_html=True)
            for name, data in list(queue.items()):
                c1, c2, c3 = st.columns([5, 1.5, 2], vertical_alignment="center")
                c1.markdown(f'<div class="file-row">📄 {esc(name)}</div>', unsafe_allow_html=True)
                c2.caption(f"{len(data) / 1024:.0f} KB")
                c3.button("Remove", icon=":material/close:", key=f"rm_{name}",
                          on_click=lambda n=name: st.session_state.queued_files.pop(n, None))
            st.button("Clear all files", key="clear_files",
                      on_click=lambda: st.session_state.queued_files.clear())
        else:
            st.caption("No files selected yet. You can upload several PDFs at once.")

    # ---- Step 2: job description ----------------------------------------
    with st.container(border=True, key="card_jd"):
        st.markdown('<div class="panel-title">2. Job description</div>', unsafe_allow_html=True)
        if "jd_input" not in st.session_state:  # restore text after navigating away
            st.session_state.jd_input = st.session_state.jd_text
        jd = st.text_area("Job description", key="jd_input", height=260,
                          label_visibility="collapsed",
                          placeholder="Paste the full job description here: responsibilities, "
                                      "required skills, tools, qualifications...")
        st.session_state.jd_text = jd
        detected = find_skills(jd, st.session_state.skills)
        st.caption(f"{len(jd.split())} words · {len(detected)} known skill(s) detected")
        if detected:
            st.markdown(chips(detected, "term"), unsafe_allow_html=True)

    # ---- Step 3: analyze ------------------------------------------------
    clicked = st.button("Analyze Resumes", type="primary", icon=":material/analytics:", key="analyze_btn")
    st.caption(SCORE_NOTE)
    if clicked:
        run_analysis()


def run_analysis():
    jd = st.session_state.jd_text.strip()
    files = st.session_state.queued_files

    # Validation
    errors = []
    if not files:
        errors.append("No resumes uploaded. Please add at least one PDF file.")
    if not jd:
        errors.append("The job description is empty. Please paste the job description.")
    if errors:
        for e in errors:
            st.error(e)
        return
    if len(jd.split()) < 15:
        st.warning("The job description is very short, so scores may be unreliable.")

    # Processing
    progress = st.progress(0.0, text="Starting...")

    def on_progress(done, total, name):
        progress.progress(done / total, text=f"Reading {name} ({done}/{total})")

    try:
        with st.spinner("Analyzing resumes..."):
            results, problems = screen_resumes(jd, dict(files), st.session_state.skills, on_progress)
    except ValueError as err:
        progress.empty()
        st.error(str(err))
        return
    except Exception as err:  # unexpected problem: show it instead of crashing
        progress.empty()
        st.error(f"Something went wrong while screening: {err}")
        return
    progress.empty()

    if not results:
        st.error("None of the uploaded files could be screened.")
        render_problems(problems)
        return

    # Save results
    df = pd.DataFrame(results)
    df.insert(0, "rank", range(1, len(df) + 1))
    df["matched_count"] = df["matched"].apply(len)
    df["missing_count"] = df["missing"].apply(len)
    jd_skills = find_skills(jd, st.session_state.skills)

    st.session_state.results = df
    st.session_state.problems = problems
    st.session_state.last_jd_skills = jd_skills
    st.session_state.total_processed += len(df)
    st.session_state.history.append({
        "Time": datetime.now().strftime("%d %b %Y, %H:%M"),
        "Resumes screened": len(df),
        "Avg similarity (%)": round(float(df["score"].mean()), 1),
        "Top similarity (%)": round(float(df["score"].max()), 1),
        "Job skills detected": len(jd_skills),
    })

    st.success(f"Screened {len(df)} resume(s) successfully.")
    render_problems(problems)
    if not jd_skills:
        st.info("No skills from your skills list were found in the job description, so skill "
                "matching is empty. You can edit the skills list in Settings.")
    st.button("View candidate results", icon=":material/groups:", on_click=go_to,
              args=("Candidate Results",), key="view_results_btn")


def page_results():
    page_header("Candidate Results", "Search, filter, sort and review screening results.")
    df = st.session_state.results
    if df is None:
        empty_state("No results yet", "Run a screening first and your candidates will appear here.",
                    "Go to Resume Screening", "Resume Screening")
        return

    data = with_names(df)
    if st.session_state.problems:
        with st.expander(f"Skipped files ({len(st.session_state.problems)})"):
            render_problems(st.session_state.problems)

    # ---- Filters --------------------------------------------------------
    with st.container(border=True, key="card_filters"):
        f1, f2, f3 = st.columns([2, 1, 1])
        query = f1.text_input("Search candidate", placeholder="Type a name or Candidate ID...")
        band = f2.selectbox("Similarity band", ["All"] + BAND_ORDER)
        min_score = f3.slider("Minimum score (%)", 0, 100, 0)
        all_matched = sorted({s for lst in data["matched"] for s in lst})
        must_have = st.multiselect("Must have these matched skills", all_matched)

    view = data
    if query.strip():
        view = view[view["name"].str.contains(query.strip(), case=False, regex=False)]
    if band != "All":
        view = view[view["band"] == band]
    view = view[view["score"] >= min_score]
    if must_have:
        view = view[view["matched"].apply(lambda m: all(s in m for s in must_have))]

    st.markdown(f"**Showing {len(view)} of {len(data)} candidates** · click a column header to sort")
    if view.empty:
        st.info("No candidates match these filters. Try clearing the search or lowering the minimum score.")
        return

    table = pd.DataFrame({
        "Rank": view["rank"],
        "Candidate": view["name"],
        "Text similarity (%)": view["score"],
        "Band": view["band"],
        "Matched skills": view["matched"].apply(lambda s: ", ".join(s) or "-"),
        "Missing skills": view["missing"].apply(lambda s: ", ".join(s) or "-"),
        "Matched #": view["matched_count"],
        "Missing #": view["missing_count"],
    })
    st.dataframe(
        table, hide_index=True,
        column_config={
            "Text similarity (%)": st.column_config.ProgressColumn(
                "Text similarity (%)", format="%.1f%%", min_value=0, max_value=100),
        })
    st.download_button("Download CSV", table.to_csv(index=False).encode("utf-8"),
                       file_name="resume_screening_results.csv", mime="text/csv",
                       icon=":material/download:")
    st.caption(SCORE_NOTE)

    # ---- Individual review ----------------------------------------------
    st.markdown("### Review a candidate")
    choice = st.selectbox("Select candidate", view["name"].tolist())
    row = view[view["name"] == choice].iloc[0]
    with st.container(border=True, key="card_review"):
        left, right = st.columns([1, 2])
        with left:
            st.markdown(f'<div class="kpi-label">Text similarity</div>'
                        f'<div class="big-score">{row["score"]:.1f}%</div>'
                        f'<span class="badge badge-{row["band"]}">{row["band"]} similarity</span>',
                        unsafe_allow_html=True)
            st.progress(min(float(row["score"]) / 100, 1.0))
            st.caption(f"Rank #{row['rank']} of {len(data)}")
        with right:
            st.markdown('<div class="panel-title">Matched skills</div>', unsafe_allow_html=True)
            st.markdown(chips(row["matched"], "ok") or "_None of the job skills were found._",
                        unsafe_allow_html=True)
            st.markdown('<div class="panel-title">Missing job-related skills</div>', unsafe_allow_html=True)
            if row["missing"]:
                st.markdown(chips(row["missing"], "miss"), unsafe_allow_html=True)
            elif st.session_state.last_jd_skills:
                st.success("No missing skills. All job skills were found.")
            else:
                st.markdown("_No known skills were detected in the job description._")
            st.markdown('<div class="panel-title">Top shared keywords</div>', unsafe_allow_html=True)
            st.markdown(chips(row["top_terms"], "term") or "_No shared keywords._",
                        unsafe_allow_html=True)


def page_analytics():
    page_header("Analytics", "Charts built from your latest screening results.")
    df = st.session_state.results
    if df is None:
        empty_state("No analytics yet",
                    "Charts appear after you screen your first batch of resumes.",
                    "Go to Resume Screening", "Resume Screening")
        return

    data = with_names(df)
    k1, k2, k3 = st.columns(3)
    k1.markdown(kpi_card("Resumes analysed", len(data), "Latest screening"), unsafe_allow_html=True)
    k2.markdown(kpi_card("Highest similarity", f"{data['score'].max():.1f}%", "Text similarity"),
                unsafe_allow_html=True)
    k3.markdown(kpi_card("Average similarity", f"{data['score'].mean():.1f}%", "Text similarity"),
                unsafe_allow_html=True)

    a, b = st.columns(2)
    with a:
        with st.container(border=True, key="card_hist"):
            st.markdown('<div class="panel-title">Score distribution</div>', unsafe_allow_html=True)
            hist = alt.Chart(data[["score"]]).mark_bar(
                color=INDIGO, cornerRadiusTopLeft=4, cornerRadiusTopRight=4).encode(
                x=alt.X("score:Q", bin=alt.Bin(step=10, extent=[0, 100]), title="Text similarity (%)"),
                y=alt.Y("count():Q", title="Resumes", axis=alt.Axis(tickMinStep=1)))
            st.altair_chart(finish_chart(hist, 280), theme=None)
    with b:
        with st.container(border=True, key="card_bands"):
            st.markdown('<div class="panel-title">Resumes by similarity band</div>', unsafe_allow_html=True)
            bands = pd.DataFrame({"band": BAND_ORDER,
                                  "count": [int((data["band"] == x).sum()) for x in BAND_ORDER]})
            chart = alt.Chart(bands).mark_bar(cornerRadiusTopLeft=4, cornerRadiusTopRight=4).encode(
                x=alt.X("band:N", sort=BAND_ORDER, title=None),
                y=alt.Y("count:Q", title="Resumes", axis=alt.Axis(tickMinStep=1)),
                color=alt.Color("band:N", scale=alt.Scale(domain=BAND_ORDER, range=BAND_COLORS), legend=None),
                tooltip=["band", "count"])
            st.altair_chart(finish_chart(chart, 280), theme=None)

    c, d = st.columns(2)
    matched_df = skill_counts(data["matched"])
    missing_df = skill_counts(data["missing"])
    with c:
        with st.container(border=True, key="card_matched"):
            st.markdown('<div class="panel-title">Most common matched skills</div>', unsafe_allow_html=True)
            if matched_df.empty:
                st.info("No job skills were matched in any resume.")
            else:
                hbar_chart(matched_df, "skill", "count", "Resumes", color="#16A34A", integer=True)
    with d:
        with st.container(border=True, key="card_missing"):
            st.markdown('<div class="panel-title">Most common missing skills</div>', unsafe_allow_html=True)
            if missing_df.empty:
                st.success("No missing skills found, or no known skills were in the job description.")
            else:
                hbar_chart(missing_df, "skill", "count", "Resumes", color=PURPLE, integer=True)
    st.caption(SCORE_NOTE)


def reset_data():
    st.session_state.results = None
    st.session_state.problems = []
    st.session_state.history = []
    st.session_state.total_processed = 0
    st.session_state.last_jd_skills = []
    st.session_state.queued_files = {}
    st.session_state.jd_text = ""
    st.session_state.pop("jd_input", None)
    st.toast("All session data cleared")


def page_settings():
    page_header("Settings", "Adjust scoring bands, privacy and the skills list.")

    with st.container(border=True, key="card_set_bands"):
        st.markdown('<div class="panel-title">Similarity bands</div>', unsafe_allow_html=True)
        st.caption("Bands only label scores for easier reading. They do not change the scores.")
        strong = st.slider("High similarity from (%)", 20, 90,
                           int(st.session_state.strong_threshold), step=5)
        moderate = st.slider("Medium similarity from (%)", 5, strong - 5,
                             min(int(st.session_state.moderate_threshold), strong - 5), step=5)
        st.session_state.strong_threshold = strong
        st.session_state.moderate_threshold = moderate

    with st.container(border=True, key="card_set_privacy"):
        st.markdown('<div class="panel-title">Privacy</div>', unsafe_allow_html=True)
        st.session_state.anonymize = st.toggle(
            "Anonymize candidates (show Candidate 01, 02... instead of file names)",
            value=st.session_state.anonymize)
        st.caption("Candidates are ranked only by text similarity. No personal details are extracted "
                   "or used, and resume text is never displayed.")

    with st.container(border=True, key="card_set_skills"):
        st.markdown('<div class="panel-title">Skills list</div>', unsafe_allow_html=True)
        st.caption("Skills found in the job description are checked against each resume. "
                   "Changes apply to the next screening.")
        with st.form("skills_form"):
            text = st.text_area("One skill per line", value="\n".join(st.session_state.skills), height=260)
            saved = st.form_submit_button("Save skills", type="primary")
        if saved:
            seen, new_skills = set(), []
            for line in text.splitlines():
                skill = line.strip()
                if skill and skill.lower() not in seen:
                    seen.add(skill.lower())
                    new_skills.append(skill)
            if new_skills:
                st.session_state.skills = new_skills
                st.success(f"Saved {len(new_skills)} skills.")
            else:
                st.error("The skills list cannot be empty.")
        st.button("Reset to default skills", key="reset_skills",
                  on_click=lambda: st.session_state.update(skills=list(DEFAULT_SKILLS)))

    with st.container(border=True, key="card_set_data"):
        st.markdown('<div class="panel-title">Session data</div>', unsafe_allow_html=True)
        st.caption("Clears uploaded files, the job description, results and history.")
        st.button("Clear all data", icon=":material/delete:", on_click=reset_data, key="clear_all")


# =====================================================================
# 5. MAIN
# =====================================================================
def main():
    init_state()
    load_css()
    render_sidebar()
    {
        "Dashboard": page_dashboard,
        "Resume Screening": page_screening,
        "Candidate Results": page_results,
        "Analytics": page_analytics,
        "Settings": page_settings,
    }[st.session_state.page]()


main()