"""
app.py - Web front end for the Bayesian Study Planner (Streamlit).

    pip install streamlit
    streamlit run app.py

Everything runs locally on your computer; the same planner code as the command
line (model.py, decide.py, dbn.py, planner.py) is used underneath.
"""

import copy
import html
import datetime as dt
import io
import os
import sys
import tempfile
import warnings
from itertools import product
from zoneinfo import ZoneInfo

warnings.filterwarnings("ignore")
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import altair as alt  # noqa: E402
import pandas as pd  # noqa: E402
import streamlit as st  # noqa: E402
import yaml  # noqa: E402

from calendar_backend import GoogleCalendarBackend, ICSBackend  # noqa: E402
from config import ConfigError, _parse_date, parse_blocked, parse_config  # noqa: E402
from decide import (ACTION_HOURS, ACTION_LABEL, ACTIONS, UTIL,  # noqa: E402
                    expected_utilities, utility_table)
from materials import concept_volumes, page_count  # noqa: E402
from model import (DAYS, P_ABILITY, P_MASTERY_HIGH, P_READINESS_GIVEN_K,  # noqa: E402
                   P_STRESS_HIGH, READINESS, STRESS, days_to_state, infer, parameter_count)
from planner import catch_up, plan_day, roll_forward  # noqa: E402
from ui_style import ACCENT, NEUTRAL, callout, chart_style, inject, page_header, serif, tag  # noqa: E402

# Colours: Notion blue for the highlighted/only series, warm grey for the rest.
BLUE, GREY = ACCENT, NEUTRAL
ACTION_TAG = {"intense": "red", "focused": "orange", "light": "blue", "rest": "green"}
NICE = {"intense": "Intense 5 h", "focused": "Focused 2.5 h", "light": "Light 1 h", "rest": "Rest day"}
ICON = {"intense": "🔥", "focused": "🎯", "light": "📖", "rest": "🌿"}

st.set_page_config(page_title="Bayesian Study Planner", page_icon="📚", layout="wide")
inject()


# ======================================================================= helpers
def load_defaults():
    for name in ("student.yaml", "student.example.yaml"):
        path = os.path.join(HERE, name)
        if os.path.exists(path):
            with open(path, encoding="utf-8") as f:
                return yaml.safe_load(f) or {}, name
    return {}, None


def pdf_pages(uploaded):
    try:
        from pypdf import PdfReader
        return len(PdfReader(io.BytesIO(uploaded.getvalue())).pages)
    except Exception:  # noqa: BLE001
        return None


def eu_chart(eu, chosen, feasible=None):
    rows = []
    for a in ACTIONS:
        note = "chosen (highest EU)" if a == chosen else ""
        if feasible is not None and not feasible[a]:
            note = "does not fit today's free time"
        rows.append({"Action": NICE[a], "EU": round(eu[a], 2), "chosen": a == chosen,
                     "Note": note, "label": "◀ chosen" if a == chosen else ""})
    df = pd.DataFrame(rows)
    base = alt.Chart(df).encode(
        y=alt.Y("Action:N", sort=None, title=None),
        x=alt.X("EU:Q", title="Score: higher = better choice (expected utility)"))
    bars = base.mark_bar(cornerRadiusEnd=4, height=20).encode(
        color=alt.condition(alt.datum.chosen, alt.value(BLUE), alt.value(GREY)),
        tooltip=["Action", alt.Tooltip("EU:Q", format=".2f"), "Note"])
    labels = base.mark_text(align="left", dx=6, fontWeight="bold").encode(text="label")
    return chart_style((bars + labels).properties(height=alt.Step(30)))


def prob_chart(probs, title):
    df = pd.DataFrame({"State": list(probs), "Probability": list(probs.values())})
    base = alt.Chart(df).encode(
        y=alt.Y("State:N", sort=None, title=None),
        x=alt.X("Probability:Q", scale=alt.Scale(domain=[0, 1]), axis=alt.Axis(format="%"),
                title=title))
    bars = base.mark_bar(cornerRadiusEnd=4, height=18, color=BLUE).encode(
        tooltip=["State", alt.Tooltip("Probability:Q", format=".0%")])
    text = base.mark_text(align="left", dx=4).encode(text=alt.Text("Probability:Q", format=".0%"))
    return chart_style((bars + text).properties(height=alt.Step(28)))


READY_LABEL = {"low": "not ready", "medium": "partly ready", "high": "ready"}
STRESS_LABEL = {"low": "calm", "high": "stressed"}


def plain(probs, labels):
    return {labels[k]: v for k, v in probs.items()}


def marginals(joint):
    pr = {r: sum(p for (rr, _), p in joint.items() if rr == r) for r in READINESS}
    ps = {s: sum(p for (_, ss), p in joint.items() if ss == s) for s in STRESS}
    return pr, ps


WHY = {
    "intense": "Studying hard now helps your exam the most, and that outweighs the extra stress.",
    "focused": "A medium session on your weakest concept gives the best balance between progress "
               "and stress.",
    "light": "You're in decent shape, so a short review keeps things fresh without adding stress.",
    "rest": "A day off is worth more right now than more studying: it lowers your stress, and "
            "there's still time to catch up.",
}


def why_sentence(dec):
    """Plain-language reason for the decision, built from the numbers."""
    name, info = max(dec.per_exam.items(), key=lambda kv: kv[1]["weight"])
    pr, ps = marginals(info["inference"]["joint_rs"])
    d = info["days_left"]
    stress_known = "Stress" in info["inference"]["evidence"]
    stress_txt = ("you said you're stressed" if stress_known and ps["high"] > 0.5 else
                  "you said you're fairly calm" if stress_known else
                  f"there's a {ps['high']:.0%} chance you're stressed")
    return (f"For <b>{html.escape(name)}</b> ({d} day{'s' if d != 1 else ''} left), there's a "
            f"<b>{pr['low']:.0%}</b> chance you're not ready yet and {stress_txt}. "
            f"{WHY[dec.action]}")


def plan_range(cfg, first, days, backend, beliefs, now, stress):
    out, b = [], copy.deepcopy(beliefs)
    for i in range(days):
        d = first + dt.timedelta(days=i)
        dec, events, free = plan_day(cfg, d, backend, beliefs=copy.deepcopy(b),
                                     now=now if d == now.date() else None, stress=stress,
                                     write=False, projected=i > 0)
        if dec is None:
            break
        out.append({"date": d, "decision": dec, "events": events, "free": free,
                    "projected": i > 0})
        b = roll_forward(cfg, b, dec.allocation, {}, d)
    return out


def ics_bytes(results, tz):
    path = os.path.join(tempfile.mkdtemp(), "study_plan.ics")
    backend = ICSBackend(path, tz)
    for r in results:
        for ev in r["events"]:
            backend.add_event(ev)
    backend.save()
    with open(path, "rb") as f:
        return f.read()


def events_table(results):
    rows = []
    for r in results:
        for ev in r["events"]:
            rows.append({
                "Day": f"{r['date']:%a %b %d}" + ("  (projected)" if r["projected"] else ""),
                "Time": "all day" if ev.get("all_day") else f"{ev['start']:%H:%M}–{ev['end']:%H:%M}",
                "Event": ev["summary"]})
    return pd.DataFrame(rows)


# ================================================================ session state
ss = st.session_state
ss.setdefault("beliefs", {})
ss.setdefault("as_of", None)
ss.setdefault("last_plan", None)
ss.setdefault("results", None)
ss.setdefault("history", [])

page_header("📚", "Bayesian Study Planner", [
    ("👤  Author", "Leyla Huseynova"),
    ("🎓  Project", "Learning analytics · Option 3, Bayesian Calendar"),
    ("🧠  Methods", tag("Bayes net", "blue") + tag("Belief propagation", "purple")
     + tag("Expected utility", "orange") + tag("Dynamic Bayes net", "green")),
    ("📅  Output", tag("Google Calendar", "gray") + tag(".ics file", "gray")),
])
callout("This planner decides <b>how much to study each day</b> before your exams: a long "
        "session, a medium one, a short review, or a rest day. It estimates how ready and how "
        "stressed you probably are, picks the option with the best balance between your grade "
        "and your stress, and puts it in your calendar.", "💡", "gray")
callout("<b>How to use it</b><br>"
        "<b>1.</b> Tell it about yourself and when you can study.&nbsp; "
        "<b>2.</b> Add your exams and rate each topic easy or hard.&nbsp; "
        "<b>3.</b> Press <b>Make my plan</b>.&nbsp; "
        "<b>4.</b> After studying, quiz yourself and do the <b>check-in</b> so tomorrow adapts.",
        "🧭", "blue")

tab_plan, tab_explore, tab_how = st.tabs(["📅 My plan", "🔬 What-if explorer", "ℹ️ How it works"])

# ================================================================== MY PLAN tab
with tab_plan:
    raw, source = load_defaults()
    top_l, top_r = st.columns(2, gap="large")

    # ------------------------------------------------------------- about you
    with top_l:
        st.subheader("Step 1 · 👤 About you")
        if source:
            st.caption(f"Pre-filled from `{source}`.")
        name = st.text_input("Name", raw.get("student", "Student"))
        c1, c2 = st.columns(2)
        abilities = ["struggling", "average", "advanced"]
        ability = c1.selectbox("How do you usually do in courses like this?", abilities,
                               help="Your usual level in similar courses. It shifts how likely "
                                    "you are to already know each topic.",
                               index=abilities.index(raw.get("ability") or "average"))
        stresses = ["unknown", "low", "high"]
        stress_in = c2.selectbox("How stressed are you right now?", stresses,
                                 index=stresses.index(raw.get("stress") or "unknown"),
                                 help="'unknown' lets the Bayes net infer it from readiness "
                                      "and days left.")
        lam = st.slider("What matters more to you? (λ)", 0.25, 3.0, float(raw.get("lambda", 1.0)),
                        0.25, help="How much the planner should protect you from stress. "
                                   "0.5 = grades first · 1 = balanced · 2 = stress first")
        st.caption("← grades first · balanced at 1 · stress first →")

    # ------------------------------------------------------ when you can study
    with top_r:
        st.subheader("Step 1 · 🕒 When you can study")
        av = raw.get("availability") or {}
        ws, we = (av.get("study_window") or "09:00-22:00").split("-")
        t1, t2 = st.columns(2)
        start_t = t1.time_input("Earliest study time", dt.time.fromisoformat(ws.strip().zfill(5)),
                                step=1800)
        end_t = t2.time_input("Latest study time", dt.time.fromisoformat(we.strip().zfill(5)),
                              step=1800, help="Can be after midnight, e.g. 01:00.")
        blocked_txt = st.text_area(
            "Times you never study (one per line)",
            "\n".join(av.get("blocked") or []),
            help="Format: <days> <HH:MM-HH:MM> <label>. Days: daily, weekdays, weekends, "
                 "Mon,Wed or Mon-Fri. Example: weekdays 13:00-16:00 Classes",
            height=100)
        b1, b2 = st.columns(2)
        max_block = b1.slider("Longest sitting (hours)", 1.0, 4.0,
                              float(av.get("max_block_hours", 2.5)), 0.5)
        brk = b2.slider("Break between sittings (min)", 5, 60, int(av.get("break_minutes", 15)), 5)
        blocked, bad = [], []
        for line in blocked_txt.splitlines():
            if line.strip():
                try:
                    parse_blocked(line.strip())
                    blocked.append(line.strip())
                except ConfigError as e:
                    bad.append(str(e))
        for e in bad:
            st.error(e)

    # ----------------------------------------------- exams: cards side by side
    st.divider()
    h1, h2 = st.columns([4, 1], vertical_alignment="bottom")
    h1.subheader("Step 2 · 📝 Your exams")
    raw_exams = raw.get("exams") or []
    n_exams = h2.number_input("Number of exams", 1, 3, max(1, min(3, len(raw_exams) or 1)))
    st.caption("Each exam has 3 topics (for example, 3 lectures). Rate each one for YOU: "
               "**easy** = you mostly get it, **hard** = you don't yet. Uploading the PDF is "
               "optional; longer material gets a bit more study time.")
    exams_in = []
    exam_cols = st.columns(int(n_exams), gap="medium")
    for k in range(int(n_exams)):
        re_ = raw_exams[k] if k < len(raw_exams) else {}
        try:
            default_date = _parse_date(re_.get("date", "+5"))
        except ConfigError:
            default_date = dt.date.today() + dt.timedelta(days=5)
        with exam_cols[k], st.container(border=True):
            n1, n2 = st.columns([3, 2])
            ename = n1.text_input("Exam name", re_.get("name", f"Exam {k + 1}"), key=f"en{k}")
            edate = n2.date_input("Exam date", default_date, key=f"ed{k}")
            concepts = []
            rcs = re_.get("concepts") or []
            for j in range(3):
                rc = rcs[j] if j < len(rcs) else {}
                st.markdown(f"**Concept {j + 1}**")
                a, b = st.columns([3, 2], vertical_alignment="bottom")
                cname = a.text_input(f"Concept {j + 1} name", rc.get("name", f"Concept {j + 1}"),
                                     key=f"cn{k}{j}", label_visibility="collapsed")
                diff = b.radio(f"Concept {j + 1} difficulty", ["easy", "hard"], horizontal=True,
                               index=["easy", "hard"].index(rc.get("difficulty", "hard")),
                               key=f"cd{k}{j}", label_visibility="collapsed")
                up = st.file_uploader(f"Concept {j + 1} PDF", type="pdf", key=f"cf{k}{j}",
                                      label_visibility="collapsed")
                concept = {"name": cname, "difficulty": diff}
                if up is not None:
                    concept["pages"] = pdf_pages(up)
                    st.caption(f"📄 {up.name}: {concept['pages']} pages")
                elif rc.get("pages"):
                    concept["pages"] = rc["pages"]
                    st.caption(f"📄 {rc['pages']} pages")
                elif rc.get("file"):
                    fpath = rc["file"] if os.path.isabs(rc["file"]) else os.path.join(HERE, rc["file"])
                    pg = page_count(fpath)
                    if pg:
                        concept["pages"] = pg
                        st.caption(f"📄 {os.path.basename(fpath)}: {pg} pages")
                concepts.append(concept)
            exams_in.append({"name": ename, "date": edate.isoformat(), "concepts": concepts})

    settings = {"student": name, "ability": ability, "stress": stress_in, "lambda": lam,
                "timezone": raw.get("timezone", "America/Vancouver"), "exams": exams_in,
                "availability": {"study_window": f"{start_t:%H:%M}-{end_t:%H:%M}",
                                 "blocked": blocked, "max_block_hours": max_block,
                                 "break_minutes": brk}}
    if st.button("💾 Save these settings to student.yaml"):
        with open(os.path.join(HERE, "student.yaml"), "w", encoding="utf-8") as f:
            yaml.safe_dump(settings, f, sort_keys=False)
        st.toast("Saved student.yaml (the command line uses it too).")

    # ------------------------------------------------------------------ results
    st.divider()
    with st.container():
        st.subheader("Step 3 · ✨ Make your plan")
        p1, p2, p3 = st.columns([2, 2, 3])
        tz = settings["timezone"]
        now = dt.datetime.now(ZoneInfo(tz)) if tz else dt.datetime.now()
        default_start = ss.get("next_start") or now.date()
        first = p1.date_input("Start date", default_start)
        n_days = p2.slider("Days to plan", 1, 7, 1,
                           help="Day 1 is the real decision; later days are projections.")
        has_creds = os.path.exists(os.path.join(HERE, "credentials.json"))
        target = p3.radio("Calendar", ["Calendar file (.ics)", "Google Calendar"],
                          index=0, horizontal=True,
                          help=None if has_creds else "Google needs credentials.json (see README).")

        go = st.button("✨ Make my plan", type="primary", width="stretch",
                       disabled=bool(bad))
        if go:
            try:
                cfg = parse_config(copy.deepcopy(settings), HERE)
            except ConfigError as e:
                st.error(str(e))
                st.stop()
            backend = ICSBackend(os.devnull, cfg["timezone"])
            if target == "Google Calendar":
                if not has_creds:
                    callout("<b>credentials.json</b> not found, so your Google Calendar isn't read. "
                            "See README → Google Calendar setup.", "⚠️", "yellow")
                else:
                    try:
                        backend = GoogleCalendarBackend(
                            cfg["timezone"], os.path.join(HERE, "credentials.json"),
                            os.path.join(HERE, "token.json"))
                    except Exception as e:  # noqa: BLE001
                        callout(f"Could not connect to Google Calendar ({html.escape(str(e))}). "
                                "Planning without it.", "⚠️", "yellow")
            beliefs, as_of, msgs, last = catch_up(cfg, copy.deepcopy(ss.beliefs), ss.as_of,
                                                  copy.deepcopy(ss.last_plan), first)
            ss.beliefs, ss.as_of, ss.last_plan = beliefs, as_of, last
            for m in msgs:
                callout(html.escape(m), "ℹ️", "blue")
            with st.spinner("Running Bayes net inference…"):
                ss.results = plan_range(cfg, first, n_days, backend, ss.beliefs,
                                        now, None)
            ss.cfg, ss.backend, ss.written = cfg, backend, False
            if ss.results:
                d0 = ss.results[0]
                ss.last_plan = {"date": d0["date"].isoformat(),
                                "allocation": d0["decision"].allocation, "checked_in": False}

        res = ss.results
        if res is None:
            callout("Fill in steps 1 and 2 above, then press <b>Make my plan</b>. Your plan, the "
                    "reasoning behind it and your calendar events will appear here.", "👆", "gray")
        if res is not None and not res:
            callout("No upcoming exams after the start date, so there is nothing to plan.",
                    "⚠️", "yellow")
        if res:
            cfg = ss.cfg
            d0 = res[0]
            dec = d0["decision"]
            st.markdown(f'<div class="np-decision">{ICON[dec.action]} '
                        f'{html.escape(ACTION_LABEL[dec.action])}</div>'
                        f'<div class="np-sub">{d0["date"]:%A, %B %d} · '
                        f'{tag(NICE[dec.action], ACTION_TAG[dec.action])} '
                        f'{d0["free"]:.1f} h of free study time</div>', unsafe_allow_html=True)
            if ss.history and ss.history[-1]["date"] + dt.timedelta(days=1) == d0["date"]:
                callout(f"Check-in for {ss.history[-1]['date']:%b %d} saved. This is the new plan "
                        "for the next day, using your quiz results (see the table at the bottom).",
                        "✅", "green")
            callout("<b>Why this plan?</b> " + why_sentence(dec), "🤔", "yellow")
            if dec.note:
                callout(html.escape(dec.note.strip()), "ℹ️", "blue")

            rc_l, rc_r = st.columns(2, gap="large")
            rc_l.markdown("**How good each option is today**")
            rc_l.altair_chart(eu_chart(dec.eu, dec.action, dec.feasible), width="stretch",
                              theme=None)
            rc_l.caption("🟦 Blue = the option it picked · ⬜ grey = the other options. Each score "
                         "weighs how much the option helps your exam against how much stress it "
                         "adds, averaged over how ready and stressed you probably are "
                         "(expected utility). The highest score that fits your free time wins.")

            with rc_r:
                for ename, info in dec.per_exam.items():
                    pr, ps = marginals(info["inference"]["joint_rs"])
                    dl = info["days_left"]
                    share = (f" · counts for {info['weight']:.0%} of today's decision"
                             if len(dec.per_exam) > 1 else "")
                    st.markdown(f"**{ename}** · {dl} day{'s' if dl != 1 else ''} left{share}")
                    c1, c2 = st.columns(2)
                    c1.altair_chart(prob_chart(plain(pr, READY_LABEL), "How ready you probably are"), width="stretch",
                                    theme=None)
                    c2.altair_chart(prob_chart(plain(ps, STRESS_LABEL), "How stressed you probably are"),
                                    width="stretch", theme=None)
                    exam = next(e for e in cfg["exams"] if e["name"] == ename)
                    vols = concept_volumes(exam)
                    mrows = [{"Topic": c["name"], "Your rating": c["difficulty"],
                              "Pages": vols[c["name"]][0],
                              "Chance you already know it": info["inference"]["mastery"][i]}
                             for i, c in enumerate(exam["concepts"], start=1)]
                    st.dataframe(pd.DataFrame(mrows), hide_index=True, width="stretch",
                                 column_config={"Chance you already know it":
                                                st.column_config.ProgressColumn(
                                                    format="percent", min_value=0.0,
                                                    max_value=1.0)})
                st.caption("Study time goes to the topics you're least likely to know yet.")

            st.markdown("#### 🗓️ Your schedule")
            if len(res) > 1:
                st.caption("Only the first day is a firm decision. Later days are a preview that "
                           "assumes you follow the plan; they're redone after each check-in.")
            if len(res) > 1:
                st.dataframe(pd.DataFrame([
                    {"Day": f"{r['date']:%a %b %d}", "Action": f"{ICON[r['decision'].action]} "
                     f"{NICE[r['decision'].action]}",
                     "Hours": ", ".join(f"{c} {h:g}h" for _, c, h in r["decision"].allocation) or "-",
                     "": "projected" if r["projected"] else "real plan"} for r in res]),
                    hide_index=True, width="stretch")
            st.dataframe(events_table(res), hide_index=True, width="stretch")

            d1, d2 = st.columns(2)
            d1.download_button("⬇️ Download calendar file (.ics)", ics_bytes(res, cfg["timezone"]),
                               file_name="study_plan.ics", mime="text/calendar",
                               width="stretch")
            if isinstance(ss.backend, GoogleCalendarBackend):
                if d2.button("📆 Add to Google Calendar", width="stretch",
                             disabled=ss.written):
                    with st.spinner("Writing to Google Calendar…"):
                        for r in res:
                            ss.backend.clear_planner_events(r["date"])
                            for ev in r["events"]:
                                ss.backend.add_event(ev)
                    ss.written = True
                    callout("Added to Google Calendar. Re-planning the same days replaces these "
                            "blocks; your own events are never touched.", "✅", "green")
            else:
                d2.caption("Choose 'Google Calendar' above (with credentials.json) "
                           "to add events directly.")

            # ------------------------------------------------------- check-in
            st.markdown("#### Step 4 · ✅ After you study: check in")
            callout("<b>Do this after your study session.</b> Test yourself on each topic you "
                    "studied (practice questions, past exam questions, or explain it without "
                    "notes). Choose <b>pass</b> if you got most of it right (about 70%+), "
                    "<b>fail</b> if not, or <b>skip</b> if you didn't test yourself. The planner "
                    "updates how well it thinks you know each topic and plans the next day: "
                    "failed topics get more time.", "📝", "gray")
            alloc = dec.allocation
            quiz = {}
            if not alloc:
                st.write("Today is a rest day, so there's nothing to quiz. Press the button to "
                         "move on to the next day.")
            for exam_name, concept, hours in alloc:
                quiz[(exam_name, concept)] = st.radio(
                    f"How did your quiz on **{concept}** go? ({hours:g} h studied)",
                    ["pass", "fail", "skip"],
                    index=2, horizontal=True, key=f"q{d0['date']}{exam_name}{concept}")
            if st.button("✅ Save check-in and plan the next day", width="stretch"):
                before = copy.deepcopy(ss.beliefs)
                if not before:  # first day: start from the day-0 Bayes net marginals
                    for ename, info in dec.per_exam.items():
                        exam = next(e for e in cfg["exams"] if e["name"] == ename)
                        before[ename] = {c["name"]: info["inference"]["mastery"][i]
                                         for i, c in enumerate(exam["concepts"], start=1)}
                ev = {k: v for k, v in quiz.items() if v != "skip"}
                after = roll_forward(cfg, copy.deepcopy(before), alloc, ev, d0["date"])
                ss.beliefs, ss.as_of = after, d0["date"] + dt.timedelta(days=1)
                ss.last_plan = {"date": d0["date"].isoformat(), "allocation": alloc,
                                "checked_in": True}
                ss.history.append({"date": d0["date"], "before": before, "after": after,
                                   "quiz": ev, "action": dec.action})
                nxt = d0["date"] + dt.timedelta(days=1)
                ss.next_start = nxt
                ss.results = plan_range(cfg, nxt, n_days, ss.backend, ss.beliefs, now, None)
                ss.written = False
                if ss.results:
                    r0 = ss.results[0]
                    ss.last_plan = {"date": r0["date"].isoformat(),
                                    "allocation": r0["decision"].allocation, "checked_in": False}
                st.rerun()

            if ss.history:
                h = ss.history[-1]
                st.markdown(f"##### What changed after your {h['date']:%b %d} check-in")
                st.caption("How likely it thinks you know each topic, before and after that day's "
                           "studying and quiz. Topics you studied go up; a failed quiz pulls them "
                           "back down; topics you didn't study slip a little.")
                rows = []
                for ename, concepts in h["after"].items():
                    for c, p in concepts.items():
                        q = h["quiz"].get((ename, c), "")
                        rows.append({"Exam": ename, "Topic": c,
                                     "Quiz": {"pass": "✅ pass", "fail": "❌ fail"}.get(q, "–"),
                                     "Before": h["before"].get(ename, {}).get(c), "After": p})
                st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch",
                             column_config={
                                 "Before": st.column_config.ProgressColumn(
                                     format="percent", min_value=0.0, max_value=1.0),
                                 "After": st.column_config.ProgressColumn(
                                     format="percent", min_value=0.0, max_value=1.0)})
            if st.button("↺ Start over (forget my check-ins)"):
                for k in ("beliefs", "as_of", "last_plan", "results", "history", "next_start"):
                    ss.pop(k, None)
                st.rerun()

# ============================================================ WHAT-IF EXPLORER
PRESETS = {
    "Struggling, exam in 3 days": dict(ab="struggling", d=["easy", "hard", "hard"], days=3, st="inferred"),
    "Average, exam in 6 days": dict(ab="average", d=["easy", "hard", "easy"], days=6, st="inferred"),
    "Advanced, exam in 10 days": dict(ab="advanced", d=["easy", "easy", "easy"], days=10, st="inferred"),
    "Advanced, exam in 3 days": dict(ab="advanced", d=["easy", "easy", "easy"], days=3, st="inferred"),
    "Stressed, exam in 10 days": dict(ab="average", d=["easy", "hard", "easy"], days=10, st="high"),
}


def apply_preset(name):
    p = PRESETS[name]
    ss.x_ab, ss.x_days, ss.x_st = p["ab"], p["days"], p["st"]
    for i, d in enumerate(p["d"]):
        ss[f"x_d{i}"] = d


with tab_explore:
    st.subheader("🔬 What-if explorer")
    st.caption("Try out different students without changing your own plan. Click a preset or "
               "change any input, and the planner's estimates and scores update instantly. "
               "Same model and utility table as the planner.")
    pc = st.columns(len(PRESETS))
    for col, name in zip(pc, PRESETS):
        col.button(name, on_click=apply_preset, args=(name,), width="stretch")
    for k, v in (("x_ab", "average"), ("x_days", 6), ("x_st", "inferred"), ("x_lam", 1.0)):
        ss.setdefault(k, v)
    for i in range(3):
        ss.setdefault(f"x_d{i}", ["easy", "hard", "easy"][i])

    cl, cr = st.columns([4, 7], gap="large")
    with cl:
        st.selectbox("Ability", ["struggling", "average", "advanced"], key="x_ab")
        diffs = [st.radio(f"Concept {i + 1} difficulty", ["easy", "hard"], horizontal=True,
                          key=f"x_d{i}") for i in range(3)]
        st.slider("Days until the exam", 1, 14, key="x_days")
        st.caption(f"DaysLeft state: **{days_to_state(ss.x_days)}** (few ≤ 3, some 4–7, many ≥ 8)")
        st.radio("Stress", ["inferred", "low", "high"], horizontal=True, key="x_st",
                 help="'inferred' = query it; low/high = enter it as evidence")
        st.slider("λ (stress weight)", 0.25, 3.0, step=0.25, key="x_lam")

    with cr:
        stress_ev = None if ss.x_st == "inferred" else ss.x_st
        r = infer(ss.x_ab, diffs, ss.x_days, stress=stress_ev)
        eu = expected_utilities(r["joint_rs"], ss.x_days, ss.x_lam)
        best = max(eu, key=eu.get)
        st.markdown(f'<div class="np-decision">{ICON[best]} {html.escape(ACTION_LABEL[best])}</div>'
                    f'<div class="np-sub">Best action · {tag(NICE[best], ACTION_TAG[best])}</div>',
                    unsafe_allow_html=True)
        st.altair_chart(eu_chart(eu, best), width="stretch", theme=None)
        pr, ps = marginals(r["joint_rs"])
        c1, c2, c3 = st.columns(3)
        c1.altair_chart(prob_chart(plain(pr, READY_LABEL), "How ready they probably are"), width="stretch", theme=None)
        c2.altair_chart(prob_chart(plain(ps, STRESS_LABEL), "How stressed they probably are"), width="stretch",
                        theme=None)
        c3.altair_chart(prob_chart({f"Concept {i}": p for i, p in r["mastery"].items()},
                                   "Chance they already know each topic"), width="stretch",
                        theme=None)
        st.caption("What the planner was told (evidence): "
                   + ", ".join(f"{k} = {v}" for k, v in r["evidence"].items()))

        st.caption("🟦 Blue = best option · ⬜ grey = other options. Scores weigh exam benefit "
                   "against stress (expected utility).")
        st.markdown("##### Same student, every combination of easy and hard topics")
        st.caption("Only the topic difficulties change from row to row; the last column is what "
                   "the planner would schedule.")
        rows = []
        for combo in product(["easy", "hard"], repeat=3):
            rr = infer(ss.x_ab, list(combo), ss.x_days, stress=stress_ev)
            e2 = expected_utilities(rr["joint_rs"], ss.x_days, ss.x_lam)
            b2 = max(e2, key=e2.get)
            rows.append({"Difficulties": " / ".join(combo),
                         "Chance not ready": marginals(rr["joint_rs"])[0]["low"],
                         **{NICE[a]: round(e2[a], 2) for a in ACTIONS},
                         "Planner picks": f"{ICON[b2]} {NICE[b2]}"})
        st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch",
                     column_config={"Chance not ready": st.column_config.ProgressColumn(
                         format="percent", min_value=0.0, max_value=1.0)})

# ================================================================ HOW IT WORKS
with tab_how:
    st.subheader("🕸️ Bayesian network (10 variables)")
    n, full = parameter_count()
    g1, g2 = st.columns([3, 2])
    g1.graphviz_chart("""
digraph {
  rankdir=TB; node [shape=box, style="rounded,filled", fontname="Helvetica", fontsize=11];
  Ability [fillcolor="#dbeafe"]; Difficulty_1 [fillcolor="#dbeafe"]; Difficulty_2 [fillcolor="#dbeafe"];
  Difficulty_3 [fillcolor="#dbeafe"]; DaysLeft [fillcolor="#dbeafe"];
  Mastery_1 [fillcolor="#f3f4f6"]; Mastery_2 [fillcolor="#f3f4f6"]; Mastery_3 [fillcolor="#f3f4f6"];
  Readiness [fillcolor="#fde68a"]; Stress [fillcolor="#fde68a"];
  Ability -> Mastery_1; Ability -> Mastery_2; Ability -> Mastery_3;
  Difficulty_1 -> Mastery_1; Difficulty_2 -> Mastery_2; Difficulty_3 -> Mastery_3;
  Mastery_1 -> Readiness; Mastery_2 -> Readiness; Mastery_3 -> Readiness;
  Readiness -> Stress; DaysLeft -> Stress;
}""")
    g2.markdown(f"""
- 🟦 **Evidence:** Ability, Difficulty 1–3, DaysLeft (and Stress if you report it)
- ⬜ **Hidden:** Mastery 1–3
- 🟨 **Query variables:** Readiness, Stress
- **Inference task:** belief update, Pr(Readiness, Stress | e). Prediction, because evidence is upstream.
- **Algorithm:** pgmpy `BeliefPropagation` (junction tree)
- **Size:** {n} CPT entries vs. {full} for the full joint
""")

    st.subheader("🎲 Conditional probability tables")
    t1, t2, t3 = st.columns(3)
    t1.markdown("**Pr(Mastery = high | Difficulty, Ability)**")
    t1.dataframe(pd.DataFrame({ab: {d: P_MASTERY_HIGH[(d, ab)] for d in ["easy", "hard"]}
                               for ab in ["struggling", "average", "advanced"]}),
                 width="stretch")
    t2.markdown("**Pr(Readiness | k concepts mastered)**")
    t2.dataframe(pd.DataFrame(P_READINESS_GIVEN_K).T.rename_axis("k"), width="stretch")
    t3.markdown("**Pr(Stress = high | Readiness, DaysLeft)**")
    t3.dataframe(pd.DataFrame({d: {r: P_STRESS_HIGH[(r, d)] for r in READINESS} for d in DAYS}),
                 width="stretch")
    st.caption(f"Prior on Ability (only used if not given): {P_ABILITY}. Difficulty and DaysLeft "
               "priors are uniform; they are always observed.")

    st.subheader("⚖️ Utility function (utility.csv)")
    st.latex(r"U(r,s,a) = \text{urgency}(\text{DaysLeft})\cdot \text{Gain}(r,a)\;-\;"
             r"\lambda\cdot\text{StressCost}(s,a)")
    st.latex(r"EU(a) = \sum_{r,s} \Pr(\text{Readiness}=r,\text{Stress}=s \mid e)\; U(r,s,a)")
    rows = [{"Component": comp, "State": state, "Action": action,
             "Value": (UTIL["gain"].get((state, action)) if comp == "gain" else
                       UTIL["cost"].get((state, action)) if comp == "stress_cost" else
                       UTIL["urgency"].get(state)),
             "Reason": reason}
            for (comp, state, action), reason in UTIL["reasons"].items()]
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch", height=300)
    ds = st.radio("Full U table for DaysLeft =", DAYS, horizontal=True, index=0)
    ut = utility_table(ds)
    st.dataframe(pd.DataFrame([{"Readiness": r, "Stress": s,
                                **{NICE[a]: round(ut[(r, s, a)], 2) for a in ACTIONS}}
                               for r in READINESS for s in STRESS]),
                 hide_index=True, width="stretch")

    st.subheader("🔁 Day-to-day updates (dynamic Bayes net)")
    serif("<p>Each concept has a 2-stage DBN: <b>Mastery_prev → Mastery_now → Quiz</b>, with "
          "Study hours and Difficulty as parents of Mastery_now. After each check-in, the "
          "updated marginal Pr(Mastery_now) is entered as the next day's prior "
          "(the roll-up procedure from the DBN lecture).</p>")
