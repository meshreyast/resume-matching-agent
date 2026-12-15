"""Resume-to-job matching agent built with LangGraph.

START -> parse_jd -> extract_requirements -> search_resumes (round 1)
      -> rank_candidates (round 2) -> recommend (round 3) -> generate_report
      -> human_feedback -> (follow-up node -> human_feedback | re-run | END)
"""
import re
from typing import Annotated, TypedDict

from langchain_core.messages import AIMessage, HumanMessage
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.types import Command, interrupt

from intents import classify
from tools import fs_tools
from tools.analysis_tools import (compare_candidates, evaluate, extract_requirements,
                                  generate_interview_questions, rank_key, score_candidate)
from tools.rag_tool import get_index, rag_search
from tools.skills import find_skills

SHORTLIST_SIZE = 10
TOOLS = [fs_tools.list_files, fs_tools.read_file, fs_tools.write_file, fs_tools.search_in_files,
         rag_search, extract_requirements, compare_candidates, generate_interview_questions]


class AgentState(TypedDict, total=False):
    messages: Annotated[list, add_messages]  # conversation history
    jd_text: str
    requirements: dict          # must_have, nice_to_have, min_years
    requirement_log: list       # every change made mid-conversation
    screened: list              # round 1: top 10 ids
    shortlist: list             # round 2: deep results, ranked, with reasoning
    recommendations: dict       # round 3: id -> verdict, reason, suggestions
    previous_ranking: list      # ids before the last refinement
    previous_requirements: dict
    pool_size: int
    report: str
    intent: str
    changes: dict
    reply: str


# ---------- helpers ----------
def _say(text: str) -> dict:
    return {"reply": text, "messages": [AIMessage(content=text)]}


def _last_user(state: AgentState) -> str:
    return next((m.content for m in reversed(state["messages"]) if isinstance(m, HumanMessage)), "")


def _fmt_reqs(reqs: dict) -> str:
    return (f"**Must-have:** {', '.join(reqs['must_have']) or 'none'}  \n"
            f"**Nice-to-have:** {', '.join(reqs['nice_to_have']) or 'none'}  \n"
            f"**Minimum experience:** {reqs['min_years']:g} years")


def resolve_candidates(message: str, state: AgentState) -> tuple[list[str], str]:
    """Find candidates mentioned as top N, #rank, ordinal, id or name. Returns (ids, problem)."""
    shortlist = [r["id"] for r in state.get("shortlist", [])]
    profiles, text = get_index().profiles, message.lower()
    top = re.search(r"\btop\s+(\d+|two|three|four|five)\b", text)
    if top:
        words = {"two": 2, "three": 3, "four": 4, "five": 5}
        return shortlist[:words.get(top[1]) or int(top[1])], ""

    found: list[tuple[int, str]] = []
    for m in re.finditer(r"(?:#|\b(?:rank|number|candidate)\s+#?)(\d+)\b", text):
        if 0 < int(m[1]) <= len(shortlist):
            found.append((m.start(), shortlist[int(m[1]) - 1]))
    for n, word in enumerate(["first", "second", "third", "fourth", "fifth"]):
        m = re.search(rf"\b{word}\b", text)
        if m and n < len(shortlist):
            found.append((m.start(), shortlist[n]))
    for m in re.finditer(r"\bc\d{3}\b", text):
        if m[0].upper() in profiles:
            found.append((m.start(), m[0].upper()))

    by_first: dict[str, list[str]] = {}
    for cid, p in profiles.items():
        full = re.search(rf"\b{re.escape(p['name'].lower())}\b", text)
        if full:
            found.append((full.start(), cid))
        by_first.setdefault(p["name"].split()[0].lower(), []).append(cid)
    named = {profiles[c]["name"].split()[0].lower() for _, c in found}
    for first, ids in by_first.items():
        m = re.search(rf"\b{re.escape(first)}\b", text)
        if not m or first in named:
            continue
        in_list = [c for c in ids if c in shortlist]
        pick = in_list if len(in_list) == 1 else ids
        if len(pick) > 1:
            options = ", ".join(f"{profiles[c]['name']} ({c})" for c in pick)
            return [], f"More than one candidate is called {first.title()}: {options}. Which one?"
        found.append((m.start(), pick[0]))
    return list(dict.fromkeys(cid for _, cid in sorted(found))), ""


def _strengths_gaps(r: dict, reqs: dict) -> tuple[list[str], list[str]]:
    strengths, gaps = [], []
    if r["proven"]:
        strengths.append("Demonstrated in work: " + ", ".join(r["proven"]))
    if r["nice_matched"]:
        strengths.append("Nice-to-haves: " + ", ".join(r["nice_matched"]))
    if reqs["min_years"] and not r["years_short"]:
        strengths.append(f"{r['years']:g} years experience meets the {reqs['min_years']:g}-year bar")
    if r["missing"]:
        gaps.append("Missing must-haves: " + ", ".join(r["missing"]))
    if r["claimed_only"]:
        gaps.append("Listed but not shown in work history: " + ", ".join(r["claimed_only"]))
    if r["years_short"]:
        gaps.append(f"{r['years_short']:g} years short of the minimum")
    if r["nice_missing"]:
        gaps.append("No sign of: " + ", ".join(r["nice_missing"]))
    return strengths, gaps


def _verdict(r: dict) -> str:
    proven_share = len(r["proven"]) / len(r["matched"]) if r["matched"] else 0
    if r["meets_all"] and r["score"] >= 75 and proven_share >= 0.5:
        return "Hire"
    if r["score"] >= 60 and len(r["missing"]) <= 1 and r["years_short"] <= 1:
        return "Borderline"
    return "No hire"


def _suggestions(r: dict, reqs: dict) -> list[str]:
    tips = [f"Build a small project with {s} and describe it in the resume" for s in r["missing"]]
    if r["claimed_only"]:
        tips.append(f"Add concrete outcomes showing use of {', '.join(r['claimed_only'])}")
    if r["years_short"]:
        tips.append(f"Highlight ownership or lead work to offset the {r['years_short']:g}-year shortfall")
    return tips or ["Quantify impact (load time, users, defect rate) in recent roles"]


def candidate_report(r: dict, state: AgentState) -> str:
    reqs = state["requirements"]
    strengths, gaps = _strengths_gaps(r, reqs)
    rec = state.get("recommendations", {}).get(r["id"])
    lines = [f"### {r['name']} ({r['id']}): {r['score']}/100",
             "Score breakdown: " + ", ".join(f"{k.replace('_', ' ')} {v:g}" for k, v in r["breakdown"].items())]
    if rec:
        lines.append(f"Recommendation: **{rec['verdict']}**")
    lines += ["", "**Strengths**"] + [f"- {s}" for s in strengths or ["None against current requirements"]]
    lines += ["", "**Gaps**"] + [f"- {g}" for g in gaps or ["None against current requirements"]]
    if rec and rec["verdict"] == "Borderline":
        lines += ["", "**Improvement suggestions**"] + [f"- {s}" for s in rec["suggestions"]]
    return "\n".join(lines)


def explain_difference(a: dict, b: dict) -> str:
    """Why a sits above b. Exact, because the score is a sum of components."""
    lines = [f"**{a['name']}** ({a['score']}) ranks above **{b['name']}** ({b['score']})."]
    if a["meets_all"] != b["meets_all"]:
        lines.append(f"The deciding factor: {a['name']} meets every must-have and the experience bar; "
                     f"{b['name']} does not. Those candidates are always ranked first.")
    lines += ["", f"| Component | {a['name']} | {b['name']} | Difference |", "|---|---|---|---|"]
    for key, value in a["breakdown"].items():
        lines.append(f"| {key.replace('_', ' ')} | {value:g} | {b['breakdown'][key]:g} | {value - b['breakdown'][key]:+.1f} |")
    for r in (a, b):
        detail = []
        if r["missing"]:
            detail.append("missing " + ", ".join(r["missing"]))
        if r["claimed_only"]:
            detail.append("lists without showing " + ", ".join(r["claimed_only"]))
        detail.append(f"{r['years']:g} years")
        lines.append(f"\n{r['name']}: " + "; ".join(detail) + ".")
    return "\n".join(lines)


def _effect(cid: str, old_reqs: dict, reqs: dict) -> str:
    """How the requirement change itself affected one candidate."""
    old, new = evaluate(cid, old_reqs), evaluate(cid, reqs)
    notes = []
    for key, label in [("must_have", "must-have"), ("nice_to_have", "nice-to-have")]:
        for skill in reqs[key]:
            if skill not in old_reqs[key]:
                has = skill in new["matched"] + new["nice_matched"]
                notes.append(f"{'has' if has else 'lacks'} {skill} (now {label})")
    for skill in old_reqs["must_have"] + old_reqs["nice_to_have"]:
        if skill not in reqs["must_have"] + reqs["nice_to_have"]:
            had = skill in old["matched"] + old["nice_matched"]
            notes.append(f"{skill} no longer counts ({'they had it' if had else 'they lacked it'})")
    if reqs["min_years"] != old_reqs["min_years"]:
        verdict = "short of" if new["years_short"] else "meets"
        notes.append(f"{new['years']:g} years {verdict} the new {reqs['min_years']:g}-year bar")
    notes.append(f"score {old['score']} → {new['score']}")
    return "; ".join(notes)


def explain_changes(state: AgentState) -> str:
    before = state.get("previous_ranking") or []
    if not before:
        return ""
    old_reqs, reqs = state["previous_requirements"], state["requirements"]
    profiles = get_index().profiles
    after = [r["id"] for r in state["shortlist"]]
    lines = [f"**What changed** ({state['requirement_log'][-1]}):"]
    for pos, cid in enumerate(after, 1):
        old = before.index(cid) + 1 if cid in before else None
        if old != pos:
            move = f"new at #{pos}" if old is None else f"#{old} → #{pos}"
            lines.append(f"- {profiles[cid]['name']}: {move}. {_effect(cid, old_reqs, reqs)}")
    for cid in before:
        if cid not in after:
            lines.append(f"- {profiles[cid]['name']}: left the top {SHORTLIST_SIZE}. {_effect(cid, old_reqs, reqs)}")
    if len(lines) == 1:
        lines.append(f"- The top {SHORTLIST_SIZE} order is unchanged.")
    return "\n".join(lines)


# ---------- pipeline nodes ----------
def parse_jd(state: AgentState) -> dict:
    """Accept a JD as pasted text, a workspace file path, or a natural-language query."""
    text = _last_user(state).strip()
    path = re.fullmatch(r"(?:jd:\s*)?([\w\-/ ]+\.(?:txt|md|pdf|docx))", text, re.I)
    if path:
        try:
            text = fs_tools.read_file.invoke({"path": path[1]})
        except (OSError, ValueError) as error:
            return {"jd_text": "", **_say(f"Couldn't read that file: {error}")}
    return {"jd_text": text, "requirement_log": [], "previous_ranking": []}


def extract_node(state: AgentState) -> dict:
    """Extract requirements from a new JD, or apply mid-conversation changes."""
    if state.get("intent") != "refine":
        return {"requirements": extract_requirements.invoke({"jd": state["jd_text"]}) if state["jd_text"] else
                {"must_have": [], "nice_to_have": [], "min_years": 0.0}}
    reqs = {k: (list(v) if isinstance(v, list) else v) for k, v in state["requirements"].items()}
    ch, notes = state["changes"], []
    for skill in ch["remove"]:
        for key in ("must_have", "nice_to_have"):
            if skill in reqs[key]:
                reqs[key].remove(skill)
                notes.append(f"removed {skill}")
    for new, key, other, label in [(ch["add_must"], "must_have", "nice_to_have", "must-have"),
                                   (ch["add_nice"], "nice_to_have", "must_have", "nice-to-have")]:
        for skill in new:
            if skill in reqs[other]:
                reqs[other].remove(skill)
            if skill not in reqs[key]:
                reqs[key].append(skill)
                notes.append(f"{skill} is now {label}")
    if ch["min_years"] is not None and ch["min_years"] != reqs["min_years"]:
        notes.append(f"minimum experience {reqs['min_years']:g} → {ch['min_years']:g} years")
        reqs["min_years"] = float(ch["min_years"])
    return {"requirements": reqs,
            "previous_ranking": [r["id"] for r in state.get("shortlist", [])],
            "previous_requirements": state["requirements"],
            "requirement_log": state.get("requirement_log", []) + ["; ".join(notes) or "no effective change"]}


def search_resumes(state: AgentState) -> dict:
    """Round 1: RAG relevance + keyword screen over the whole pool, keep the top 10."""
    reqs, index = state["requirements"], get_index()
    if not (reqs["must_have"] or reqs["nice_to_have"] or reqs["min_years"]):
        return {"screened": [], "pool_size": len(index.profiles)}
    hits = rag_search.invoke({"query": " ".join(reqs["must_have"] + reqs["nice_to_have"]),
                              "top_k": len(index.profiles)})
    relevance = {h["candidate_id"]: h["score"] for h in hits}
    results = [score_candidate(p, reqs, relevance.get(cid, 0.0), deep=False)
               for cid, p in index.profiles.items()]
    results = [r for r in results if r["matched"] or r["nice_matched"] or not reqs["must_have"]]
    return {"screened": [r["id"] for r in sorted(results, key=rank_key)[:SHORTLIST_SIZE]],
            "pool_size": len(index.profiles)}


def rank_candidates(state: AgentState) -> dict:
    """Round 2: evidence-based deep analysis of the screened candidates."""
    results = sorted((evaluate(cid, state["requirements"]) for cid in state["screened"]), key=rank_key)
    for r in results:
        strengths, gaps = _strengths_gaps(r, state["requirements"])
        r["reasoning"] = "; ".join(strengths[:2] + gaps[:2])
    return {"shortlist": results}


def recommend(state: AgentState) -> dict:
    """Round 3: hire / borderline / no-hire recommendation."""
    reqs = state["requirements"]
    return {"recommendations": {r["id"]: {"verdict": _verdict(r), "suggestions": _suggestions(r, reqs)}
                                for r in state["shortlist"]}}


def generate_report(state: AgentState) -> dict:
    if not state["shortlist"]:
        if not state.get("jd_text"):
            return {"report": ""}  # keep the file-read error already shown
        text = ("I couldn't find anything to match on. Paste a job description, or try: "
                "\"Find me candidates with React and 3+ years experience\".")
        return {"report": "", **_say(text)}
    reqs = state["requirements"]
    table = ["| # | Candidate | Score | Years | Verdict | Missing must-haves | Listed, not shown in work |",
             "|---|---|---|---|---|---|---|"]
    for pos, r in enumerate(state["shortlist"], 1):
        table.append(f"| {pos} | {r['name']} ({r['id']}) | {r['score']} | {r['years']:g} | "
                     f"{state['recommendations'][r['id']]['verdict']} | {', '.join(r['missing']) or '—'} | {', '.join(r['claimed_only']) or '—'} |")
    changes = explain_changes(state)
    summary = "\n\n".join(filter(None, [
        _fmt_reqs(reqs), changes,
        f"Screened {state['pool_size']} resumes → top {len(state['shortlist'])} analysed in depth.",
        "\n".join(table),
        "Ask me to compare, explain a ranking, write interview questions, or change the requirements."]))
    report = "\n\n".join(["# Match report", _fmt_reqs(reqs), "\n".join(table)]
                         + [candidate_report(r, state) for r in state["shortlist"]])
    return {"report": report, **_say(summary)}


# ---------- human feedback loop and follow-ups ----------
def human_feedback(state: AgentState) -> dict:
    """Pause the graph until the user replies, then work out what they want."""
    message = interrupt({"reply": state.get("reply", "")})
    parsed = classify(message)
    if parsed["intent"] == "refine" and not state.get("shortlist"):
        parsed["intent"] = "new_search"
    return {"messages": [HumanMessage(content=message)], "intent": parsed["intent"],
            "changes": parsed["changes"]}


def _need(state: AgentState, minimum: int, hint: str):
    """Resolve referenced candidates, or return a reply asking for them."""
    if not state.get("shortlist"):
        return [], _say("There's no shortlist yet. Start with a job description or a search.")
    ids, problem = resolve_candidates(_last_user(state), state)
    if problem or len(ids) < minimum:
        return ids, _say(problem or hint)
    return ids, None


def compare_node(state: AgentState) -> dict:
    ids, ask = _need(state, 2, "Name at least two candidates, or say \"compare the top 3\".")
    return ask or _say(compare_candidates.invoke(
        {"candidate_ids": ids[:5], "requirements": state["requirements"]}))


def explain_node(state: AgentState) -> dict:
    ids, ask = _need(state, 1, "Which candidate? Use a name, #rank or ID.")
    if ask:
        return ask
    results = [evaluate(cid, state["requirements"]) for cid in ids[:2]]
    if len(results) == 1:
        r = results[0]
        rec = {"verdict": _verdict(r), "suggestions": _suggestions(r, state["requirements"])}
        text = candidate_report(r, {**state, "recommendations": {r["id"]: rec}})
        ranked = [x["id"] for x in state["shortlist"]]
        place = f"Ranked #{ranked.index(r['id']) + 1}." if r["id"] in ranked else "Not in the current top 10."
        return _say(f"{text}\n\n{place}")
    higher, lower = sorted(results, key=rank_key)
    premise = ""
    asked_higher = re.search(r"higher|above|better|over", _last_user(state), re.I)
    if asked_higher and results[0]["id"] != higher["id"]:
        premise = f"Actually it's the other way round: {higher['name']} is ahead.\n\n"
    return _say(premise + explain_difference(higher, lower))


def questions_node(state: AgentState) -> dict:
    ids, ask = _need(state, 1, "Who are the questions for? Use a name, #rank or \"top 3\".")
    if ask:
        return ask
    blocks = []
    for cid in ids[:3]:
        qs = generate_interview_questions.invoke({"candidate_id": cid, "requirements": state["requirements"]})
        blocks.append(f"### Screening questions for {get_index().profiles[cid]['name']}\n"
                      + "\n".join(f"{i}. {q}" for i, q in enumerate(qs, 1)))
    return _say("\n\n".join(blocks))


def recommendations_node(state: AgentState) -> dict:
    if not state.get("shortlist"):
        return _say("There's no shortlist yet.")
    lines = ["**Final round recommendations** (decision support; a person makes the call)"]
    for r in state["shortlist"]:
        rec = state["recommendations"][r["id"]]
        lines.append(f"- **{rec['verdict']}**: {r['name']} ({r['score']}). {r['reasoning']}")
        if rec["verdict"] == "Borderline":
            lines += [f"  - To improve: {tip}" for tip in rec["suggestions"]]
    return _say("\n".join(lines))


def files_node(state: AgentState) -> dict:
    """Show results, or use the file system tools."""
    intent, message = state["intent"], _last_user(state)
    if intent == "show":
        return _say(state.get("report") or "No report yet.")
    if intent == "save":
        if not state.get("report"):
            return _say("No report to save yet.")
        path = fs_tools.write_file.invoke({"path": "reports/match_report.md", "content": state["report"]})
        return _say(f"Report saved to `{path}`.")
    if intent == "list_files":
        files = fs_tools.list_files.invoke({"directory": "resumes"})
        return _say(f"{len(files)} resumes. First 15:\n" + "\n".join(f"- {f}" for f in files[:15]))
    if intent == "search_files":
        after = re.split(r"\b(?:for|mention(?:s|ing)?)\b", message, maxsplit=1, flags=re.I)[-1]
        term = (find_skills(after) or [after.strip(" ?.\"'")])[0]
        hits = fs_tools.search_in_files.invoke({"keyword": term})
        return _say(f"{len(hits)} resumes mention '{term}':\n"
                    + "\n".join(f"- {h['file']}: {h['line'][:100]}" for h in hits[:10]))
    ids, problem = resolve_candidates(message, state)
    if not ids:
        return _say(problem or "Whose resume? Use a name, #rank or ID.")
    return _say("```\n" + fs_tools.read_file.invoke({"path": get_index().profiles[ids[0]]["path"]}) + "\n```")


def help_node(state: AgentState) -> dict:
    return _say("I can: find candidates, compare them, explain rankings, write interview questions, "
                "change requirements (\"make Docker a must-have\"), give hire/no-hire recommendations, "
                "show or save the report, and read resumes. Say \"done\" to finish.")


FOLLOW_UPS = {"compare": compare_node, "explain": explain_node, "questions": questions_node,
              "recommendations": recommendations_node, "files": files_node, "help": help_node}


def route_feedback(state: AgentState) -> str:
    return {"done": END, "new_search": "parse_jd", "refine": "extract_requirements",
            "compare": "compare", "explain": "explain", "questions": "questions",
            "recommend": "recommendations", "help": "help"}.get(state["intent"], "files")


def build_graph(checkpointer=None):
    g = StateGraph(AgentState)
    g.add_node("parse_jd", parse_jd)
    g.add_node("extract_requirements", extract_node)
    g.add_node("search_resumes", search_resumes)
    g.add_node("rank_candidates", rank_candidates)
    g.add_node("recommend", recommend)
    g.add_node("generate_report", generate_report)
    g.add_node("human_feedback", human_feedback)
    g.add_edge(START, "parse_jd")
    for a, b in [("parse_jd", "extract_requirements"), ("extract_requirements", "search_resumes"),
                 ("search_resumes", "rank_candidates"), ("rank_candidates", "recommend"),
                 ("recommend", "generate_report"), ("generate_report", "human_feedback")]:
        g.add_edge(a, b)
    for name, node in FOLLOW_UPS.items():
        g.add_node(name, node)
        g.add_edge(name, "human_feedback")
    g.add_conditional_edges("human_feedback", route_feedback,
                            ["parse_jd", "extract_requirements", *FOLLOW_UPS, END])
    return g.compile(checkpointer=checkpointer or InMemorySaver())


class Session:
    """Small wrapper used by the CLI, the Streamlit app and the tests."""

    def __init__(self, thread_id: str = "default"):
        self.graph = build_graph()
        self.config = {"configurable": {"thread_id": thread_id}}
        self.started = False

    def send(self, message: str) -> str:
        if not self.started or not self.state.next:
            payload = {"messages": [HumanMessage(content=message)], "intent": "new_search"}
            self.started = True
        else:
            payload = Command(resume=message)
        self.graph.invoke(payload, self.config)
        snapshot = self.state
        if not snapshot.next:
            return "Session ended. Send a new job description to start again."
        return snapshot.values.get("reply", "")

    @property
    def state(self):
        return self.graph.get_state(self.config)
