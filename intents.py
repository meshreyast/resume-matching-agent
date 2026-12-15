"""Turn a chat message into an intent: rules by default, LLM when configured."""
import re

from llm import ask_json
from tools.skills import canonical, find_skills

INTENTS = ["new_search", "refine", "compare", "explain", "questions", "recommend",
           "show", "read_resume", "list_files", "search_files", "save", "done", "help"]

REMOVE = r"\b(drop|remove|ignore|forget|no longer|don'?t (?:need|require)|not (?:needed|required|necessary))\b"
NICE = r"\b(nice[- ]to[- ]have|optional|preferred|bonus|a plus|good to have)\b"
YEARS = r"(\d+(?:\.\d+)?)\s*\+?\s*(?:years?|yrs?)"
VERB = r"(?:drop|remove|ignore|add|require|make|raise|lower|increase|reduce)"


def parse_changes(message: str) -> dict:
    changes = {"add_must": [], "add_nice": [], "remove": [], "min_years": None}
    for clause in re.split(rf";|,?\s+(?:and|but|then)\s+(?={VERB}\b)|,\s*(?={VERB}\b)", message, flags=re.I):
        skills = find_skills(clause)
        if re.search(REMOVE, clause, re.I):
            changes["remove"] += skills
            if re.search(r"experience|years", clause, re.I):
                changes["min_years"] = 0.0
            continue
        years = re.search(YEARS, clause, re.I) or re.search(
            r"(?:experience|years|minimum)\D{0,20}?\bto\s+(\d+(?:\.\d+)?)", clause, re.I)
        if years:
            changes["min_years"] = float(years.group(1))
        changes["add_nice" if re.search(NICE, clause, re.I) else "add_must"] += skills
    return changes


def _llm_intent(message: str) -> dict | None:
    data = ask_json(
        f"Classify this recruiter message. Intents: {INTENTS}. Reply with JSON only: "
        '{"intent": str, "add_must": [], "add_nice": [], "remove": [], "min_years": number|null}. '
        "The last four apply only to intent 'refine'.\nMessage: " + message)
    if not isinstance(data, dict) or data.get("intent") not in INTENTS:
        return None
    changes = {k: [canonical(s) for s in data.get(k) or []] for k in ("add_must", "add_nice", "remove")}
    changes["min_years"] = data.get("min_years")
    return {"intent": data["intent"], "changes": changes}


def classify(message: str) -> dict:
    text = message.strip()
    pasted_jd = len(text.split()) > 30 and re.search(r"must[- ]have|requirements|we are hiring|responsibilities", text, re.I)
    if pasted_jd or re.fullmatch(r"(?:jd:\s*)?[\w\-/ ]+\.(?:txt|md|pdf|docx)", text, re.I):
        return {"intent": "new_search", "changes": parse_changes("")}
    return _llm_intent(message) or {"intent": _rule_intent(message), "changes": parse_changes(message)}


def _rule_intent(message: str) -> str:
    text = message.lower().strip()
    has = lambda pattern: re.search(pattern, text) is not None
    experience_edit = has(r"(experience|minimum)\D{0,20}\bto\s+\d") or has(rf"{REMOVE}.*\b(experience|years)\b")
    criteria = bool(find_skills(message)) or has(YEARS) or experience_edit
    follow_on = has(r"\b(also|as well|too|of these|of them|those who)\b")

    if has(r"^(done|exit|quit|bye|end|stop|that'?s all|thanks,? (that'?s )?(all|done))\W*$"):
        return "done"
    if has(r"\b(save|export|download)\b"):
        return "save"
    if has(r"interview|screening question|questions? (for|to ask)"):
        return "questions"
    if has(r"\bcompare|\bversus\b|\bvs\b|side by side|head.to.head"):
        return "compare"
    if has(r"^why\b|\brank(?:ed)? (higher|lower|above|below)|strengths?|gaps?\b|improv|tell me about|explain|details? (on|for|about)|report (on|for)"):
        return "explain"
    if has(r"(show|read|open|view|print)\b.*\b(resume|cv)\b|\b(resume|cv) (of|for)\b"):
        return "read_resume"
    if has(r"\b(list|show)( all)?( the)? (files|resumes)\b"):
        return "list_files"
    if has(r"(search|grep|look) (the )?(files|resumes) for\b|which (files|resumes) mention"):
        return "search_files"
    if criteria and not follow_on and has(r"^(please )?(find|search|look(ing)? for|i need|we need|get me|show me)\b.*(candidate|developer|engineer|people|someone|profile)"):
        return "new_search"
    if has(r"recommend|who should (we|i) (hire|pick)|hire.?/?.?no.?hire|final (round|verdict)"):
        return "recommend"
    if criteria and has(rf"{REMOVE}|{NICE}|\b(only|know|knows)\b|\b(add|also|require[sd]?|must|need|make|raise|lower|increase|reduce|at least|minimum|instead|now)\b|{YEARS}"):
        return "refine"
    if has(r"shortlist|ranking|top \d+|show (the )?(results|candidates)|full report"):
        return "show"
    return "help"
