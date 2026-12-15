"""Conversation-flow tests.  Run: pytest -q"""
import pytest

import llm
from matching_agent import Session
from tools import analysis_tools, fs_tools
from tools.rag_tool import get_index


@pytest.fixture(autouse=True)
def offline(monkeypatch):
    """Tests must be repeatable, so never call a real model."""
    monkeypatch.delenv("AGENT_MODEL", raising=False)
    llm.get_llm.cache_clear()


@pytest.fixture
def session():
    s = Session("test")
    s.send("job_description.txt")
    return s


def values(s):
    return s.state.values


def names(s):
    return [r["name"] for r in values(s)["shortlist"]]


# 1. JD -> screening -> deep analysis -> recommendation
def test_full_screening_pipeline(session):
    v = values(session)
    assert v["pool_size"] == 100 and len(v["screened"]) == 10 and len(v["shortlist"]) == 10
    assert v["requirements"]["min_years"] == 4
    assert "React" in v["requirements"]["must_have"] and "Docker" in v["requirements"]["nice_to_have"]
    assert {r["verdict"] for r in v["recommendations"].values()} <= {"Hire", "Borderline", "No hire"}
    assert session.state.next == ("human_feedback",)


# 2. Natural-language search -> side-by-side comparison
def test_search_then_compare():
    s = Session("t")
    reply = s.send("Find me candidates with React and 3+ years experience")
    assert values(s)["requirements"] == {"must_have": ["React"], "nice_to_have": [], "min_years": 3.0}
    assert all(r["years"] >= 3 and not r["missing"] for r in values(s)["shortlist"])
    table = s.send("Compare the top 3 matches side by side")
    assert all(n in table for n in names(s)[:3])


# 3. "Why did X rank higher than Y?", including a wrong premise
def test_explain_ranking(session):
    reply = session.send("Why did John rank higher than Jane?")
    assert "**John Mathews**" in reply.splitlines()[0] and "Difference" in reply
    reversed_reply = session.send("Why did Jane rank higher than John?")
    assert reversed_reply.startswith("Actually it's the other way round")


# 4. Iterative refinement re-ranks and explains the changes
def test_refinement(session):
    before = names(session)
    reply = session.send("Make Docker a must-have and raise experience to 5 years")
    reqs = values(session)["requirements"]
    assert "Docker" in reqs["must_have"] and "Docker" not in reqs["nice_to_have"]
    assert reqs["min_years"] == 5
    assert "What changed" in reply and names(session) != before
    session.send("Drop Redux")
    assert "Redux" not in values(session)["requirements"]["must_have"]
    assert len(values(session)["requirement_log"]) == 2


# 5. Borderline report -> interview questions -> save -> end
def test_borderline_questions_save_end(session):
    v = values(session)
    pos, cand = next((i, r) for i, r in enumerate(v["shortlist"], 1)
                     if v["recommendations"][r["id"]]["verdict"] == "Borderline")
    report = session.send(f"Show me the gaps for #{pos}")
    assert cand["name"] in report and "Improvement suggestions" in report
    assert "1. " in session.send(f"Generate interview questions for {cand['name']}")
    assert "saved" in session.send("save the report")
    assert cand["name"] in fs_tools.read_file.invoke({"path": "reports/match_report.md"})
    assert "Session ended" in session.send("done")
    assert not session.state.next


# 6. Ambiguity, unknown input and file system tools
def test_ambiguity_and_file_tools(session):
    firsts = [p["name"].split()[0] for p in get_index().profiles.values()]
    listed = {r["name"].split()[0] for r in values(session)["shortlist"]}
    shared = next(f for f in firsts if firsts.count(f) > 1 and f not in listed)
    assert "Which one?" in session.send(f"Tell me about {shared}")
    assert "I can:" in session.send("what's the weather")
    assert "resumes mention 'Kubernetes'" in session.send("search resumes for Kubernetes")
    assert "Skills" in session.send("show resume of Jane")
    with pytest.raises(ValueError):
        fs_tools.read_file.invoke({"path": "../../etc/passwd"})


# 7. Conversation history and a second search in the same session
def test_history_and_new_search(session):
    session.send("Compare John and Jane")
    session.send("find me python developers")
    assert values(session)["requirements"]["must_have"] == ["Python"]
    assert values(session)["requirement_log"] == []
    assert len(values(session)["messages"]) == 6


# 8. LLM path: model output is used when valid and ignored when not
def test_llm_output_and_fallback(monkeypatch):
    monkeypatch.setattr(analysis_tools, "ask_json",
                        lambda _: {"must_have": ["reactjs"], "nice_to_have": ["k8s"], "min_years": 2})
    assert analysis_tools.extract_requirements.invoke({"jd": "x"}) == {
        "must_have": ["React"], "nice_to_have": ["Kubernetes"], "min_years": 2.0}
    monkeypatch.setattr(analysis_tools, "ask_json", lambda _: {"wrong": "shape"})
    assert analysis_tools.extract_requirements.invoke({"jd": "Must have React"})["must_have"] == ["React"]
