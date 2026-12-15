# Resume Matching Agent (LangGraph)

## Run
```bash
pip install -r requirements.txt
python data/generate_data.py          # only to regenerate the 100 sample resumes
python cli.py --jd job_description.txt
streamlit run app.py
pytest -q
```

No API key is needed. To use an LLM for requirement extraction, intent detection and
interview questions, install its LangChain package, set its API key, and set e.g.
`AGENT_MODEL=anthropic:claude-sonnet-5-5`. Invalid or failed replies fall back to rules.
Note that LLM mode sends JD and resume text to that provider.

## State machine
![State machine](docs/state_machine.png)

The required flow is kept; `Recommend` is added as screening round 3.

## Layout
| File | Contents |
|---|---|
| `matching_agent.py` | State, nodes, graph, feedback loop |
| `intents.py` | Message to intent and requirement changes |
| `tools/fs_tools.py` | File system tools (Milestone 1 stand-in) |
| `tools/rag_tool.py` | Resume index and `rag_search` (Milestone 2 stand-in) |
| `tools/analysis_tools.py` | `extract_requirements`, `compare_candidates`, `generate_interview_questions`, scoring |
| `tools/skills.py` | Skill vocabulary |

## Plugging in your Milestone 1 and 2 code
- **M1:** replace the bodies in `fs_tools.py`, keeping tool names and arguments.
- **M2:** replace `ResumeIndex.search` with your retriever, returning `{candidate_id: {"score": 0..1, "snippet": str}}`.

## State
`messages` (history), `requirements`, `requirement_log`, `screened`, `shortlist` (scores and
reasoning), `recommendations`, `previous_ranking`, `report`. Persisted per thread by
`InMemorySaver`, so it is lost on restart.

## Scoring
| Component | Round 1 | Round 2 |
|---|---|---|
| Must-have coverage | 60 | 45 |
| Must-haves shown in work history | - | 20 |
| Experience | 20 | 20 |
| Nice-to-have | 10 | 10 |
| Search relevance | 10 | 5 |

Candidates meeting every must-have and the experience minimum rank first, then by score.

- **Hire:** meets everything, score 75+, at least half the matched must-haves shown in work.
- **Borderline:** score 60+, at most one must-have missing, at most 1 year short. Gets suggestions.
- **No hire:** everything else.

## Conversations to try (covered by the tests)
1. `job_description.txt` → full three-round screening
2. `Find me candidates with React and 3+ years experience` → `Compare the top 3 matches side by side`
3. `Why did John rank higher than Jane?`
4. `Make Docker a must-have and raise experience to 5 years` → `Drop Redux`
5. `Show me the gaps for #3` → `Generate interview questions for #3` → `save the report` → `done`
6. `search resumes for Kubernetes` → `show resume of Jane`

## Limitations
- Offline mode only knows skills in `tools/skills.py`, and treats "React or Vue" as needing both.
- "Shown in work history" is a keyword check, not a judgement of depth.
- Sample resumes are synthetic and uniform. Test with real layouts before trusting results.
- Recommendations are decision support. A person should review them, especially rejections.
  Before real hiring use, check for bias and follow applicable data protection rules.
