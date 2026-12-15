"""Skill vocabulary and matching, shared by the RAG index and analysis tools."""
import re

# canonical name -> alternative spellings (matched case-insensitively, whole word)
SKILLS = {
    "React": ["react", "react.js", "reactjs"],
    "React Native": ["react native"],
    "TypeScript": ["typescript"],
    "JavaScript": ["javascript", "es6"],
    "Angular": ["angular"],
    "Vue": ["vue", "vue.js", "vuejs"],
    "Next.js": ["next.js", "nextjs"],
    "Redux": ["redux", "redux toolkit"],
    "Zustand": ["zustand"],
    "TanStack Query": ["tanstack query", "react query"],
    "Tailwind CSS": ["tailwind", "tailwind css"],
    "MUI": ["mui", "material ui", "material-ui"],
    "HTML": ["html", "html5"],
    "CSS": ["css3", "css", "scss", "sass"],
    "Jest": ["jest", "react testing library"],
    "Cypress": ["cypress"],
    "Playwright": ["playwright"],
    "GraphQL": ["graphql"],
    "REST APIs": ["rest api", "rest apis", "restful"],
    "Node.js": ["node.js", "nodejs", "node"],
    "Java": ["java"],
    "Spring Boot": ["spring boot", "springboot"],
    "Python": ["python"],
    "Django": ["django"],
    "SQL": ["sql", "mysql", "postgresql", "postgres"],
    "MongoDB": ["mongodb"],
    "Docker": ["docker"],
    "Kubernetes": ["kubernetes", "k8s"],
    "AWS": ["aws", "amazon web services"],
    "Azure": ["azure"],
    "CI/CD": ["ci/cd", "github actions", "jenkins"],
    "Git": ["git"],
    "Figma": ["figma"],
    "Accessibility": ["accessibility", "wcag", "a11y"],
    "Team Leadership": ["team lead", "led a team", "leadership", "mentored", "mentoring"],
    "Machine Learning": ["machine learning"],
}

# "Tailwind CSS" must not also count as plain "CSS", nor "React Native" as "React".
_SHADOWS = {"React": ["react native", "react testing library", "react query"],
            "CSS": ["tailwind css"]}


def _pattern(alias: str) -> str:
    return rf"(?<![\w.+#-]){re.escape(alias)}(?![\w+#-]|\.\w)"


def has_skill(text: str, skill: str) -> bool:
    low = text.lower()
    for shadow in _SHADOWS.get(skill, []):
        low = low.replace(shadow, " ")
    return any(re.search(_pattern(a), low) for a in SKILLS.get(skill, [skill.lower()]))


def find_skills(text: str) -> list[str]:
    """Skills mentioned in text, in order of first appearance."""
    low = text.lower()
    found = []
    for skill, aliases in SKILLS.items():
        if has_skill(text, skill):
            positions = [m.start() for a in aliases for m in re.finditer(_pattern(a), low)]
            found.append((min(positions, default=0), skill))
    return [s for _, s in sorted(found)]


def canonical(name: str) -> str:
    """Map 'reactjs' -> 'React'. Unknown skills are kept as typed."""
    low = name.strip().lower()
    for skill, aliases in SKILLS.items():
        if low == skill.lower() or low in aliases:
            return skill
    return name.strip()
