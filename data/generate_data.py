"""Create 100 synthetic resumes and a sample JD (seeded, so results are repeatable)."""
import random
from pathlib import Path

ROOT = Path(__file__).parent
FIRST = ("Aarav Aditi Akash Ananya Arjun Bhavna Chirag Deepa Dev Divya Farhan Gauri Harsh Isha Karan "
         "Kavya Manish Meera Mihir Neha Nikhil Pooja Pranav Priya Rahul Riya Rohan Sakshi Sameer Sana "
         "Sarthak Shreya Siddharth Sneha Tanvi Tarun Uday Vaishnavi Varun Zoya").split()
LAST = ("Sharma Patil Iyer Nair Khan Joshi Kulkarni Mehta Gupta Reddy Das Bose Shaikh Deshmukh Rao "
        "Menon Chopra Bhat Sen Pillai").split()
TRACKS = {
    "Frontend Engineer": (["React", "TypeScript", "JavaScript", "HTML", "CSS"],
                          ["Redux", "Zustand", "TanStack Query", "Tailwind CSS", "MUI", "Jest", "Cypress",
                           "Next.js", "GraphQL", "REST APIs", "Accessibility", "Docker", "CI/CD", "AWS"]),
    "Full Stack Developer": (["React", "Node.js", "JavaScript"],
                             ["TypeScript", "MongoDB", "SQL", "Docker", "AWS", "REST APIs", "Jest", "Spring Boot"]),
    "Angular Developer": (["Angular", "TypeScript", "HTML"], ["CSS", "REST APIs", "Jest", "CI/CD", "Figma"]),
    "Backend Engineer": (["Java", "Spring Boot", "SQL"], ["Docker", "Kubernetes", "AWS", "REST APIs", "CI/CD"]),
    "Python Developer": (["Python", "Django", "SQL"], ["Docker", "AWS", "Machine Learning", "REST APIs"]),
    "Junior Web Developer": (["JavaScript", "HTML", "CSS"], ["React", "Git", "Figma", "Tailwind CSS"]),
}
BULLETS = ["Built customer-facing features using {a} and {b}.",
           "Improved release quality and performance with {a}.",
           "Designed and maintained modules in {a}, working closely with designers."]


def resume(name, title, years, skills, shown, extra=""):
    start = 2026 - int(years)
    bullets = []
    for i in range(0, len(shown), 2):
        pair = shown[i:i + 2]
        template = BULLETS[(i // 2) % len(BULLETS)] if len(pair) == 2 else BULLETS[1]
        bullets.append("- " + template.format(a=pair[0], b=pair[-1]))
    if extra:
        bullets.append("- " + extra)
    return (f"{name}\n{title}\n\nSummary\n{title} with {years:g} years of experience.\n\n"
            f"Skills\n{', '.join(skills)}\n\nExperience\nJan {start} - Present, Example Systems\n"
            + "\n".join(bullets) + "\n\nEducation\nB.E. Computer Engineering\n")


def main():
    rng = random.Random(42)
    folder = ROOT / "resumes"
    folder.mkdir(exist_ok=True)
    for old in folder.iterdir():
        old.unlink()
    lead = "Mentored two developers and led a team through quarterly releases."
    fixed = [
        ("John Mathews", "Senior Frontend Engineer", 6,
         ["React", "TypeScript", "Redux", "JavaScript", "Jest", "REST APIs", "Docker", "CSS"],
         ["React", "TypeScript", "Redux", "Jest", "REST APIs", "JavaScript"], lead),
        ("Jane Fernandes", "Frontend Engineer", 4,
         ["React", "TypeScript", "Redux", "JavaScript", "GraphQL", "Tailwind CSS", "CSS"],
         ["React", "Tailwind CSS"], ""),
    ]
    people = list(fixed)
    used = {p[0] for p in fixed}
    titles = list(TRACKS)
    while len(people) < 100:
        name = f"{rng.choice(FIRST)} {rng.choice(LAST)}"
        if name in used:
            continue
        used.add(name)
        title = rng.choices(titles, weights=[25, 20, 12, 18, 13, 12])[0]
        core, optional = TRACKS[title]
        skills = [s for s in core if rng.random() < 0.9] + rng.sample(optional, rng.randint(1, min(6, len(optional))))
        years = rng.randint(1, 2) if title.startswith("Junior") else rng.randint(1, 10)
        shown = [s for s in skills if rng.random() < 0.6] or skills[:1]
        people.append((name, title, years, skills, shown, lead if years >= 6 and rng.random() < 0.4 else ""))

    for number, person in enumerate(people, 1):
        stem = f"{number:03d}_{person[0].lower().replace(' ', '_')}"
        text = resume(*person)
        if number % 25 == 0:  # a few DOCX files to exercise that reader
            from docx import Document
            doc = Document()
            for line in text.splitlines():
                doc.add_paragraph(line)
            doc.save(folder / f"{stem}.docx")
        else:
            (folder / f"{stem}.txt").write_text(text, encoding="utf-8")

    (ROOT / "job_description.txt").write_text(
        "Senior Frontend Engineer\n\nWe are hiring a frontend engineer with 4+ years of experience.\n\n"
        "Must have:\n- React and TypeScript\n- Redux for state management\n- REST API integration\n\n"
        "Nice to have:\n- Jest or Cypress testing\n- Docker\n- Experience mentoring others\n", encoding="utf-8")
    print(f"Wrote {len(people)} resumes")


if __name__ == "__main__":
    main()
