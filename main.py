from langgraph.graph import StateGraph, START, END
from typing import TypedDict, List, Dict
from langchain_groq import ChatGroq
from pypdf import PdfReader
import os
import json
from datetime import datetime

os.environ["GROQ_API_KEY"] = "your api key"

RESUME_PATH   = "nameofthepdf.pdf"
NUM_QUESTIONS = 10

llm = ChatGroq(model="llama-3.3-70b-versatile")


class ResumePdf(TypedDict):
    resume:        str
    skills:        str
    experience:    str
    qa_pairs:      List[Dict]
    weak_areas:    List[str]
    strong_areas:  List[str]
    learning_plan: str
    final_report:  str



def extractpdf(state: ResumePdf) -> dict:
    print("\n📄 [1/7] Extracting resume from PDF...")
    reader = PdfReader(RESUME_PATH)
    docs = ""
    for page in reader.pages:
        text = page.extract_text()
        if text:
            docs += text + "\n"
    print("✅ Resume extracted successfully.")
    return {"resume": docs}


def SkillsExtract(state: ResumePdf) -> dict:
    print("\n🔍 [2/7] Extracting technical skills...")
    response = llm.invoke(
        f"Extract only the technical skills from this resume:\n{state['resume']}\n\n"
        f"Return ONLY a comma-separated list like: python, java, django, springboot.\n"
        f"No explanation, no bullet points, just the skills."
    )
    skills = response.content.strip()
    print(f"✅ Skills found: {skills}")
    return {"skills": skills}



def ExperienceExtract(state: ResumePdf) -> dict:
    print("\n📊 [3/7] Extracting experience level...")
    response = llm.invoke(
        f"Extract only the total years of experience from this resume:\n{state['resume']}\n\n"
        f"Return ONLY a single integer number like: 0 or 1 or 2 or 5.\n"
        f"If the person is a fresher or student with no experience, return 0.\n"
        f"No explanation, no text, just the number."
    )
    experience = response.content.strip()
    print(f"✅ Experience: {experience} year(s)")
    return {"experience": experience}


def TechnicalQuestions(state: ResumePdf) -> dict:
    print(f"\n🎯 [4/7] Starting interview ({NUM_QUESTIONS} questions)...")
    print("=" * 60)

    exp_years = state["experience"]
    level     = "fresher/entry-level" if exp_years in ("0", "1") else f"{exp_years}-year experienced"

    qa_pairs  = []
    history   = []

    for i in range(NUM_QUESTIONS):
        # Generate a unique question
        question_resp = llm.invoke(
            f"""You are a senior technical interviewer conducting a real interview.
You have already asked these questions:
{json.dumps(history, indent=2)}

The candidate is a {level} professional with skills in: {state['skills']}

Ask exactly ONE new technical interview question that:
- Has NOT been asked before
- Covers a DIFFERENT skill from the list each time (rotate through skills)
- Is appropriate for a {level} candidate
- Tests real understanding, not just definitions

Return ONLY the question text. No numbering, no preamble."""
        )
        question = question_resp.content.strip()

        print(f"\n❓ Question {i + 1}/{NUM_QUESTIONS}:")
        print(f"   {question}")
        print()

        # Collect candidate's answer
        answer = input("📝 Your Answer: ").strip()
        if not answer:
            answer = "(No answer provided)"

        # Evaluate the answer immediately
        eval_resp = llm.invoke(
            f"""You are a strict but fair technical interviewer evaluating a candidate's answer.

Question: {question}

Candidate Answer: {answer}

Candidate Level: {level}

Evaluate this answer and respond in EXACTLY this format:
Score: X/10
Skill_Tested: <the primary skill being tested>
Feedback: <2-3 sentences explaining what was good, what was missing, and what the ideal answer should include>"""
        )
        evaluation = eval_resp.content.strip()

        score = 0
        for line in evaluation.split("\n"):
            if line.lower().startswith("score:"):
                try:
                    score = int(line.split(":")[1].strip().split("/")[0])
                except ValueError:
                    score = 0

        skill_tested = "General"
        for line in evaluation.split("\n"):
            if line.lower().startswith("skill_tested:"):
                skill_tested = line.split(":", 1)[1].strip()

        print(f"\n   📊 {evaluation}")

        qa_pairs.append({
            "question":     question,
            "answer":       answer,
            "score":        score,
            "skill_tested": skill_tested,
            "feedback":     evaluation
        })
        history.append(question)

    print("\n" + "=" * 60)
    print("✅ Interview session complete.")
    return {"qa_pairs": qa_pairs}



def EvaluateAndIdentifyWeakAreas(state: ResumePdf) -> dict:
    print("\n📈 [5/7] Analysing performance & identifying weak areas...")

    qa_pairs = state["qa_pairs"]

    skill_scores: Dict[str, List[int]] = {}
    for qa in qa_pairs:
        skill = qa.get("skill_tested", "General")
        score = qa.get("score", 0)
        skill_scores.setdefault(skill, []).append(score)

    skill_averages = {
        skill: sum(scores) / len(scores)
        for skill, scores in skill_scores.items()
    }

    weak_areas   = [s for s, avg in skill_averages.items() if avg < 6]
    strong_areas = [s for s, avg in skill_averages.items() if avg >= 7]

    qa_summary = "\n\n".join([
        f"Q: {qa['question']}\nA: {qa['answer']}\nFeedback: {qa['feedback']}"
        for qa in qa_pairs
    ])

    analysis_resp = llm.invoke(
        f"""You are a senior technical mentor. Analyse the following interview Q&A session.

{qa_summary}

Candidate's skills on resume: {state['skills']}
Experience level: {state['experience']} year(s)

Based on the answers, list:
1. WEAK AREAS (comma-separated skills where candidate struggled): ...
2. STRONG AREAS (comma-separated skills where candidate performed well): ...

Respond in EXACTLY this format:
WEAK: skill1, skill2, skill3
STRONG: skill1, skill2"""
    )

    llm_weak   = []
    llm_strong = []
    for line in analysis_resp.content.strip().split("\n"):
        if line.upper().startswith("WEAK:"):
            llm_weak = [s.strip() for s in line.split(":", 1)[1].split(",") if s.strip()]
        elif line.upper().startswith("STRONG:"):
            llm_strong = [s.strip() for s in line.split(":", 1)[1].split(",") if s.strip()]

    final_weak   = list(set(weak_areas   + llm_weak))
    final_strong = list(set(strong_areas + llm_strong))

    print(f"✅ Weak areas:   {final_weak}")
    print(f"✅ Strong areas: {final_strong}")

    return {
        "weak_areas":   final_weak,
        "strong_areas": final_strong
    }

def GenerateLearningPlan(state: ResumePdf) -> dict:
    print("\n📚 [6/7] Generating personalised learning plan...")

    exp_years = state["experience"]
    level     = "fresher/entry-level" if exp_years in ("0", "1") else f"{exp_years}-year experienced"

    learning_resp = llm.invoke(
            f"""You are an expert career coach and technical mentor.

            Candidate profile:
            - Skills on resume: {state['skills']}
            - Experience level: {level}
            - WEAK areas identified from interview: {', '.join(state['weak_areas']) or 'None identified'}
            - STRONG areas: {', '.join(state['strong_areas']) or 'None identified'}

            Create a detailed, personalised 4-week learning plan to strengthen the weak areas.

            Format the plan as follows:

            ## 🎯 Learning Objectives
            (2-3 bullet points)

            ## 📅 Week-by-Week Plan

            ### Week 1 – Foundation & Basics
            - Topics: ...
            - Resources: (books, YouTube channels, docs)
            - Daily time commitment: X hours/day
            - Mini project/exercise: ...

            ### Week 2 – Core Concepts
            (same structure)

            ### Week 3 – Applied Practice
            (same structure)

            ### Week 4 – Projects & Interview Prep
            (same structure)

            ## 🔗 Recommended Resources
            - (list 4-5 specific free resources: documentation, courses, GitHub repos)

            ## 💡 Tips for Improvement
            (3 actionable tips based on the interview feedback)"""
    )

    plan = learning_resp.content.strip()
    print("✅ Learning plan generated.")
    return {"learning_plan": plan}



def GenerateFinalReport(state: ResumePdf) -> dict:
    print("\n📋 [7/7] Generating final report...")

    qa_pairs  = state["qa_pairs"]
    total_qs  = len(qa_pairs)
    scores    = [qa["score"] for qa in qa_pairs]
    avg_score = sum(scores) / total_qs if total_qs else 0

    if avg_score >= 8:
        grade = "A — Excellent"
    elif avg_score >= 6:
        grade = "B — Good"
    elif avg_score >= 4:
        grade = "C — Average"
    else:
        grade = "D — Needs Improvement"

    qa_section = ""
    for idx, qa in enumerate(qa_pairs, 1):
        qa_section += (
            f"\n--- Question {idx} ---\n"
            f"Q: {qa['question']}\n"
            f"A: {qa['answer']}\n"
            f"Score: {qa['score']}/10  |  Skill: {qa.get('skill_tested', 'N/A')}\n"
            f"Feedback: {qa['feedback']}\n"
        )

    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M")

    report = f"""
        ╔══════════════════════════════════════════════════════════════╗
        ║          TECHNICAL INTERVIEW ASSESSMENT REPORT               ║
        ╚══════════════════════════════════════════════════════════════╝

        Generated On  : {timestamp}
        Experience    : {state['experience']} year(s)
        Skills Tested : {state['skills']}

        ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
        📊 OVERALL PERFORMANCE
        ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
        Total Questions : {total_qs}
        Average Score   : {avg_score:.1f} / 10
        Grade           : {grade}

        ✅ Strong Areas  : {', '.join(state['strong_areas']) or 'N/A'}
        ⚠️  Weak Areas   : {', '.join(state['weak_areas'])   or 'N/A'}

        ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
        📝 DETAILED Q&A WITH FEEDBACK
        ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
        {qa_section}
        ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
        📚 PERSONALISED LEARNING PLAN
        ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
        {state['learning_plan']}

        ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
        🏁 END OF REPORT
        ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
        """

    report_filename = f"interview_report_{datetime.now().strftime('%Y%m%d_%H%M%S')}.txt"
    with open(report_filename, "w", encoding="utf-8") as f:
        f.write(report)

    print(f"✅ Final report saved to: {report_filename}")
    return {"final_report": report}


def build_graph() -> StateGraph:
    builder = StateGraph(ResumePdf)

    builder.add_node("extractpdf",              extractpdf)
    builder.add_node("skillsextract",           SkillsExtract)
    builder.add_node("experienceextract",       ExperienceExtract)
    builder.add_node("technicalquestions",      TechnicalQuestions)
    builder.add_node("evaluate_weak_areas",     EvaluateAndIdentifyWeakAreas)
    builder.add_node("generate_learning_plan",  GenerateLearningPlan)
    builder.add_node("generate_final_report",   GenerateFinalReport)

    builder.add_edge(START,                    "extractpdf")
    builder.add_edge("extractpdf",             "skillsextract")
    builder.add_edge("skillsextract",          "experienceextract")
    builder.add_edge("experienceextract",      "technicalquestions")
    builder.add_edge("technicalquestions",     "evaluate_weak_areas")
    builder.add_edge("evaluate_weak_areas",    "generate_learning_plan")
    builder.add_edge("generate_learning_plan", "generate_final_report")
    builder.add_edge("generate_final_report",  END)

    return builder.compile()



if __name__ == "__main__":
    print("=" * 60)
    print("   🚀 RESUME-BASED TECHNICAL INTERVIEW SYSTEM")
    print("   Powered by LangGraph + Groq (LLaMA 3.3 70B)")
    print("=" * 60)

    graph = build_graph()

    initial_state: ResumePdf = {
        "resume":        "",
        "skills":        "",
        "experience":    "",
        "qa_pairs":      [],
        "weak_areas":    [],
        "strong_areas":  [],
        "learning_plan": "",
        "final_report":  ""
    }

    result = graph.invoke(initial_state)

    print("\n" + "=" * 60)
    print(result["final_report"])
