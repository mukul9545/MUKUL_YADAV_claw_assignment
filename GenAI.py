import os
import sys
import json
import time
import re
from dotenv import load_dotenv
load_dotenv()

from google import genai
from google.genai import types
from pyresparser import ResumeParser

RESUME_PATH = "OmkarResume.pdf"
GEMINI_MODEL = "gemini-2.5-flash-lite"
MAX_RETRIES = 3
MAX_SKILLS = 20
MAX_EXP_CHARS = 1000

SYSTEM_PROMPT = """You are a strict resume evaluation engine.
Your ONLY job is to analyze the candidate data provided and return a single valid JSON object.

Rules:
- Base ALL scores strictly on the data provided. Do not infer or assume.
- If a field cannot be determined from the data, use null.
- Do not add any text, explanation, or markdown outside the JSON.
- Scores must add up: credibility_score = sum of all 4 breakdown values."""

api_key = os.environ.get("GEMINI_API_KEY")
if not api_key:
    print("[ERROR] GEMINI_API_KEY not found. Add it to your .env file.")
    sys.exit(1)

client = genai.Client(api_key=api_key)


def parse_resume(path):
    data = ResumeParser(path).get_extracted_data()
    return data


def build_prompt(data):
    skills = (data.get("skills") or [])[:MAX_SKILLS]
    raw_exp = data.get("experience") or []
    exp_text = " | ".join(str(e).strip() for e in raw_exp if str(e).strip())

    candidate_block = f"""
CANDIDATE DATA:
  Name            : {data.get("name", "N/A")}
  Total Experience: {data.get("total_experience", 0)} years
  Degree          : {data.get("degree") or "N/A"}
  College         : {data.get("college_name") or "N/A"}
  Skills          : {', '.join(skills) or "N/A"}
  Experience      : {exp_text[:MAX_EXP_CHARS]}
""".strip()

    schema = """{
  "primary_domain"       : "<single best-fit domain e.g. Data Engineering>",
  "secondary_domains"    : ["<domain>", "<domain>"],
  "domain_confidence"    : "<High | Medium | Low>",
  "seniority_level"      : "<Intern | Junior | Mid-level | Senior | Lead>",
  "top_technologies"     : ["<tech1>", "<tech2>", "<tech3>", "<tech4>", "<tech5>"],
  "credibility_score"    : <integer 0-100, must equal sum of breakdown>,
  "credibility_breakdown": {
    "timeline_consistency": <0-25>,
    "technology_depth"    : <0-25>,
    "experience_relevance": <0-25>,
    "skill_diversity"     : <0-25>
  },
  "credibility_reasoning": "<2 factual sentences citing specific evidence from the data>",
  "strengths"            : ["<strength>", "<strength>", "<strength>"],
  "improvement_areas"    : ["<gap>", "<gap>"],
  "recommended_roles"    : ["<role>", "<role>", "<role>"]
}"""

    return f"{SYSTEM_PROMPT}\n\n{candidate_block}\n\nReturn ONLY this JSON structure:\n{schema}"


def call_gemini(prompt):
    delay = 20
    for attempt in range(1, MAX_RETRIES + 1):
        try:
            response = client.models.generate_content(
                model=GEMINI_MODEL,
                contents=prompt,
                config=types.GenerateContentConfig(
                    response_mime_type="application/json",
                    temperature=0.0,
                    max_output_tokens=512,
                ),
            )
            raw = response.text.strip().lstrip("```json").lstrip("```").rstrip("```").strip()
            return json.loads(raw)
        except json.JSONDecodeError:
            if attempt == MAX_RETRIES:
                raise RuntimeError("Gemini returned malformed JSON after all retries.")
            time.sleep(3)
        except Exception as e:
            err = str(e)
            if "429" in err or "RESOURCE_EXHAUSTED" in err:
                match = re.search(r"'retryDelay': '(\d+)s'", err)
                wait = max(delay, int(match.group(1)) + 2 if match else delay)
                print(f"  [Attempt {attempt}/{MAX_RETRIES}] Rate limited — waiting {wait}s ...")
                if attempt == MAX_RETRIES:
                    raise RuntimeError("Free tier quota exhausted.") from e
                time.sleep(wait)
                delay = wait * 2
            else:
                if attempt == MAX_RETRIES:
                    raise
                time.sleep(5)


def merge_results(base, ai):
    return {
        "candidate_info": {
            "name": base.get("name"),
            "email": base.get("email"),
            "mobile_number": base.get("mobile_number"),
            "college_name": base.get("college_name"),
            "degree": base.get("degree"),
            "total_experience": base.get("total_experience"),
            "skills": base.get("skills"),
        },
        "ai_analysis": ai,
    }


def main():
    print("\n  Resume Intelligence System — Gemini API\n")
    print("[1/3] Parsing resume ...")
    resume_data = parse_resume(RESUME_PATH)
    print("      Done.")
    prompt = build_prompt(resume_data)
    print(f"[2/3] Calling Gemini ({GEMINI_MODEL}) ...")
    ai_data = call_gemini(prompt)
    print("      Done.\n")
    result = merge_results(resume_data, ai_data)
    output_file = "Gemini_resume_analysis.json"
    with open(output_file, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2, ensure_ascii=False)
    print(f"[3/3] Saved to {output_file}\n")
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()