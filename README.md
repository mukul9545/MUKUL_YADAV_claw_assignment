# Resume Intelligence System

### Built on pyresparser + Gemini AI

**Submitted by:** Mukul Yadav, mukul.yadav.9545@gmail.com,
Amity University Noida, A2305222616

---

## Task 1: Dependency Resolution

The original pyresparser library was built on a 7-year-old dependency stack centered around spaCy v2. Running it on Python 3.10+ with modern packages caused cascading failures across the entire setup. Here is how each issue was resolved.

### spaCy v2 → v3 Migration

The original `requirements.txt` pinned `spacy==2.1.4` along with 8 of its internal sub-dependencies explicitly (`blis`, `cymem`, `thinc`, `preshed`, `murmurhash`, `srsly`, `wasabi`, `plac`). In spaCy v3, these are managed internally and no longer need to be listed. All 8 were removed from `requirements.txt` and `setup.py`, and spaCy was upgraded to `>=3.8.11`.

The original `pre_requisites.py` installed the spaCy model via a direct `.tar.gz` URL pointing to a GitHub release of `en_core_web_sm-2.3.1`. This is a spaCy v2-specific packaging format and is incompatible with v3. It was replaced with:

```bash
python -m spacy download en_core_web_sm
```

### NLTK Version Updates

Upgrading NLTK from `3.4.5` to `>=3.9.3` introduced two breaking changes in corpus packaging. Two new downloads were added to `pre_requisites.py` to resolve runtime `LookupError` failures:

- `punkt_tab` — required by NLTK >= 3.9 for word tokenization
- `averaged_perceptron_tagger_eng` — required by NLTK >= 3.9 for POS tagging

### textract Removed

`textract==1.6.1` was listed as a dependency for `.doc` file parsing. It fails to install on Python 3.10+ due to broken C extension dependencies. Since `.doc` format is rare and `.docx` is the standard, `textract` was removed entirely. The `extract_text_from_doc` function in `utils.py` now returns an empty string and users are directed to convert `.doc` files to `.docx` before parsing.

### Custom NER Model Compatibility

The bundled custom NER model (`pyresparser/ner/`) was trained on spaCy v2. Under spaCy v3 it raises a compatibility warning and may fail to load. The `__load_spacy_models` method in `resume_parser.py` wraps the model load in a `try/except` block. If either the standard or custom model fails, the parser automatically falls back to regex and heuristic extractors for all fields, ensuring the parser never crashes on a fresh install.

### Dependency Pinning Strategy

All dependencies were changed from exact pins (`==`) to minimum version constraints (`>=`). spaCy was moved to an optional extra so the base package installs without it:

```bash
pip install -r requirements.txt        # installs all dependencies including spaCy
```

spaCy is kept as an optional extra in `setup.py` for anyone packaging the library, but for running the project directly `requirements.txt` is the straightforward path.

---

## Task 2: GenAI Feature — Option B: Automated Resume Categorization & Scoring

### Why Option B

Option B produces the most universally useful output for a hiring pipeline. Every resume that passes through the parser can be instantly categorized and scored without any additional input from the user, making it suitable for batch processing across large candidate pools. Option A requires a job description as input, and Option C produces output that requires human review. Option B produces structured, comparable scores that can be used to rank and filter candidates programmatically.

---

## Prompt Strategy

The prompt engineering in `GenAI.py` is built around four deliberate decisions that together minimise hallucination and guarantee parseable output every time.

### 1. Structured data in, structured data out

The resume text is never sent to Gemini. Instead, pyresparser extracts structured fields first — name, degree, skills list, total experience, company names, and experience lines. These are assembled into a clean, labelled candidate block:

```
CANDIDATE DATA:
  Name            : Omkar Pathak
  Total Experience: 8.17 years
  Degree          : B.E
  College         : Marathwada Mitra Mandal's College of Engineering
  Skills          : Python, Django, Flask, ...
  Experience      : Schlumberger | DATA ENGINEER | July 2018 - Present | ...
```

Sending structured key-value facts instead of raw PDF text eliminates the noise that causes LLMs to hallucinate — garbled OCR characters, inconsistent whitespace, repeated headers, and page numbers are all stripped before the model ever sees the data.

The experience text is also capped at `MAX_EXP_CHARS = 1000` characters and skills are capped at `MAX_SKILLS = 20` to keep the prompt within a tight token budget, which reduces both cost and latency on the free tier.

### 2. System prompt enforces strict grounding

A dedicated system prompt is prepended to every request:

```
You are a strict resume evaluation engine.
Your ONLY job is to analyze the candidate data provided and return a single valid JSON object.

Rules:
- Base ALL scores strictly on the data provided. Do not infer or assume.
- If a field cannot be determined from the data, use null.
- Do not add any text, explanation, or markdown outside the JSON.
- Scores must add up: credibility_score = sum of all 4 breakdown values.
```

The phrase "do not infer or assume" directly combats the model's tendency to fill in gaps with plausible-sounding but unverifiable claims. The rule that `credibility_score` must equal the sum of the four breakdown values enforces internal arithmetic consistency — without this constraint, the model frequently returns a total that does not match the parts.

### 3. Explicit JSON schema in the prompt

Rather than asking Gemini to decide the output format, the exact schema is embedded in the prompt with field names, value types, and allowed enum values specified inline:

```json
{
  "primary_domain"       : "<single best-fit domain e.g. Data Engineering>",
  "secondary_domains"    : ["<domain>", "<domain>"],
  "domain_confidence"    : "<High | Medium | Low>",
  "seniority_level"      : "<Intern | Junior | Mid-level | Senior | Lead>",
  "credibility_score"    : "<integer 0-100, must equal sum of breakdown>",
  "credibility_breakdown": {
    "timeline_consistency": "<0-25>",
    "technology_depth"    : "<0-25>",
    "experience_relevance": "<0-25>",
    "skill_diversity"     : "<0-25>"
  },
  ...
}
```

Enums like `"High | Medium | Low"` and `"Intern | Junior | Mid-level | Senior | Lead"` constrain the model to a fixed vocabulary for categorical fields, which makes downstream filtering and comparison reliable. Without this, the model returns inconsistent strings like "mid level", "mid-level", or "intermediate" for the same concept across different calls.

### 4. API-level JSON enforcement + temperature zero

Two additional safeguards are applied at the API call level:

```python
config=types.GenerateContentConfig(
    response_mime_type="application/json",
    temperature=0.0,
    max_output_tokens=512,
)
```

`response_mime_type="application/json"` tells Gemini's API to enforce JSON mode at the infrastructure level — the model is constrained to produce only valid JSON tokens, independent of the prompt instructions. `temperature=0.0` eliminates randomness entirely, making the output fully deterministic. The same resume will produce the same scores on every run, which is essential for a scoring system where consistency matters. `max_output_tokens=512` is deliberately tight — the schema fits comfortably within this limit and the cap prevents the model from padding the response with explanation text.

---

## Handling API Rate Limits and Large PDFs

### API Rate Limit Handling

The Gemini free tier enforces strict per-minute request quotas. `GenAI.py` implements a three-layer defence against rate limit failures.

**Layer 1 — Retry loop with configurable attempts**

Every Gemini call is wrapped in a retry loop controlled by `MAX_RETRIES = 3`. The loop catches all exceptions and classifies them before deciding how to respond:

```python
for attempt in range(1, MAX_RETRIES + 1):
    try:
        response = client.models.generate_content(...)
        ...
    except Exception as e:
        err = str(e)
        if "429" in err or "RESOURCE_EXHAUSTED" in err:
            # rate limit handling
        else:
            # other error handling
```

**Layer 2 — Retry-delay extraction from the API error response**

When a `429 RESOURCE_EXHAUSTED` error is received, the error message from Gemini's API contains a `retryDelay` field specifying exactly how long to wait before the quota resets. The code parses this value directly from the error string rather than using a fixed sleep duration:

```python
match = re.search(r"'retryDelay': '(\d+)s'", err)
wait = max(delay, int(match.group(1)) + 2 if match else delay)
print(f"  [Attempt {attempt}/{MAX_RETRIES}] Rate limited — waiting {wait}s ...")
time.sleep(wait)
```

The `+ 2` adds a small buffer on top of the API-specified delay to account for clock skew. If the `retryDelay` field is not present in the error, the code falls back to the local `delay` variable (default 20 seconds).

**Layer 3 — Exponential backoff**

After each rate-limited retry, the wait time doubles:

```python
delay = wait * 2
```

This means if the first retry waits 20 seconds and still hits the limit, the second retry waits 40 seconds. Exponential backoff prevents the client from hammering the API repeatedly at the same interval, which would cause every retry to hit the same rate limit window.

If all three retries are exhausted, a `RuntimeError("Free tier quota exhausted.")` is raised with a clear message rather than silently failing or returning partial output.

**Malformed JSON retries**

A separate retry path handles `json.JSONDecodeError` — cases where the API call succeeded but the response was not valid JSON. In this case the code retries after 3 seconds without any backoff, since malformed JSON is a transient model error rather than a quota issue:

```python
except json.JSONDecodeError:
    if attempt == MAX_RETRIES:
        raise RuntimeError("Gemini returned malformed JSON after all retries.")
    time.sleep(3)
```

### Large PDF Handling

The Gemini prompt size is entirely independent of the PDF page count. pyresparser processes the PDF page by page using `pdfminer.six` and returns a structured Python dict. Only this dict — not the raw text — is sent to Gemini. A 20-page resume produces exactly the same size Gemini prompt as a 2-page resume because the prompt is built from extracted fields, not document content.

Two explicit caps further bound the prompt size regardless of how verbose a resume is:

```python
MAX_SKILLS = 20     # only the top 20 skills are included
MAX_EXP_CHARS = 1000  # experience text is truncated at 1000 characters
```

This guarantees the prompt stays well within `max_output_tokens=512` and the model's context window, even for resumes with unusually long experience sections or large skill lists.

---

## Setup Instructions

```bash
git clone <repo>
cd pyresparser
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
python pre_requisites.py
```

Add your Gemini API key to a `.env` file in the project root:

```
GEMINI_API_KEY=your_key_here
```

Run the base parser:

```bash
python resume_test.py
```

Run the GenAI enrichment:

```bash
python GenAI.py
```

---

## Demo Output

The pipeline produces two outputs. `resume_test.py` writes the base pyresparser result and `GenAI.py` writes the enriched result with all Gemini fields appended.

`pyresparser_output.json` — base parser output only:

```json
{
  "pyresparser_output": {
    "name": "Omkar Pathak",
    "email": "omkarpathak27@gmail.com",
    "mobile_number": "8087996634",
    "skills": [
      "Algorithms",
      "Analytics",
      "Api",
      "Apis",
      "Auditing",
      "Automation",
      "C",
      "C++",
      "Cloud",
      "Django",
      "Flask",
      "Github",
      "Html",
      "Javascript",
      "Linux",
      "Mysql",
      "Opencv",
      "Php",
      "Python",
      "Scikit-learn",
      "Scrum"
    ],
    "college_name": "Marathwada Mitra Mandal's College of Engineering",
    "degree": "B.E",
    "designation": "DATA ENGINEER",
    "company_names": ["Schlumberger", "Truso", "Propeluss", "GeeksForGeeks"],
    "no_of_pages": 3,
    "total_experience": 8.17
  }
}
```

`Gemini_resume_analysis.json` — full enriched output with Gemini AI fields appended on top of the base parser data:

```json
{
  "candidate_info": {
    "name": "Omkar Pathak",
    "email": "omkarpathak27@gmail.com",
    "mobile_number": "8087996634",
    "college_name": "Marathwada Mitra Mandal's College of Engineering",
    "degree": "B.E",
    "designation": "DATA ENGINEER",
    "company_names": ["Schlumberger", "Truso", "Propeluss", "GeeksForGeeks"],
    "no_of_pages": 3,
    "total_experience": 8.17,
    "skills": [
      "Algorithms",
      "Analytics",
      "Api",
      "Apis",
      "Auditing",
      "Automation",
      "C",
      "C++",
      "Cloud",
      "Django",
      "Flask",
      "Github",
      "Html",
      "Javascript",
      "Linux",
      "Mysql",
      "Opencv",
      "Php",
      "Python",
      "Scikit-learn",
      "Scrum"
    ]
  },
  "ai_analysis": {
    "primary_domain": "Data Engineering",
    "secondary_domains": ["Full Stack Development", "DevOps"],
    "domain_confidence": "High",
    "seniority_level": "Mid-level",
    "top_technologies": ["Python", "Django", "APIs", "CI/CD", "Linux"],
    "credibility_score": 75,
    "credibility_breakdown": {
      "timeline_consistency": 20,
      "technology_depth": 20,
      "experience_relevance": 20,
      "skill_diversity": 15
    },
    "credibility_reasoning": "The candidate has 8.17 years of experience with a significant portion focused on Data Engineering roles, including implementing CI/CD pipelines and data ingestion frameworks. Relevant technologies such as Python, Django, and Linux align with the primary domain.",
    "strengths": [
      "Proven experience in Data Engineering with a focus on CI/CD and data ingestion.",
      "Demonstrated ability to automate processes and improve efficiency (migration time reduced from 9 hours to 1.5 hours).",
      "Exposure to full-stack development and API creation."
    ],
    "improvement_areas": [
      "Expand depth in specific cloud platforms beyond general 'Cloud' mention.",
      "Further detail on specific NLP techniques applied during internships."
    ],
    "recommended_roles": [
      "Data Engineer",
      "Senior Data Engineer",
      "DevOps Engineer"
    ]
  }
}
```
