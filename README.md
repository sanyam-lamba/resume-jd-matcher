# Resume-JD Matcher

A CLI tool that analyzes how well a resume matches a job description using OpenAI's API — combining embeddings, function calling, and streaming.

## What it does

- **Semantic Match Score**: Computes overall semantic similarity between resume and JD using embeddings (cosine similarity)
- **ATS-Style Keyword Match**: Uses function calling to extract required skills from the JD, then checks direct keyword presence in the resume — mimicking how Applicant Tracking Systems screen resumes
- **Gap Analysis**: Streams a detailed breakdown of missing/weak skills with specific suggestions and example resume rewrites
- **Cost Tracking**: Tracks total tokens used and calculates API cost per run

## Tech Stack

- OpenAI API (`gpt-4o-mini`, `text-embedding-3-small`)
- Function calling for structured skill extraction
- Streaming responses
- `pypdf` for PDF text extraction
- `numpy` for cosine similarity

## How it works

1. Extracts text from resume and JD PDFs
2. Generates embeddings for both, computes semantic similarity score
3. Sends JD to model with a function schema → extracts required skills as structured list
4. Checks which extracted skills appear in resume text → computes ATS-style keyword match score
5. Sends resume + skill list back to model → streams gap analysis with actionable, example-based suggestions
6. Prints total token usage and estimated cost

## Setup

```bash
pip install openai pypdf numpy
export OPENAI_API_KEY="your_key_here"
```

Place your resume and JD as PDFs in the project folder, update filenames in the script, run:

```bash
python resume_jd_matcher.py
```

## Example Output

```
Semantic match score: 50.4%

Extracted skills: ['Python', 'pandas', 'SQL', 'HTML', 'JavaScript', 'Tailwind', 'GCP', ...]

ATS-style keyword match: 41.7%
Matched: ['Python', 'pandas', 'SQL', 'LLM APIs', 'prompt engineering']
Missing: ['HTML', 'JavaScript', 'Tailwind', 'GCP', ...]

--- Resume Gap Analysis ---
[Streamed suggestions for missing skills and resume improvements]

Total tokens: 3379 | Cost: $0.000977
```

## Notes

- Function-calling skill extraction isn't perfect — occasionally pulls non-skill terms (tool/product names) from the JD. Useful real-world reminder that LLM outputs need sanity-checking.
- Semantic score and keyword score measure different things: semantic = overall content relevance, keyword = literal term overlap (closer to real ATS behavior).
