from openai import OpenAI
from pypdf import PdfReader
import numpy as np
import json

client = OpenAI()

tools = [
    {
        "type": "function",
        "function": {
            "name": "extract_skills",
            "description": "Extract a list of required technical skills from a job description",
            "parameters": {
                "type": "object",
                "properties": {
                    "skills": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "List of technical skills mentioned in the JD"
                    }
                },
                "required": ["skills"]
            }
        }
    }
]

total_input = 0
total_output = 0

def extract_text(pdf_path):
    reader = PdfReader(pdf_path)
    text = ""
    for page in reader.pages:
        text += page.extract_text()
    return text

resume_text = extract_text("Sanyam_Resume.pdf")
jd_text = extract_text("AI-Native Generalist Engineer.pdf")

def get_embedding(text):
    response = client.embeddings.create(
        input=text,
        model="text-embedding-3-small"
    )
    return response.data[0].embedding

def cosine_similarity(a, b):
    a, b = np.array(a), np.array(b)
    return np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b))

resume_emb = get_embedding(resume_text)
jd_emb = get_embedding(jd_text)

similarity = cosine_similarity(resume_emb, jd_emb)
print(f"Match score: {similarity*100:.1f}%")

messages = [{"role": "user", "content": jd_text}]

response = client.chat.completions.create(
    model="gpt-4o-mini",
    messages=messages,
    tools=tools
)

tool_call = response.choices[0].message.tool_calls[0]
arguments = json.loads(tool_call.function.arguments)

total_input += response.usage.prompt_tokens
total_output += response.usage.completion_tokens

print(arguments["skills"])

resume_lower = resume_text.lower()
matched = [s for s in arguments["skills"] if s.lower() in resume_lower]
missing = [s for s in arguments["skills"] if s.lower() not in resume_lower]

ats_score = len(matched) / len(arguments["skills"]) * 100
print(f"\nATS-style keyword match: {ats_score:.1f}%")
print(f"Matched: {matched}")
print(f"Missing: {missing}")

gap_prompt = f"""
Resume:
{resume_text}

Required skills for this job: {arguments['skills']}

Identify which of these skills are missing or weak in the resume.
Suggest specific additions or rewording to improve match.
"""

stream = client.chat.completions.create(
    model="gpt-4o-mini",
    messages=[{"role": "user", "content": gap_prompt}],
    stream=True,
    stream_options={"include_usage": True}
)

#print("\n--- Resume Gap Analysis ---\n")
#for chunk in stream:
#    delta = chunk.choices[0].delta.content
#    if delta:
#        print(delta, end="", flush=True)
#print()

# inside the loop, after printing, check for usage on last chunk
for chunk in stream:
    if chunk.choices and chunk.choices[0].delta.content:
        print(chunk.choices[0].delta.content, end="", flush=True)
    if chunk.usage:
        total_input += chunk.usage.prompt_tokens
        total_output += chunk.usage.completion_tokens

print()
cost = (total_input/1_000_000)*0.15 + (total_output/1_000_000)*0.60
print(f"\nTotal tokens: {total_input + total_output} | Cost: ${cost:.6f}")