from langchain_core.prompts import PromptTemplate
import json
from app.schemas import Resume

PROMPT = PromptTemplate(
    template="""
You are an expert technical recruiter.

Evaluate the following resume for the job role: {job_role}

Resume:
{resume_text}

IMPORTANT:
- Return ONLY valid JSON
- Each list must have only 3 points

Format:
{{
  "score": integer (0-95),
  "strengths": [],
  "weaknesses": [],
  "missing": [],
  "suggestions": []
}}
""",
    input_variables=["job_role", "resume_text"]
)

def analyze_chunks(chunks, job_role, llm):
    results = []

    for chunk in chunks:
        prompt = PROMPT.format(job_role=job_role, resume_text=chunk)
        try:
            response = llm.invoke(prompt)
            content = response.content

            if isinstance(content, list):
                content = "".join(
                    block.get("text", "") if isinstance(block, dict) else str(block)
                    for block in content
                )

            content = content.strip()
            if content.startswith("```"):
                content = content.split("```", 2)[1]
                if content.startswith("json"):
                    content = content[4:]

            res = Resume.model_validate_json(content)
            results.append(res)
        except Exception as e:
            message = str(e).encode("ascii", "backslashreplace").decode("ascii")
            print(f"Chunk failed: {message}")

    return results