import json
from pathlib import Path
import ollama

SYSTEM = """
You are an AI job matching assistant.

You will receive:
- a candidate profile
- a list of jobs

Task:
Rank ALL jobs from best match to worst match.
For EACH job:
- match_score from 0 to 100
- 2 to 4 reasons that reference actual skills and job requirements

Hard rules:
- You must include every job exactly once in the output.
- Reasons must be specific, not generic words like "Remote" or "Contract".
- Use only the info in the profile and job listing.
- Output STRICT JSON only and nothing else.

JSON schema:
{
  "ranked": [
    {
      "job_id": "job_001",
      "match_score": 0,
      "reasons": ["...", "..."]
    }
  ]
}
"""

DRAFT_SYSTEM = """
You are an AI job application assistant.

You will receive:
- a candidate profile
- a single job (includes apply_instructions)

Task:
Write a short application message that follows the job apply_instructions.
Keep it 80 to 120 words.

Format rules:
- Write it as 1 to 2 short paragraphs.
- Do NOT output lists, labels, headings, or single word lines.
- Do NOT output the candidate name alone on a line.
- Do NOT paste portfolio links unless apply_instructions ask for samples or links.

Truth rules:
- Do not invent experience (for example, do not claim log analysis if the profile does not say it).
- Use only the candidate skills, role, and portfolio fields.

Required structure:
1) Greeting + intro in one sentence.
2) Why you fit: mention 2 relevant skills that match the job requirements.
3) Follow apply_instructions: mention what you are including or can share (resume, samples, short plan).
4) Simple polite closing with the candidate name.
Return ONLY the message body.
"""

def load_json(path: str):
    return json.loads(Path(path).read_text(encoding="utf-8"))

def extract_first_json_object(s: str) -> str:
    # Extract the first complete JSON object by counting braces.
    start = s.find("{")
    if start == -1:
        return ""

    depth = 0
    for i in range(start, len(s)):
        ch = s[i]
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return s[start : i + 1]

    return ""

def ask_for_json(messages, retries: int = 2):
    """
    Returns (json_text, raw_text). Tries to force the model into JSON.
    """
    strict_messages = messages + [
        {"role": "user", "content": "Important: Output ONLY valid JSON that matches the schema. No extra text."}
    ]

    last_raw = ""
    for _ in range(retries + 1):
        raw = ollama.chat(
            model="llama3.2:1b",
            messages=strict_messages,
            format="json"
        )["message"]["content"]

        last_raw = (raw or "").strip()
        json_text = extract_first_json_object(last_raw)
        if json_text:
            return json_text, last_raw

    return "", last_raw

def main():
    profile = load_json("data/profile.json")
    jobs = load_json("data/jobs.json")

    payload = {"profile": profile, "jobs": jobs}

    messages_for_match = [
        {"role": "system", "content": SYSTEM.strip()},
        {"role": "user", "content": json.dumps(payload)},
    ]

    json_text, raw_text = ask_for_json(messages_for_match)

    print("\nRAW MODEL RESPONSE:\n")
    print(raw_text if raw_text else "[EMPTY RESPONSE]")

    if not json_text:
        raise ValueError("Could not find JSON in the model response after retries.")

    result = json.loads(json_text)

    print("\nRANKED MATCHES:\n")
    for item in result["ranked"]:
        print(f"- {item['job_id']} | score: {item['match_score']}")
        for r in item["reasons"]:
            print(f"  • {r}")

    # Step 5.3: Draft top 2 jobs and save to file
    Path("outputs").mkdir(exist_ok=True)

    top_n = 2
    ranked = result["ranked"][:top_n]

    output_lines = []
    output_lines.append("AGENTWORK DRAFTS")
    output_lines.append("")

    for idx, item in enumerate(ranked, start=1):
        job_id = item["job_id"]
        job = next(j for j in jobs if j["id"] == job_id)

        draft_payload = {"profile": profile, "job": job}

        draft_resp = ollama.chat(
            model="llama3.2:1b",
            messages=[
                {"role": "system", "content": DRAFT_SYSTEM.strip()},
                {"role": "user", "content": json.dumps(draft_payload)},
            ],
        )["message"]["content"]

        draft_text = (draft_resp or "").strip()

        print("\nDRAFT", idx)
        print(f"Job: {job_id} | {job['title']} at {job['company']}\n")
        print(draft_text)

        output_lines.append(f"DRAFT {idx}")
        output_lines.append(f"Job: {job_id} | {job['title']} at {job['company']}")
        output_lines.append(draft_text)
        output_lines.append("")

    out_path = Path("outputs/drafts.txt")
    out_path.write_text("\n".join(output_lines), encoding="utf-8")
    print(f"\nSaved drafts to: {out_path}")

if __name__ == "__main__":
    main()
