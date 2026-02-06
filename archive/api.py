import json
from pathlib import Path
from typing import Any, Dict, List

import ollama
from fastapi import FastAPI
from pydantic import BaseModel

app = FastAPI(title="AgentWork API", version="0.2.0")

MODEL = "llama3.2:1b"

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
- Reasons must be specific, not generic.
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
- Do not invent experience.
- Use only the candidate skills, role, and portfolio fields.

Required structure:
1) Greeting + intro in one sentence.
2) Why you fit: mention 2 relevant skills that match the job requirements.
3) Follow apply_instructions: mention what you are including or can share (resume, samples, short plan).
4) Simple polite closing with the candidate name.
Return ONLY the message body.
"""

class MatchRequest(BaseModel):
    profile: Dict[str, Any]
    jobs: List[Dict[str, Any]]
    top_n: int = 2
    save_file: bool = False

def extract_first_json_object(s: str) -> str:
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
    strict_messages = messages + [
        {"role": "user", "content": "Important: Output ONLY valid JSON that matches the schema. No extra text."}
    ]
    last_raw = ""
    for _ in range(retries + 1):
        raw = ollama.chat(
            model=MODEL,
            messages=strict_messages,
            format="json",
        )["message"]["content"]
        last_raw = (raw or "").strip()
        json_text = extract_first_json_object(last_raw)
        if json_text:
            return json_text, last_raw
    return "", last_raw

def load_defaults_from_data_folder():
    profile_path = Path("data/profile.json")
    jobs_path = Path("data/jobs.json")
    if not profile_path.exists():
        raise FileNotFoundError("data/profile.json not found")
    if not jobs_path.exists():
        raise FileNotFoundError("data/jobs.json not found")

    profile = json.loads(profile_path.read_text(encoding="utf-8"))
    jobs = json.loads(jobs_path.read_text(encoding="utf-8"))
    return profile, jobs

def normalize_ranking(ranking: Dict[str, Any], jobs: List[Dict[str, Any]]) -> Dict[str, Any]:
    """
    Ensures:
    - every job appears exactly once
    - removes duplicates
    - fills missing jobs with score 0
    """
    job_ids = [j.get("id") for j in jobs if "id" in j]
    seen = set()
    cleaned = []

    for item in ranking.get("ranked", []):
        jid = item.get("job_id")
        if jid in job_ids and jid not in seen:
            seen.add(jid)
            score = item.get("match_score", 0)
            try:
                score = int(score)
            except Exception:
                score = 0

            reasons = item.get("reasons", [])
            if not isinstance(reasons, list):
                reasons = [str(reasons)]

            cleaned.append({
                "job_id": jid,
                "match_score": score,
                "reasons": reasons[:4],
            })

    # Add missing jobs
    for jid in job_ids:
        if jid not in seen:
            cleaned.append({
                "job_id": jid,
                "match_score": 0,
                "reasons": ["Added by validator because the model omitted this job."],
            })

    return {"ranked": cleaned}

def rank_jobs(profile: Dict[str, Any], jobs: List[Dict[str, Any]]) -> Dict[str, Any]:
    payload = {"profile": profile, "jobs": jobs}
    messages = [
        {"role": "system", "content": SYSTEM.strip()},
        {"role": "user", "content": json.dumps(payload)},
    ]
    json_text, raw = ask_for_json(messages)
    if not json_text:
        raise ValueError(f"Model did not return JSON. Raw:\n{raw}")

    raw_ranking = json.loads(json_text)
    return normalize_ranking(raw_ranking, jobs)

def draft_for_job(profile: Dict[str, Any], job: Dict[str, Any]) -> str:
    payload = {"profile": profile, "job": job}
    resp = ollama.chat(
        model=MODEL,
        messages=[
            {"role": "system", "content": DRAFT_SYSTEM.strip()},
            {"role": "user", "content": json.dumps(payload)},
        ],
    )["message"]["content"]
    return (resp or "").strip()

def save_drafts_file(drafts: List[Dict[str, Any]]):
    Path("outputs").mkdir(exist_ok=True)
    lines = ["AGENTWORK DRAFTS", ""]
    for i, d in enumerate(drafts, start=1):
        lines.append(f"DRAFT {i}")
        lines.append(f"Job: {d['job_id']} | {d['title']} at {d['company']}")
        lines.append(d["message"])
        lines.append("")
    Path("outputs/drafts.txt").write_text("\n".join(lines), encoding="utf-8")

@app.get("/health")
def health():
    return {"status": "ok"}

@app.post("/match")
def match(req: MatchRequest):
    ranking = rank_jobs(req.profile, req.jobs)
    return ranking

@app.post("/drafts")
def drafts(req: MatchRequest):
    ranking = rank_jobs(req.profile, req.jobs)
    ranked_ids = [x["job_id"] for x in ranking.get("ranked", [])]
    top_ids = ranked_ids[: max(1, req.top_n)]

    out = []
    for job_id in top_ids:
        job = next(j for j in req.jobs if j["id"] == job_id)
        msg = draft_for_job(req.profile, job)
        out.append({
            "job_id": job_id,
            "title": job["title"],
            "company": job["company"],
            "message": msg
        })

    if req.save_file:
        save_drafts_file(out)

    return {"drafts": out}

@app.post("/run")
def run(req: MatchRequest):
    ranking = rank_jobs(req.profile, req.jobs)
    ranked_ids = [x["job_id"] for x in ranking.get("ranked", [])]
    top_ids = ranked_ids[: max(1, req.top_n)]

    out = []
    for job_id in top_ids:
        job = next(j for j in req.jobs if j["id"] == job_id)
        msg = draft_for_job(req.profile, job)
        out.append({
            "job_id": job_id,
            "title": job["title"],
            "company": job["company"],
            "message": msg
        })

    if req.save_file:
        save_drafts_file(out)

    return {"ranking": ranking, "drafts": out}

@app.post("/run-from-files")
def run_from_files(top_n: int = 2, save_file: bool = True):
    profile, jobs = load_defaults_from_data_folder()

    ranking = rank_jobs(profile, jobs)
    ranked_ids = [x["job_id"] for x in ranking.get("ranked", [])]
    top_ids = ranked_ids[: max(1, top_n)]

    out = []
    for job_id in top_ids:
        job = next(j for j in jobs if j["id"] == job_id)
        msg = draft_for_job(profile, job)
        out.append({
            "job_id": job_id,
            "title": job["title"],
            "company": job["company"],
            "message": msg
        })

    if save_file:
        save_drafts_file(out)

    return {"ranking": ranking, "drafts": out}
