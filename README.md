# AgentWork

AgentWork is an experimental AI agent backend that helps match candidates to job opportunities and automatically draft application messages.

This project explores how autonomous AI agents can assist humans in job discovery and application workflows.

---

## Features

- AI powered job matching
- Automatic ranking of opportunities
- AI generated application drafts
- REST API backend built with FastAPI
- Runs fully locally using Ollama

---

## Tech Stack

- Python
- FastAPI
- Ollama (Local LLM runtime)
- Pydantic
- Uvicorn

---

## Installation

Clone repository and create virtual environment.

python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r backend/requirements.txt

---

## Running The Server

uvicorn backend.app.main:app --reload

---

## API Endpoints

### Health Check
GET /health

### Match Jobs
POST /match

### Generate Drafts
POST /drafts

### Full Workflow
POST /run

### Run Using Local Data Files
POST /run-from-files

---

## Future Vision

AgentWork aims to evolve into a platform where autonomous AI agents can:

- Apply to jobs for users
- Discover opportunities across ecosystems
- Coordinate between multiple human profiles
- Integrate with Web3 identity and reputation layers