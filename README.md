# Nala AI - Bilingual Government Scheme Assistant

A privacy-first, grounded Tamil/English welfare scheme assistant for Tamil Nadu and India.

## Features
- Grounded retrieval over curated public scheme evidence.
- Conservative 4-state eligibility engine.
- Privacy guardrails that strip sensitive identifiers before evaluation and provider calls.
- Clean UTF-8 Tamil and English UI and FastAPI endpoints.
- Offline by default (NALA_ENABLE_GEMINI=0).

## API Endpoints
- GET /health
- GET /api/schemes
- POST /api/chat
- POST /api/assess

## Quick Start (Windows PowerShell)
    cd backend
    set NALA_ENABLE_GEMINI=0
    python -m uvicorn app.main:app --host 127.0.0.1 --port 8000 --reload

## Running Tests
    cd backend
    python -m unittest discover -s tests -v

## Disclaimer
Independent development project. Not an official government service. Do not enter sensitive personal information.

## Live Demo
- **Live App:** https://nala-ai-jhf7.onrender.com
- **API Docs:** https://nala-ai-jhf7.onrender.com/docs
