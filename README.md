# Conductor (วาทยากร) — Web Application

Web application (Frontend + Backend) for **Conductor**, a real-time Thai Sign Language (TSL) translation interface.

> **Note:** This repository contains only the **Web Application** (\rontend/\ and \ackend/\). AI training pipelines, datasets, and model checkpoints are maintained separately.

## Structure
- \rontend/\ — React 19 + TypeScript + Vite 6 + MediaPipe Holistic Web Worker (port \5173\)
- \ackend/\ — FastAPI REST + WebSocket server, kinematic auto-router, LLM refiner, and optional \aster-whisper\ speech-to-text (port \8000\)
- \start.ps1\ / \start.bat\ — One-command launcher for Windows

## Quick Start
1. Copy \.env.example\ to \.env\ and configure optional API keys / model adapter.
2. Install backend dependencies: \pip install -r backend/requirements.txt\
3. Install frontend dependencies: \cd frontend && bun install\
4. Run both servers: \.\start.ps1\ and open \http://localhost:5173\.
