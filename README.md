# Land Intelligence Platform

> Discovers land parcels and upcoming infrastructure catalysts, debates them with adversarial agents and ranks investment-grade acquisition opportunities.

![domain](https://img.shields.io/badge/domain-Real%20Estate-0A66C2)
![status](https://img.shields.io/badge/status-portfolio-555)
![license](https://img.shields.io/badge/license-MIT-blue)

**Domain:** Real Estate · Geospatial · Multi-agent systems  ·  **Topics:** `real-estate` `geospatial` `multi-agent` `investment-analysis` `fastapi`

---

## 1. Problem

Land value moves before infrastructure is built, but the signals (plans, tenders, zoning changes) are scattered across documents and maps. Investors screen opportunities by hand and miss most of them.

## 2. Approach

Shares the phased architecture of the biomethane planner, retargeted to real estate: discovery of parcels and catalysts, spatial and valuation heuristics (plot ratio, sales comparison), an adversarial agent tribunal and a financial model. Markets are configuration packs.

## 3. Architecture

```mermaid
flowchart TB
  UI[Web console] --> API[FastAPI orchestration]
  API --> D[Discovery: parcels + infrastructure catalysts]
  D --> V[Valuation heuristics + spatial metrics]
  V --> T[Adversarial agent tribunal]
  T --> R[Ranked opportunities + DCF]
  API --> DB[(PostgreSQL / PostGIS)]
  API --> K8s[Kubernetes manifests]
```

## 4. Key capabilities

- Parcel and infrastructure-catalyst discovery pipeline
- Valuation heuristics: zoning plot ratios, sales-comparison grids
- Adversarial multi-agent debate before ranking
- Market packs with an approval workflow
- Docker and Kubernetes deployment

## 5. Tech stack

Python · FastAPI · PostgreSQL/PostGIS · Next.js · Docker · Kubernetes · LLM agents

## 6. Quickstart

```bash
cp .env.example .env
docker compose up -d
pip install -r requirements.txt
make test
```

## 7. Project structure

| Path | Purpose |
|---|---|
| `src/` | Pipeline, agents, heuristics, valuation, API |
| `frontend/` | Web console |
| `config/` | Market packs and defaults |
| `k8s/` | Kubernetes manifests |
| `docs/` | Documentation |
| `tests/` | Tests |

## 8. Design decisions

- Reuse one spatial-intelligence core across domains (energy, real estate).
- Catalysts as first-class entities, not notes on a parcel.

## 9. Status & data policy

Advanced prototype. No client inputs or real market data included.

This repository is **data-agnostic**: it contains no client data, personal data, credentials or proprietary
datasets. Inputs are supplied by the user at runtime; see `.env.example` and the docs for expected formats.

## 10. Author & license

Built by **[Álvaro Vaquero Serantes](https://github.com/alvarovaqueroserantes)** — physicist turned AI solutions
engineer (AI FDE · AI Engineer · AI Solutions Architect).

License: MIT. See [LICENSE](LICENSE). Detailed legacy documentation: [`docs/overview.md`](docs/overview.md).
