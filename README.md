# Credit Card Pickpocket Trap Detector

An end-to-end, AI-enabled **simulated banking environment** that intercepts fraudulent
credit-card transactions in real time. An autonomous LLM-based agent acts as the lead
fraud investigator: it correlates two asynchronous data streams, orchestrates downstream
ML models to assess risk, and executes binding decisions (`ALLOW` / `CHALLENGE_OTP` /
`FREEZE_CARD`) that feed back into and alter the simulation -- closing the loop.

> **Course project -- AI4CI.**

## Project documents

- [Full project proposal](docs/Project_AI4CI_slAI_team%20-%20updated.docx)
- [System design overview](docs/System%20design%20overview.pdf)
- [Architecture diagram](docs/fraud_detection_pipeline.drawio)
- [Data sources](docs/Data%20Sources%20-%20updated.docx)
- [Weekly timeline](docs/timetable%20-%20updated.docx)
- [Progress Tracker](docs/AI4CI_Project_Tracker.xlsx)
---

## Team

| Name |
| --- |
| Magui Anca-Elena |
| Moisă Clementina-Ioana |
| Toda-Puiuleț Emanuela-Coralia |

---

## Why this project

Modern card fraud is distributed, high-speed and adaptive: once a card is compromised,
attackers fire rapid, geographically spread transactions before traditional systems react.
We build a **closed-loop** simulator where an agent's freeze decision actually stops the
simulated attacker -- so we can measure not just detection accuracy but the real cost of
each decision (missed fraud, customer friction, support-queue load).
