# Credit Card Pickpocket Trap Detector

This project proposes an end-to-end, AI-enabled simulated banking environment designed to intercept fraudulent transactions in real-time. The system ingests two distinct data streams: a high-frequency stream of global financial transactions, and a low-frequency, asynchronous stream of customer behavioral context (e.g., GPS telemetry, device changes). An XGBoost classifier screens every transaction and routes it by risk score; an LLM agent investigates only the uncertain medium-score cases using the user’s history and context, and a timed user confirmation alert acts as the final safeguard. Together they make binding decisions that directly alter the simulated environment. 

> **Course project -- AI4CI.**

## Project documents

- [Full project proposal](docs/Project_AI4CI_slAI_team%20-%20updated.docx)
- [System design overview](docs/System%20design%20overview.pdf)
- [Architecture diagram](docs/fraud_detection_pipeline.drawio)
- [Data sources](docs/Data%20Sources%20-%20updated.docx)
- [Weekly timeline](docs/timetable%20-%20updated.docx)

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
We build a **closed-loop** simulator where an agent's cancel decision actually stops the
simulated attacker -- so we can measure not just detection accuracy but the real cost of
each decision (missed fraud, customer friction, support-queue load).
