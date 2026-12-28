# Credit Card Pickpocket Trap Detector

This project proposes an end-to-end, AI-enabled simulated banking environment designed to intercept these fraudulent transactions in real-time. The system ingests two distinct data streams: a high-frequency stream of global financial transactions, and a low-frequency, asynchronous stream of customer behavioral context (e.g., VPN/proxy use, new devices, login anomalies). An XGBoost classifier screens every transaction and routes it by risk score; an LLM agent investigates only the uncertain medium-score cases using the user’s history and context, and a timed user confirmation alert acts as the final safeguard. Together they make binding decisions that directly alter the simulated environment. 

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

Modern credit card fraud operations are distributed, high-speed, and technologically sophisticated. When bad actors acquire compromised card numbers, they orchestrate rapid, geographically distributed transactions before traditional banking systems can react. 
