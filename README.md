# ⚡ Ghost Engineer AI

**A substation maintenance assistant: AI-assisted transformer fault diagnosis from Dissolved Gas Analysis (DGA), an alert system whose action is chosen by a Q-learning agent and that sends the right department a prioritised message, a substation map with shutdown planning, maintenance priorities, field test entry and work orders that collect confirmed findings.**

Capstone project, CODED AI & Data Science bootcamp (graduation 10 December 2026).

🔗 **Live app:** https://ghost-engineer-ai-tvlqzlkfyxvsfsx4e6vubz.streamlit.app/

> Research prototype. It supports the engineer; it does not replace site procedures, the manufacturer's instructions or engineering judgement.

---

## The problem

Oil-filled power transformers produce gases when their insulation is stressed by heat or electrical discharges. Laboratories measure these gases (DGA), and engineers interpret them with classic methods such as the **Duval Triangle**. These methods have two weaknesses:

1. They assign a fault type from gas **ratios**, even when the gas **levels** are normal.
2. Many samples cannot be diagnosed at all (in our data, 44% of samples were "Undefined" or "Unidentifiable" by Duval).

## Research question

> Can a system that combines per-gas assessment against IEEE C57.104 with a machine-learning model identify the type of transformer fault, explain its probable cause, and give an answer for cases that the Duval Triangle cannot diagnose?

## How the system works

```
DGA sample (7 gases + O₂/N₂)
        │
        ▼
1. Oil type from O₂/N₂ (Sealed ≤ 0.2 < Free-breathing)
        │
        ▼
2. IEEE C57.104-2019 per-gas check → Normal / Elevated / High
        │
        ├── nothing elevated            → "No fault indication"
        ├── only CO / CO₂ elevated      → "Possible paper insulation degradation"
        ├── only H₂ elevated            → "Possible partial discharge"
        └── hydrocarbons elevated       → 3. Random Forest: Thermal or Electrical + confidence
        │
        ▼
4. Engineer guide: what to check next (sourced)
```

The IEEE layer works as a **gate**: the ML model has no "healthy" class and would answer "Thermal" with 100% confidence even for an all-zero sample, so it is only used when its gases are elevated.

## Data

- **Source:** public DGA dataset, Instituto Tecnológico de Costa Rica, Mendeley Data, DOI [10.17632/98f4z3f8tx.2](https://data.mendeley.com/datasets/98f4z3f8tx/2), licence **CC BY 4.0**.
- **Cleaning:** 1,866 rows → the second half was an exact copy without transformer IDs (dropped) → 933 rows → 296 repeated measurements of the same transformer removed → **637 samples, 105 transformers**.
- **Labels:** Duval Triangle diagnosis grouped into **Thermal** (T1, T2, T3) and **Electrical** (PD, D1, D2) → 345 labelled samples (305 Thermal, 40 Electrical). DT (mixed) and undiagnosable samples were kept for analysis, not for training.
- **IEEE limits:** 90th / 95th percentile tables of IEEE C57.104-2019 as published in Bustamante et al., *Energies* 2020, 13, 5891 (unknown-age column, since sample dates are not available).

## Method

- **Grouped evaluation:** split and 5-fold cross-validation **by transformer** (`StratifiedGroupKFold`), so the same transformer never appears in both training and test.
- **Metric:** macro-F1 (an "always Thermal" model already gets 89% accuracy).
- **Feature selection:** error analysis showed that CO and CO₂ (paper-insulation gases) made the model miss electrical faults, so the final model uses 5 gases: H₂, CH₄, C₂H₆, C₂H₄, C₂H₂.

## Results (5-fold grouped cross-validation, macro-F1)

| Model | Features | Macro-F1 |
|---|---|---|
| Dummy (always Thermal) | – | 0.469 |
| Random Forest | 7 gases | 0.779 ± 0.201 |
| Random Forest | 5 gases | 0.946 ± 0.066 |
| **Random Forest, tuned (max_depth=5) — final** | **5 gases** | **0.961** |
| XGBoost | 5 gases | 0.907 ± 0.120 |
| KNN (scaled) | 5 gases | 0.885 ± 0.052 |
| Soft voting (RF + XGBoost + KNN) | 5 gases | 0.933 ± 0.123 |
| MLP neural network (16, 8) | 5 gases | 0.941 ± 0.050 |

- Adding Duval percentages gave 0.996, but these are exactly Duval's inputs, so that model only reproduces Duval's rule (not used).
- Deep learning gave no advantage with 345 labelled samples.
- **Feature importance:** Acetylene 0.57, Ethylene 0.24, Methane 0.09 (the three Duval gases, 0.90 in total), Ethane 0.06, Hydrogen 0.04.
- **Cases Duval cannot diagnose:** all 80 flagged samples without a Duval diagnosis received an answer (49 ML fault type, 19 paper degradation, 12 partial discharge). These are suggestions; the dataset has no confirmed faults to verify them.

## The app

| Page | What it does |
|---|---|
| 🔔 **Alert system** | Scans every item, diagnoses, picks the action with the Q-table, sets the alarm level, routes to the right department, sends Telegram alerts and opens work orders |
| 📡 **SCADA feed (simulated)** | A new reading from an online DGA monitor arrives through SCADA and goes straight through the pipeline: IEEE check → Random Forest → Q-learning agent → alert |
| 🧠 **Q-learning policy** | The learned policy, a check against the exact optimum and a comparison with simple strategies |
| 🗺️ **Substation map** | 11 kV ring network coloured by alarm level; "what if we take this item out?" shows which loads stay supplied, move to the generator or UPS, or lose supply (N-1 check) |
| 📋 **Planned shutdown** | Checks one week's notice and working hours, lists who must be notified, writes the formal letter (Arabic + English) and sends the notice |
| 📊 **Maintenance priority** | Transparent risk score (condition + what the item feeds + age + time since last test) → where to go first |
| 🔁 **Work orders** | Open → In progress → Closed, escalation, and the technician's actual finding |
| 🔌 **Equipment pages** (QR) | Details, department, vendor, test history, 🧰 field test entry with safety steps, latest DGA with diagnosis, engineer guide and 🔍 "why did the model say this?" |
| **Manual DGA input** | Enter gas values and get the full assessment |

Built with Streamlit, SQLite, scikit-learn, Graphviz and the Telegram Bot API.

## Explainable AI

For every ML diagnosis the app shows how much each gas pushed this sample towards the answer (decision-path contributions of the Random Forest: the starting value plus the contributions equals the model's probability).

## Closing the loop

The public dataset has no confirmed faults: its labels come from the Duval Triangle. When a technician closes a work order, the app records what was actually found next to what the model or the rules said. Over time this builds the confirmed-fault data needed to retrain and validate the model.

## Q-learning maintenance decision

After the diagnosis, a reinforcement-learning agent must decide **what to do**. This decision is learned with tabular **Q-learning** (`q_agent.py`).

| | |
|---|---|
| **State** | fault type (paper degradation, partial discharge, thermal, electrical) × severity 1–4 × criticality (low / high) = 32 states |
| **Actions** | monitor · schedule maintenance · urgent inspection · shutdown (take the equipment out of service) |
| **Reward** | minus the cost of the action; **heavy penalty (−100, ×2 for high criticality)** when a fault is missed and the transformer fails; **light penalty (−5)** for an unnecessary outage (a shutdown at severity 1–2) |
| **Learning** | 400,000 simulated episodes (one month per step, up to 12 months); after each step `Q[s,a] ← Q[s,a] + α·(r + γ·max Q[s′] − Q[s,a])` |
| **Output** | `q_table.npy` (the Q-table) and `q_policy.csv` (the learned policy, readable) |

**Severity levels** (our scale, derived from the IEEE C57.104 screening in the app): 1 = one gas Elevated · 2 = two or more Elevated · 3 = any gas High · 4 = acetylene High or three or more gases High. **Criticality** comes from the substation map: high if taking the item out cuts loads or puts the critical loads on battery.

**Learned policy (summary):** severity 1 → mostly monitor (resample) · severity 2 → schedule maintenance (urgent inspection for high-criticality thermal/electrical faults) · severity 3 → urgent inspection, or shutdown for thermal/electrical · severity 4 → shutdown.

**Check:** the learned policy matches the exact optimum (value iteration on the same model) in 27 of 32 states; where it differs, the two best actions are near-ties. Average cost per episode in the simulation: Q-learning 8.4 · always monitor 71.5 · always shutdown 15.0 · simple rule "action = severity" 8.7.

⚠️ **The environment is simulated.** Failure and worsening probabilities and all costs are assumptions written at the top of `q_agent.py`, because no failure history is available. With real work-order history (the technicians' confirmed findings) they can be calibrated and the agent retrained.

## The alert system

An automated alert system that turns the app from a tool that waits to be asked into an assistant that notices problems and routes them.

```
Run alert scan
   │
   ▼
Scan every item: open test failures + latest DGA result
   │
   ▼
Q-learning decision (q_agent.py): fault type + severity 1–4 + criticality
   → monitor / schedule maintenance / urgent inspection / shutdown
   │
   ▼
Alarm level (rules from the sourced engineer guide; "shutdown" → Critical)
   🔴 Critical  e.g. acetylene High (active arcing), or a failed test marked "do not energize"
   🟠 Warning   other elevated gases or failed tests
   🔵 Info      failures already resolved by a retest
   │
   ▼
Route by equipment type → department (Transformers/HV, Low Voltage, UPS, Generators, HVAC, SCADA)
   │
   ▼
Short Telegram alert with the action (Arabic + English) + full details in the app:
problem, next steps, responsible engineer, maintenance vendor contact, tools to bring
```

- **Different sounds per level:** Critical alerts come from a separate bot set to an industrial alarm tone, Warning alerts use a normal tone, Info alerts are silent. The laptop also plays the alarm when a Critical item is found.
- The sending part is one function, so Telegram can be replaced by WhatsApp or a phone call without changing the rest of the system.
- The alert system reads the **recorded test results and DGA samples in the database**, not live sensors (no SCADA connection).

## How to run

**Online:** open the live app (link at the top). Telegram alerts work only where the secrets are set.

**On your computer** (Python 3.12 recommended, because the model was saved with scikit-learn 1.6.1):
```bash
git clone https://github.com/RawanAlallatti/ghost-engineer-ai.git
cd ghost-engineer-ai
pip install -r requirements.txt
cp .env.example .env        # then fill in your own Telegram values (optional)
streamlit run app_capstone.py
```
The app opens at http://localhost:8501. Without Telegram values everything works; alerts are only shown on screen.

**Retrain the Q-learning agent** (rewrites `q_table.npy` and `q_policy.csv`):
```bash
python q_agent.py
```

**Secrets:** no token is written in the code. The app reads `TELEGRAM_TOKEN`, `TELEGRAM_TOKEN_CRITICAL` and `TELEGRAM_CHAT_ID` from Streamlit Secrets (online) or from environment variables / a local `.env` file. `.env` is listed in `.gitignore`, so it is never uploaded.

## Ghost Engineer and SCADA

SCADA shows what is happening now (voltages, currents, breaker states, trips). Ghost Engineer covers what SCADA does not see: offline test and laboratory results (DGA, Megger, TTR), slow problems developing inside equipment, what they mean, what to do next and who should go. It complements SCADA; it does not replace it.

**How they connect:** some transformers carry an **online DGA monitor** that measures the gases every few hours and sends them to SCADA. The 📡 SCADA feed page simulates this: a new reading arrives, the Random Forest diagnoses the fault, the Q-learning agent decides the action, and the alert system notifies the department. In this prototype the feed is simulated (there is no connection to a real SCADA system).

## Privacy and security

- **People:** fictional names only; all demo alerts go to the author's own phone. In real use, alerts go to a department channel instead of personal numbers, and technicians' findings are used to improve the system, not to evaluate people.
- **Facility:** all equipment, locations and companies in the app are fictional. In real use, the app runs on the internal network with login and role-based access, because substation data is critical-infrastructure information.
- **Messages:** alerts contain only the level, equipment ID, department and a link; details stay inside the app.
- Bot tokens are kept in Streamlit Secrets, never in this repository.

⚠️ **All equipment, people, companies, contracts and contacts in the app are fictional.** No real facility data is used.

## Limitations

- Labels come from the Duval Triangle, not from confirmed internal inspections, so the model learns Duval-style diagnosis.
- Only 40 electrical samples, from 15 transformers; the data is 85% thermal, and the model tends to prefer "Thermal".
- Model confidence is agreement between trees, not the probability that a fault exists.
- No sample dates or failure records → the system **diagnoses** fault type; it does **not predict** future failures.
- IEEE limits are statistical and the age-specific limits could not be used.

## Future work

- Fault and gas-trend forecasting with time-stamped DGA data.
- External test on DGA data from other utilities.
- Review of the engineer guide by senior maintenance engineers.
- WhatsApp or phone-call alerts; searching for unknown maintenance vendors.

## Files

| File | Content |
|---|---|
| `app_capstone.py` | Streamlit app (decision rules, SQLite demo database, engineer guide, alert system) |
| `q_agent.py` | Q-learning maintenance decision: simulated environment, training, value-iteration check |
| `q_table.npy` | The trained Q-table (32 states × 4 actions) |
| `q_policy.csv` | The learned policy in a readable table |
| `ghost_rf.joblib` | Final Random Forest model (scikit-learn 1.6.1) |
| `ghost_critical_alarm_1.mp3` | Alarm sound for Critical alerts (made for this project) |
| `requirements.txt` | Python packages |
| `.env.example` | Names of the secret variables (no values) |
| `.gitignore` | Keeps `.env` and local files out of the repository |

## Author

Rawan Alallatti — Electrical Engineer
