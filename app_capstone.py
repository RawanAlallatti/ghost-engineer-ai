"""
Ghost Engineer AI - Transformer DGA diagnosis + equipment pages (research prototype)
Files needed in the repo: app_capstone.py, ghost_rf.joblib, requirements.txt

Open an equipment page with a link like:  https://<your-app>.streamlit.app/?id=TR-01
All equipment and test records below are FICTIONAL DEMO DATA.
"""
import sqlite3
from datetime import date, datetime, time, timedelta

import os

import joblib
import numpy as np
import pandas as pd
import requests
import streamlit as st

import q_agent as qa

# ---------------------------------------------------------------
# 1) Settings (copied from the capstone notebook)
# ---------------------------------------------------------------
GAS_COLUMNS = ["Hydrogen", "Methane", "Ethane", "Ethylene",
               "Acetylene", "Carbon Monoxide", "Carbon Dioxide"]
GASES_5 = ["Hydrogen", "Methane", "Ethane", "Ethylene", "Acetylene"]   # model inputs
HYDROCARBONS = ["Methane", "Ethane", "Ethylene", "Acetylene"]
PAPER_GASES = ["Carbon Monoxide", "Carbon Dioxide"]

FORMULA = {"Hydrogen": "H₂", "Methane": "CH₄", "Ethane": "C₂H₆", "Ethylene": "C₂H₄",
           "Acetylene": "C₂H₂", "Carbon Monoxide": "CO", "Carbon Dioxide": "CO₂"}

# IEEE C57.104-2019 limits, unknown age (Bustamante et al., Energies 2020, Tables 1 and 2)
LIMITS = {
    "Sealed": {
        "p90": {"Hydrogen": 80, "Methane": 90, "Ethane": 90, "Ethylene": 50,
                "Acetylene": 1, "Carbon Monoxide": 900, "Carbon Dioxide": 9000},
        "p95": {"Hydrogen": 200, "Methane": 150, "Ethane": 175, "Ethylene": 100,
                "Acetylene": 2, "Carbon Monoxide": 1100, "Carbon Dioxide": 12500},
    },
    "Free-breathing": {
        "p90": {"Hydrogen": 40, "Methane": 20, "Ethane": 15, "Ethylene": 50,
                "Acetylene": 2, "Carbon Monoxide": 500, "Carbon Dioxide": 5000},
        "p95": {"Hydrogen": 90, "Methane": 50, "Ethane": 40, "Ethylene": 100,
                "Acetylene": 7, "Carbon Monoxide": 600, "Carbon Dioxide": 7000},
    },
}

DB_PATH = "ghost_demo.db"

# ---------------------------------------------------------------
# Engineer action guide (from the project's sourced maintenance guide).
# Supports the engineer; does not replace site procedures or the manufacturer's instructions.
# ---------------------------------------------------------------
GUIDE = {
    "No fault indication": [
        "Continue the routine DGA sampling schedule (IEEE C57.104-2019, Status 1).",
    ],
    "Thermal": [
        "Resample the oil to confirm the result before acting (IEEE C57.104-2019, Status 2).",
        "Typical causes: bad connections in leads or the tap changer, stray current paths or stray magnetic flux.",
        "In service: IR thermography under load to find hot spots and bad connections.",
        "Out of service: winding (DC) resistance, turns ratio (TTR), short-circuit impedance, power factor / tan δ.",
    ],
    "Electrical": [
        "Acetylene indicates high-energy arcing, the most severe condition. Even low levels need attention.",
        "Resample weekly to check whether acetylene is still being produced.",
        "If acetylene keeps increasing, there is an active internal arc: plan to take the transformer out of service.",
        "Follow-up tests: insulation resistance (Megger), power factor / capacitance, turns ratio (TTR), winding resistance, FRA.",
    ],
    "Possible partial discharge (H2 elevated)": [
        "Resample the oil to confirm the result (IEEE C57.104-2019, Status 2).",
        "Follow-up: partial discharge measurement and localisation; power factor / capacitance tests.",
        "Note: hydrogen can also come from other sources, so confirm before acting.",
    ],
    "Possible paper insulation degradation": [
        "First check the sampling: air exposure or an air bubble can raise CO₂.",
        "Check the CO₂/CO ratio: between 3 and 10 is usual; outside this range suggests excessive paper degradation.",
        "Confirm with furan analysis (2-furaldehyde, ASTM D5837): furans come only from paper degradation.",
    ],
}
GUIDE_SOURCES = ("Sources: IEEE C57.104-2019 status levels; Zhang, IEEE Electrical Insulation Magazine 2008; "
                 "Reinhausen condition assessment basics; Munich Re HSB; KIT IEH; IEC TR 62874. "
                 "Draft guide, to be reviewed by a senior maintenance engineer.")



# ---------------------------------------------------------------
# Agent settings (FICTIONAL demo people and companies)
# ---------------------------------------------------------------
APP_URL = "https://ghost-engineer-ai-tvlqzlkfyxvsfsx4e6vubz.streamlit.app/"

# Equipment ID prefix -> department
DEPARTMENTS = {"TR": "Transformers / HV", "SWG": "Transformers / HV", "LVP": "Low Voltage",
               "UPS": "UPS", "GEN": "Generators", "AC": "HVAC", "RTU": "SCADA"}

# Department -> responsible engineer (demo names; in real use: a department channel, see Privacy)
ENGINEERS = {"Transformers / HV": "Eng. Abdullah Khaled (Ext. 4101)",
             "Low Voltage": "Eng. Noura Fahad (Ext. 4102)",
             "UPS": "Eng. Yousef Salem (Ext. 4103)",
             "Generators": "Eng. Hamad Nasser (Ext. 4104)",
             "HVAC": "Eng. Maryam Adel (Ext. 4105)",
             "SCADA": "Eng. Khaled Saad (Ext. 4106)"}

# Equipment -> maintenance vendor and contact (FICTIONAL companies; .example addresses reach no one)
VENDORS = {
    "TR-01": ("Trafora Service Center", "Contract MC-2025-014 · service@trafora.example"),
    "TR-02": ("Trafora Service Center", "Contract MC-2025-014 · service@trafora.example"),
    "TR-03": ("Trafora Service Center", "Contract MC-2025-014 · service@trafora.example"),
    "TR-04": ("Trafora Service Center", "Contract MC-2025-014 · service@trafora.example"),
    "TR-05": ("Trafora Service Center", "Contract MC-2025-014 · service@trafora.example"),
    "SWG-01": ("Kumetra Switchgear Services", "Contract MC-2024-031 · support@kumetra.example"),
    "SWG-02": ("Kumetra Switchgear Services", "Contract MC-2024-031 · support@kumetra.example"),
    "SWG-03": ("Kumetra Switchgear Services", "Contract MC-2024-031 · support@kumetra.example"),
    "LVP-01": ("Lumivolt Panels", "Contract MC-2025-002 · care@lumivolt.example"),
    "UPS-01": ("Arcenta Power Systems", "Contract MC-2026-007 · ups@arcenta.example"),
    "GEN-01": ("Dunegen Generators", "Contract MC-2023-019 · field@dunegen.example"),
}

# Problem -> tools to bring (draft; Rawan reviews and completes from field experience)
TOOLS = {
    "Electrical": ["Oil sampling kit", "Insulation resistance tester (Megger)", "TTR set", "Winding resistance meter"],
    "Thermal": ["Thermal (IR) camera", "Oil sampling kit", "Winding resistance meter"],
    "Possible partial discharge (H2 elevated)": ["Oil sampling kit", "Partial discharge detector"],
    "Possible paper insulation degradation": ["Oil sampling kit (sample for furan analysis)"],
    "Turns ratio": ["TTR set", "Winding resistance meter", "Oil sampling kit"],
    "Insulation resistance": ["Insulation resistance tester (Megger)", "Cleaning and drying kit"],
    "VCB trip test": ["Circuit breaker timer / analyser", "Mechanism lubrication kit"],
    "Battery discharge test": ["Battery analyser / load bank", "Multimeter"],
}
ALWAYS_BRING = ["PPE", "Permit to work"]

LEVEL_ORDER = {"critical": 0, "warning": 1, "info": 2}
LEVEL_LABEL = {"critical": "🔴 CRITICAL", "warning": "🟠 WARNING", "info": "🔵 INFO"}
LEVEL_AR = {"critical": "🔴 حرج", "warning": "🟠 تنبيه", "info": "🔵 معلومة"}

# ---------------------------------------------------------------
# 2) Demo database (FICTIONAL data, realistic Kuwait 11 kV / 433 V, 50 Hz system)
# ---------------------------------------------------------------
EQUIPMENT = [
    # equipment_id, equipment_type, manufacturer, manufacture_year, location, phases
    ("TR-01", "Distribution transformer 11/0.433 kV, 1000 kVA, ONAN", "Trafora", 2012, "Substation S1", 3),
    ("TR-02", "Distribution transformer 11/0.433 kV, 1500 kVA, ONAN", "Trafora", 2008, "Substation S2", 3),
    ("TR-03", "Distribution transformer 11/0.433 kV, 1000 kVA, ONAN", "Trafora", 2016, "Substation S3", 3),
    ("TR-04", "Distribution transformer 11/0.433 kV, 1500 kVA, ONAN", "Trafora", 2019, "Substation S3", 3),
    ("TR-05", "Distribution transformer 11/0.433 kV, 1000 kVA, ONAN", "Trafora", 2005, "Substation S2", 3),
    ("SWG-01", "11 kV switchgear (VCB panel)", "Kumetra", 2012, "Substation S1", 3),
    ("SWG-02", "11 kV switchgear (VCB panel)", "Kumetra", 2008, "Substation S2", 3),
    ("SWG-03", "11 kV switchgear (VCB panel)", "Kumetra", 2016, "Substation S3", 3),
    ("LVP-01", "LV distribution panel 433 V", "Lumivolt", 2015, "Substation S1", 3),
    ("UPS-01", "UPS 60 kVA with battery bank", "Arcenta", 2017, "Substation S1", 3),
    ("GEN-01", "Diesel generator 500 kVA, 433 V", "Dunegen", 2010, "Substation S2", 3),
]

TEST_RESULTS = [
    # equipment_id, test_date, test_type, result, notes
    ("TR-01", "2026-03-10", "Insulation resistance (Megger), HV-LV", "Pass", ""),
    ("TR-01", "2026-03-10", "Turns ratio (TTR), expected ≈ 25.4", "Pass", ""),
    ("TR-02", "2026-02-18", "Insulation resistance (Megger), HV-LV", "Pass", ""),
    ("TR-03", "2026-04-12", "Insulation resistance (Megger), HV-LV", "Pass", ""),
    ("TR-04", "2026-01-25", "Insulation resistance (Megger), HV-LV", "Pass", ""),
    ("TR-04", "2026-01-25", "Turns ratio (TTR), expected ≈ 25.4", "Pass", ""),
    ("TR-05", "2026-06-08", "Insulation resistance (Megger), HV-LV", "Pass", ""),
    ("TR-05", "2026-06-08", "Turns ratio (TTR), expected ≈ 25.4", "Fail",
     "Ratio outside ±0.5% of nameplate on one phase: possible shorted turns or wrong tap position. Check tap position, repeat TTR, measure winding resistance, take an oil sample for DGA. Do not energize until the cause is found."),
    ("SWG-01", "2026-04-02", "VCB trip test (operating time)", "Fail",
     "Operating time above the manufacturer limit: check the operating mechanism (lubrication, springs, trip coil and its supply), adjust, then repeat the trip test. Do not return to service before a Pass."),
    ("SWG-01", "2026-04-09", "VCB trip test (operating time), retest after maintenance", "Pass", "Within manufacturer limit after maintenance."),
    ("LVP-01", "2026-05-20", "Insulation resistance (Megger)", "Fail",
     "Low insulation resistance on one outgoing circuit: isolate the circuit, inspect for moisture, dust or cable damage, clean and dry, then repeat the Megger test. Do not energize before a Pass."),
    ("LVP-01", "2026-05-27", "Insulation resistance (Megger), retest after cleaning", "Pass", "Acceptable after cleaning and drying."),
    ("UPS-01", "2026-10-05", "Battery discharge test", "Fail",
     "Backup time below the required duration: check battery blocks (voltage, internal resistance), replace weak blocks, then repeat the discharge test."),
    ("GEN-01", "2026-11-02", "Monthly load run test", "Pass", ""),
    ("SWG-02", "2026-03-18", "VCB trip test (operating time)", "Pass", ""),
    ("SWG-03", "2026-05-11", "VCB trip test (operating time)", "Pass", ""),
]

DGA_SAMPLES = [
    # equipment_id, sample_date, H2, CH4, C2H6, C2H4, C2H2, CO, CO2, O2, N2  (ppm, demo values)
    ("TR-01", "2026-09-15", 30, 10, 5, 8, 20, 300, 2500, 15000, 50000),     # Acetylene high -> ML (arcing?)
    ("TR-02", "2026-08-20", 25, 10, 8, 5, 0, 950, 6000, 1000, 40000),       # only CO elevated -> paper
    ("TR-03", "2026-07-30", 150, 15, 10, 5, 0, 400, 3000, 1500, 45000),     # only H2 elevated -> partial discharge
    ("TR-04", "2026-07-30", 20, 8, 6, 4, 0, 250, 2000, 16000, 52000),       # all normal -> no fault
    ("TR-05", "2026-06-15", 20, 60, 30, 120, 0, 450, 4000, 14000, 50000),   # CH4, C2H6, C2H4 high -> ML (thermal?)
]


def build_database():
    """Create the SQLite tables and fill them with the demo data (safe to run every time)."""
    con = sqlite3.connect(DB_PATH)
    cur = con.cursor()
    for table in ["dga_samples", "test_results", "equipment"]:
        cur.execute(f"DROP TABLE IF EXISTS {table}")
    cur.execute("""CREATE TABLE IF NOT EXISTS equipment (
        equipment_id TEXT PRIMARY KEY, equipment_type TEXT, manufacturer TEXT,
        manufacture_year INTEGER, location TEXT, phases INTEGER)""")
    cur.execute("""CREATE TABLE IF NOT EXISTS test_results (
        test_id INTEGER PRIMARY KEY AUTOINCREMENT, equipment_id TEXT, test_date TEXT,
        test_type TEXT, result TEXT, notes TEXT,
        FOREIGN KEY (equipment_id) REFERENCES equipment(equipment_id))""")
    cur.execute("""CREATE TABLE IF NOT EXISTS dga_samples (
        sample_id INTEGER PRIMARY KEY AUTOINCREMENT, equipment_id TEXT, sample_date TEXT,
        Hydrogen REAL, Methane REAL, Ethane REAL, Ethylene REAL, Acetylene REAL,
        "Carbon Monoxide" REAL, "Carbon Dioxide" REAL, Oxygen REAL, Nitrogen REAL,
        FOREIGN KEY (equipment_id) REFERENCES equipment(equipment_id))""")

    cur.execute("DROP TABLE IF EXISTS work_orders")
    cur.execute("""CREATE TABLE work_orders (
        wo_id INTEGER PRIMARY KEY AUTOINCREMENT, equipment_id TEXT, level TEXT, department TEXT,
        engineer TEXT, problem TEXT, created TEXT, status TEXT, model_diagnosis TEXT,
        actual_finding TEXT, closed TEXT)""")
    cur.executemany("INSERT INTO equipment VALUES (?, ?, ?, ?, ?, ?)", EQUIPMENT)
    cur.executemany("INSERT INTO test_results (equipment_id, test_date, test_type, result, notes) "
                    "VALUES (?, ?, ?, ?, ?)", TEST_RESULTS)
    cur.executemany("""INSERT INTO dga_samples (equipment_id, sample_date, Hydrogen, Methane, Ethane,
        Ethylene, Acetylene, "Carbon Monoxide", "Carbon Dioxide", Oxygen, Nitrogen)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""", DGA_SAMPLES)
    con.commit()
    con.close()


@st.cache_resource
def init_database():
    """Build the demo database once per server start, so field entries and work orders are kept
    while the app runs (demo: they reset when the app restarts)."""
    build_database()
    return True


def execute(sql, params=()):
    con = sqlite3.connect(DB_PATH)
    con.execute(sql, params)
    con.commit()
    con.close()


def query(sql, params=()):
    con = sqlite3.connect(DB_PATH)
    df = pd.read_sql_query(sql, con, params=params)
    con.close()
    return df


# ---------------------------------------------------------------
# 3) Diagnosis logic (same rules as the notebook, no Streamlit inside)
# ---------------------------------------------------------------
def oil_type_from_ratio(oxygen, nitrogen):
    """O2/N2 <= 0.2 -> Sealed, otherwise Free-breathing."""
    ratio = oxygen / nitrogen
    return ("Sealed" if ratio <= 0.2 else "Free-breathing"), ratio


def gas_status(gases, oil_type):
    """Normal / Elevated / High for each gas, against the IEEE limits."""
    status = {}
    for gas in GAS_COLUMNS:
        p90 = LIMITS[oil_type]["p90"][gas]
        p95 = LIMITS[oil_type]["p95"][gas]
        if gases[gas] > p95:
            status[gas] = "High"
        elif gases[gas] > p90:
            status[gas] = "Elevated"
        else:
            status[gas] = "Normal"
    return status


def diagnose(gases, status, model):
    """The 4 rules of the decision function."""
    elevated = [g for g in GAS_COLUMNS if status[g] != "Normal"]

    # Rule 1: nothing elevated -> do not call the model
    if len(elevated) == 0:
        return {"App Result": "No fault indication", "ML Type": None, "Confidence": None}

    # Rule 2: only CO / CO2 elevated
    if all(g in PAPER_GASES for g in elevated):
        return {"App Result": "Possible paper insulation degradation", "ML Type": None, "Confidence": None}

    # Rule 3: H2 elevated, all 4 hydrocarbons Normal
    if "Hydrogen" in elevated and not any(g in elevated for g in HYDROCARBONS):
        return {"App Result": "Possible partial discharge (H2 elevated)", "ML Type": None, "Confidence": None}

    # Rule 4: call the ML model
    x = pd.DataFrame([{g: float(gases[g]) for g in GASES_5}])
    ml_type = model.predict(x)[0]
    confidence = model.predict_proba(x).max()
    return {"App Result": "ML diagnosis", "ML Type": str(ml_type), "Confidence": round(float(confidence), 2)}



# ---------------------------------------------------------------
# Alert system: scan the station, decide the alarm level, route, send
# ---------------------------------------------------------------
def department_of(equipment_id):
    return DEPARTMENTS.get(equipment_id.split("-")[0], "Unknown")


def open_and_resolved_fails(tests):
    """Return (open fails, resolved fails) from a test history table."""
    open_f, resolved = [], []
    for _, t in tests[tests["Result"] == "Fail"].iterrows():
        base = t["Test"].split(",")[0].split(" (")[0]
        later_pass = tests[(tests["Date"] > t["Date"]) & (tests["Result"] == "Pass") &
                           (tests["Test"].str.startswith(base))]
        (resolved if not later_pass.empty else open_f).append(t)
    return open_f, resolved


# ---------------------------------------------------------------
# Q-learning decision (see q_agent.py)
# ---------------------------------------------------------------
FAULT_TYPE_INDEX = {"Possible paper insulation degradation": 0, "Possible partial discharge (H2 elevated)": 1,
                    "Thermal": 2, "Electrical": 3}


@st.cache_resource
def load_q_table():
    """Load the trained Q-table (q_table.npy). If it is missing, train it once so the app never breaks."""
    try:
        return qa.load("q_table.npy")
    except Exception:
        Q, _ = qa.train()
        return Q


def is_high_criticality(equipment_id):
    """High criticality = taking this item out cuts loads or puts the critical loads on battery (substation map)."""
    if equipment_id not in {n for a, b, _ in LINKS for n in (a, b)}:
        return False
    rows, _, lost = outage_impact(equipment_id)
    return bool(lost) or any("battery only" in r["State"] for r in rows)


def q_decision(result, status, high_criticality):
    """After the diagnosis: fault type + severity + criticality -> the Q-table's action (or None if no fault)."""
    key = result["ML Type"] if result["App Result"] == "ML diagnosis" else result["App Result"]
    if key not in FAULT_TYPE_INDEX:
        return None
    fault, severity, crit = FAULT_TYPE_INDEX[key], qa.severity_level(status), int(high_criticality)
    action = qa.decide(load_q_table(), fault, severity, crit)
    return {"fault": qa.FAULT_TYPES[fault], "severity": severity, "criticality": qa.CRITICALITIES[crit],
            "action": qa.ACTIONS[action], "action_ar": qa.ACTIONS_AR[action]}


def scan_station(model):
    """Look at every equipment and return one finding per equipment that needs attention."""
    findings = []
    for eq_id in query("SELECT equipment_id FROM equipment")["equipment_id"]:
        problems, tools, levels = [], [], []
        decision = None

        # a) test results
        tests = query("SELECT test_date AS Date, test_type AS Test, result AS Result, notes AS Notes "
                      "FROM test_results WHERE equipment_id = ? ORDER BY test_date", (eq_id,))
        open_f, resolved = open_and_resolved_fails(tests)
        for t in open_f:
            base = t["Test"].split(",")[0].split(" (")[0]
            danger = "Do not energize" in t["Notes"] or "Do not return to service" in t["Notes"]
            levels.append("critical" if danger else "warning")
            problems.append(f"{t['Test']} FAILED on {t['Date']}. {t['Notes']}")
            tools += TOOLS.get(base, [])
        for t in resolved:
            levels.append("info")
            problems.append(f"{t['Test']} failed on {t['Date']} but passed on retest.")

        # b) latest DGA sample (transformers only)
        dga = query("SELECT * FROM dga_samples WHERE equipment_id = ? ORDER BY sample_date DESC, sample_id DESC", (eq_id,))
        if not dga.empty:
            d = dga.iloc[0]
            gases = {g: float(d[g]) for g in GAS_COLUMNS}
            oil_type, _ = oil_type_from_ratio(d["Oxygen"], d["Nitrogen"])
            status = gas_status(gases, oil_type)
            result = diagnose(gases, status, model)
            if result["App Result"] != "No fault indication":
                key = result["ML Type"] if result["App Result"] == "ML diagnosis" else result["App Result"]
                # Acetylene High = active arcing, the most severe DGA condition (engineer guide)
                levels.append("critical" if status["Acetylene"] == "High" else "warning")
                text = (f"Possible {key} fault ({result['Confidence']:.0%} model confidence)"
                        if result["App Result"] == "ML diagnosis" else key)
                elevated = ", ".join(FORMULA[g] for g in GAS_COLUMNS if status[g] != "Normal")
                problems.append(f"DGA {d['sample_date']}: {text}. Elevated: {elevated}.")
                tools += TOOLS.get(key, [])
                decision = q_decision(result, status, is_high_criticality(eq_id))
                if decision:
                    problems.append(f"🧠 Q-learning decision: {decision['action']} (fault: {decision['fault']}, "
                                    f"severity {decision['severity']}, {decision['criticality'].lower()} criticality).")
                    if decision["action"] == "Shutdown":
                        levels.append("critical")          # the learned policy can raise the alarm level

        if problems:
            level = min(levels, key=lambda lv: LEVEL_ORDER[lv])
            dept = department_of(eq_id)
            vendor, contact = VENDORS.get(eq_id, ("Not in directory", "-"))
            findings.append({
                "equipment_id": eq_id, "level": level, "department": dept,
                "engineer": ENGINEERS.get(dept, "-"), "vendor": vendor, "contact": contact,
                "problems": problems, "decision": decision,
                "tools": list(dict.fromkeys(tools)) + (ALWAYS_BRING if level != "info" else []),
            })
    return sorted(findings, key=lambda f: LEVEL_ORDER[f["level"]])


def alert_text(f):
    """Short alert (privacy): no problem details or location in the message, only a link."""
    link = f"{APP_URL}?id={f['equipment_id']}"
    return (f"{LEVEL_LABEL[f['level']]} | {f['equipment_id']}\n"
            f"{LEVEL_AR[f['level']]} | {f['equipment_id']}\n"
            f"Dept / القسم: {f['department']}\n"
            + (f"Action / الإجراء: {f['decision']['action']} / {f['decision']['action_ar']}\n" if f.get("decision") else "")
            + f"Open Ghost Engineer for details / افتح التطبيق للتفاصيل:\n{link}")


def get_secret(name):
    """Secrets are never written in the code. Order: Streamlit Secrets (cloud) -> environment variable
    (a local .env file is loaded if python-dotenv is installed; .env is listed in .gitignore)."""
    try:
        return st.secrets[name]
    except Exception:
        pass
    try:
        from dotenv import load_dotenv
        load_dotenv()
    except ImportError:
        pass
    return os.environ.get(name)


def send_alert(text, level):
    """Send one Telegram message. Swap only this function to use WhatsApp or a phone call later."""
    token = get_secret("TELEGRAM_TOKEN_CRITICAL" if level == "critical" else "TELEGRAM_TOKEN")
    chat_id = get_secret("TELEGRAM_CHAT_ID")
    if not token or not chat_id:
        return False
    url = f"https://api.telegram.org/bot{token}/sendMessage"
    try:
        r = requests.post(url, data={"chat_id": chat_id, "text": text,
                                     "disable_notification": level == "info"}, timeout=10)
        return bool(r.json().get("ok"))
    except Exception:
        return False


def agent_page(model):
    st.subheader("🔔 Maintenance alert system")
    st.caption("Reads the recorded test results and DGA samples in the database (not live sensors), "
               "asks the Q-learning agent for the action, decides the alarm level, finds the responsible department "
               "and sends a short alert.")
    send = st.checkbox("Send Telegram alerts", value=True)
    if not st.button("Run alert scan", type="primary", width="stretch"):
        return

    findings = scan_station(model)
    if not findings:
        st.success("✅ No equipment needs attention.")
        return

    n_crit = sum(f["level"] == "critical" for f in findings)
    if n_crit:
        st.error(f"🚨 {n_crit} CRITICAL item(s): attend now.")
        try:
            st.audio("ghost_critical_alarm_1.mp3", autoplay=True)
        except Exception:
            pass

    new_wo = create_work_orders(findings)
    if new_wo:
        st.info(f"🔁 {new_wo} new work order(s) created (see the Work orders page).")

    summary = pd.DataFrame([{"Level": LEVEL_LABEL[f["level"]], "Equipment": f["equipment_id"],
                             "Q-learning action": f["decision"]["action"] if f.get("decision") else "-",
                             "Department": f["department"], "Engineer": f["engineer"]} for f in findings])
    st.dataframe(summary, hide_index=True, width="stretch")

    for f in findings:
        with st.expander(f"{LEVEL_LABEL[f['level']]}  {f['equipment_id']}  ({f['department']})",
                         expanded=f["level"] == "critical"):
            st.markdown("**Problems:**\n" + "\n".join(f"- {p}" for p in f["problems"]))
            st.markdown(f"**Responsible:** {f['engineer']}, {f['department']}  \n"
                        f"**Maintenance vendor:** {f['vendor']}, {f['contact']}")
            if f["tools"]:
                st.markdown("**🧰 Bring:** " + ", ".join(f["tools"]))
            st.link_button("Open equipment page", f"?id={f['equipment_id']}")

    if send:
        sent = [send_alert(alert_text(f), f["level"]) for f in findings]
        if all(sent):
            st.success(f"📱 {len(sent)} alert(s) sent to Telegram.")
        elif any(sent):
            st.warning(f"📱 {sum(sent)} of {len(sent)} alerts sent. Check the bots and secrets.")
        else:
            st.warning("📱 Telegram not configured or not reachable: alerts shown here only. "
                       "Add TELEGRAM_TOKEN, TELEGRAM_TOKEN_CRITICAL and TELEGRAM_CHAT_ID to the app Secrets.")



# ---------------------------------------------------------------
# Substation network (FICTIONAL demo layout, generic design)
# 11 kV ring: Incomer A - S1 - S2 - S3 - Incomer B; radial transformers; LV with generator changeover and UPS
# ---------------------------------------------------------------
SOURCES = ["INC-A", "INC-B"]          # normal supply
STANDBY = ["GEN-01"]                  # standby supply (changeover on LVP-01)
RING = ["INC-A", "SWG-01", "SWG-02", "SWG-03", "INC-B"]
LINKS = [  # (from, to, kind)
    ("INC-A", "SWG-01", "ring"), ("SWG-01", "SWG-02", "ring"), ("SWG-02", "SWG-03", "ring"), ("SWG-03", "INC-B", "ring"),
    ("SWG-01", "TR-01", "feeder"), ("SWG-02", "TR-02", "feeder"), ("SWG-02", "TR-05", "feeder"),
    ("SWG-03", "TR-03", "feeder"), ("SWG-03", "TR-04", "feeder"),
    ("TR-01", "LVP-01", "feeder"), ("GEN-01", "LVP-01", "standby"),
    ("LVP-01", "UPS-01", "feeder"), ("UPS-01", "LOAD-CRIT", "feeder"), ("LVP-01", "LOAD-CRIT", "bypass"),
    ("LVP-01", "LOAD-S1", "feeder"), ("TR-02", "LOAD-S2A", "feeder"), ("TR-05", "LOAD-S2B", "feeder"),
    ("TR-03", "LOAD-S3A", "feeder"), ("TR-04", "LOAD-S3B", "feeder"),
]
LOADS = {"LOAD-CRIT": "Critical loads (IT, control) via UPS", "LOAD-S1": "Lighting and HVAC, S1",
         "LOAD-S2A": "General loads, S2-A", "LOAD-S2B": "General loads, S2-B",
         "LOAD-S3A": "General loads, S3-A", "LOAD-S3B": "General loads, S3-B"}
NODE_LABEL = {"INC-A": "Incomer A\\n11 kV", "INC-B": "Incomer B\\n11 kV"}

# Planned outage rules (from Rawan's field practice; generic department names, demo)
NOTICE_DAYS = 7                        # notify the affected departments one week before
WORK_START, WORK_END = time(7, 0), time(15, 0)   # official working hours (demo setting, adjust)
LOAD_OWNERS = {"LOAD-CRIT": "IT and control systems", "LOAD-S1": "Building services",
               "LOAD-S2A": "Operations department", "LOAD-S2B": "Operations department",
               "LOAD-S3A": "Operations department", "LOAD-S3B": "Operations department"}
ALWAYS_NOTIFY = ["Engineering department", "Planning and follow-up department", "Control room"]


def reachable(starts, out_of_service, use_bypass=True):
    """Nodes that can be reached from the start nodes without passing the item taken out.
    Ring cables work both ways; feeders, standby and bypass only downstream."""
    seen, stack = set(), [n for n in starts if n != out_of_service]
    while stack:
        n = stack.pop()
        if n in seen:
            continue
        seen.add(n)
        for a, b, kind in LINKS:
            if kind == "bypass" and not use_bypass:
                continue
            for x, y in ([(a, b), (b, a)] if kind == "ring" else [(a, b)]):
                if x == n and y != out_of_service and y not in seen:
                    stack.append(y)
    return seen


def outage_impact(out):
    """What happens to each load if 'out' is taken out of service."""
    normal = reachable(SOURCES, out)
    with_gen = reachable(SOURCES + STANDBY, out)
    ups_ok = "UPS-01" in with_gen and out != "UPS-01"
    rows = []
    for load, name in LOADS.items():
        if load == "LOAD-CRIT":
            if out == "UPS-01" and load in normal:
                state = "🟠 Supplied through UPS bypass, no battery protection"
            elif "UPS-01" in normal and ups_ok:
                state = "🟢 Supplied (UPS online)"
            elif ups_ok:
                state = "🟡 On generator through UPS (battery covers the changeover)"
            else:
                state = "🔴 UPS battery only, limited time"
        elif load in normal:
            state = "🟢 Supplied"
        elif load in with_gen:
            state = "🟡 On generator (standby)"
        else:
            state = "🔴 No supply"
        rows.append({"Load": name, "State": state})

    notes = []
    if out in RING:
        notes.append("⚠️ The 11 kV ring is open: the remaining substations are fed from one side only. "
                     "Another fault now could cut supply (no N-1 backup). Keep this shutdown short.")
    if out == "GEN-01":
        notes.append("⚠️ No standby generator for LVP-01 during this work.")
    if out == "UPS-01":
        notes.append("⚠️ Critical loads have no battery protection while the UPS is on bypass.")
    lost = [r["Load"] for r in rows if r["State"].startswith("🔴")]
    return rows, notes, lost


def network_dot(out, levels):
    """Graphviz drawing of the network, coloured by the alert system's alarm level."""
    color = {"critical": "#e8251a", "warning": "#f28c28", "info": "#3b82f6", None: "#2e9e5b"}
    normal = reachable(SOURCES, out)
    with_gen = reachable(SOURCES + STANDBY, out)
    lines = ['digraph G {', 'rankdir=TB; bgcolor="transparent"; nodesep=0.35; ranksep=0.45;',
             'node [shape=box style="rounded,filled" fontname="Helvetica" fontsize=11 fontcolor="white"];',
             'edge [color="#888888" arrowsize=0.6];']
    nodes = {n for a, b, _ in LINKS for n in (a, b)}
    for n in sorted(nodes):
        if n in LOADS:
            on = n in normal or n in with_gen
            label = LOADS[n].replace(", ", "\\n").replace(" via UPS", "\\nvia UPS")
            lines.append(f'"{n}" [label="{label}" shape=note fillcolor="{"#5b6770" if on else "#b9c0c6"}"];')
        elif n == out:
            lines.append(f'"{n}" [label="{n}\\nOUT OF SERVICE" fillcolor="#9aa3ab" style="rounded,filled,dashed"];')
        else:
            label = NODE_LABEL.get(n, n)
            shape = "ellipse" if n in SOURCES else ("circle" if n in STANDBY else "box")
            lines.append(f'"{n}" [label="{label}" shape={shape} fillcolor="{color[levels.get(n)]}"];')
    for a, b, kind in LINKS:
        style = {"ring": 'penwidth=2.2 color="#444444" dir=none',
                 "standby": 'style=dashed label=" standby" fontsize=9',
                 "bypass": 'style=dotted label=" bypass" fontsize=9'}.get(kind, "")
        lines.append(f'"{a}" -> "{b}" [{style}];')
    lines.append('{rank=same; "INC-A"; "SWG-01"; "SWG-02"; "SWG-03"; "INC-B";}')
    lines.append("}")
    return "\n".join(lines)



def outage_planner(out, rows, notes):
    """Plan a maintenance shutdown: checks, who to notify, formal letter, notice."""
    st.markdown("### 📋 Plan this shutdown")
    c1, c2 = st.columns(2)
    day = c1.date_input("Date", value=date.today() + timedelta(days=NOTICE_DAYS))
    start = c2.time_input("Start time", value=time(16, 0))
    c3, c4 = st.columns(2)
    hours = c3.number_input("Duration (hours)", min_value=0.5, max_value=72.0, value=4.0, step=0.5)
    purpose = c4.selectbox("Purpose", ["Preventive maintenance", "Corrective maintenance (repair)",
                                       "Testing (Megger, TTR, trip test)", "Replacement / upgrade"])

    begin = datetime.combine(day, start)
    end = begin + timedelta(hours=float(hours))
    days_ahead = (day - date.today()).days

    # checks
    if days_ahead < NOTICE_DAYS:
        st.warning(f"⏰ Only {days_ahead} day(s) ahead: the affected departments must be notified "
                   f"at least {NOTICE_DAYS} days before.")
    else:
        st.success(f"⏰ Notice period OK ({days_ahead} days ahead).")
    in_hours = start < WORK_END and end.time() > WORK_START if end.date() == day else start < WORK_END
    if in_hours:
        st.warning(f"🕐 The shutdown overlaps working hours ({WORK_START:%H:%M}–{WORK_END:%H:%M}). "
                   "Prefer a shutdown after working hours to reduce the impact.")
    else:
        st.success("🕐 Outside working hours.")

    # who to notify
    affected_loads = [load for load, r in zip(LOADS, rows) if not r["State"].startswith("🟢")]
    notify = [LOAD_OWNERS[l] for l in affected_loads]
    dept = department_of(out) if "-" in out and not out.startswith("INC") else "Transformers / HV"
    notify += [f"{dept} section ({ENGINEERS.get(dept, '-')})"]
    if any("generator" in r["State"] for r in rows):
        notify.append(f"Generators section ({ENGINEERS['Generators']})")
        st.info("🔋 Loads will move to the standby generator: test the generator before the shutdown.")
    if any("UPS" in r["State"] and not r["State"].startswith("🟢") for r in rows):
        notify.append(f"UPS section ({ENGINEERS['UPS']})")
    notify = list(dict.fromkeys(notify + ALWAYS_NOTIFY))
    st.markdown("**📞 Notify:**\n" + "\n".join(f"- {n}" for n in notify))

    affected_txt = ", ".join(r["Load"] + " (" + r["State"][2:] + ")" for r in rows
                             if not r["State"].startswith("🟢")) or "none (all loads stay supplied)"
    affected_ar = "، ".join(r["Load"] for r in rows if not r["State"].startswith("🟢")) or "لا يوجد"
    when_en = f"{begin:%d/%m/%Y} from {begin:%H:%M} to {end:%H:%M}" + (f" ({end:%d/%m/%Y})" if end.date() != day else "")
    when_ar = f"{begin:%d/%m/%Y} من الساعة {begin:%H:%M} إلى الساعة {end:%H:%M}"
    purpose_ar = {"Preventive maintenance": "صيانة وقائية", "Corrective maintenance (repair)": "صيانة تصحيحية (إصلاح)",
                  "Testing (Megger, TTR, trip test)": "إجراء فحوصات (Megger, TTR, trip test)",
                  "Replacement / upgrade": "استبدال / تطوير"}[purpose]
    hours_ar = f"{hours:g} " + ("ساعات" if 3 <= hours <= 10 and float(hours).is_integer() else "ساعة")

    letter_ar = (f"إلى: {'، '.join(notify)}\n\n"
                 f"الموضوع: إشعار بفصل كهربائي مخطط (Shutdown)\n\n"
                 f"تحية طيبة وبعد،\n"
                 f"نحيطكم علماً بأنه سيتم فصل المعدة ({out}) يوم {when_ar}، "
                 f"لمدة {hours_ar}، وذلك لغرض: {purpose_ar}.\n"
                 f"الأحمال المتأثرة: {affected_ar}.\n"
                 f"يرجى التكرم بالعلم واتخاذ اللازم.\n\n"
                 f"وتفضلوا بقبول فائق الاحترام،\nقسم الصيانة الكهربائية")
    letter_en = (f"To: {', '.join(notify)}\n\n"
                 f"Subject: Notice of planned shutdown\n\n"
                 f"Please be informed that {out} will be taken out of service on {when_en} "
                 f"({hours:g} hours) for: {purpose}.\n"
                 f"Affected loads: {affected_txt}.\n"
                 + ("".join(f"Note: {n[2:].strip()}\n" for n in notes)) +
                 f"\nElectrical Maintenance Section")
    st.markdown("**✉️ Formal letter (draft, review before sending):**")
    tab_ar, tab_en = st.tabs(["العربي", "English"])
    tab_ar.code(letter_ar, language=None)
    tab_en.code(letter_en, language=None)

    st.markdown("**✅ Before switching:** shutdown approved · permit to work · isolation, earthing and lock-out · "
                "generator tested (if used) · affected departments informed · follow the site switching procedure.")

    if st.button("📱 Send shutdown notice", width="stretch"):
        msg = (f"📋 PLANNED SHUTDOWN | {out}\n📋 فصل مخطط | {out}\n"
               f"{when_en} ({hours:g} h) — {purpose}\n"
               f"Open Ghost Engineer for details / افتح التطبيق للتفاصيل:\n{APP_URL}")
        ok = send_alert(msg, "warning")
        st.success("Shutdown notice sent.") if ok else st.warning("Telegram not configured: notice not sent.")


def map_page(model):
    st.subheader("🗺️ Substation map and shutdown impact")
    st.caption("Example network with a generic design: an 11 kV ring with two incomers, "
               "radial transformers, an LV panel with a standby generator, and a UPS with bypass.")
    levels = {f["equipment_id"]: f["level"] for f in scan_station(model)}

    items = ["None"] + [n for n in ["INC-A", "INC-B", "SWG-01", "SWG-02", "SWG-03", "TR-01", "TR-02",
                                    "TR-03", "TR-04", "TR-05", "LVP-01", "GEN-01", "UPS-01"]]
    out = st.selectbox("What if we take this item out of service for maintenance?", items)
    out = None if out == "None" else out

    st.graphviz_chart(network_dot(out, levels), width="stretch")
    st.caption("Colours: 🔴 critical · 🟠 warning · 🔵 info · 🟢 no open problem · grey = out of service / "
               "light grey load = no supply. Thick line = 11 kV ring cable.")

    if out:
        rows, notes, lost = outage_impact(out)
        if lost:
            st.error(f"Taking {out} out cuts supply to: " + ", ".join(lost))
        else:
            st.success(f"Taking {out} out keeps every load supplied.")
        for n in notes:
            st.warning(n)
        st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
        outage_planner(out, rows, notes)



# ---------------------------------------------------------------
# Risk-based maintenance priority (rule-based, transparent; not a prediction)
# ---------------------------------------------------------------
CONDITION_POINTS = {"critical": 50, "warning": 25, "info": 5, None: 0}


def priority_table(model):
    """Score every item: condition + what it feeds + age + time since last test."""
    levels = {f["equipment_id"]: f["level"] for f in scan_station(model)}
    eq = query("SELECT equipment_id, manufacture_year FROM equipment")
    last = query("SELECT equipment_id, MAX(test_date) AS last_test FROM test_results GROUP BY equipment_id")
    last = dict(zip(last["equipment_id"], last["last_test"]))
    network_items = {n for a, b, _ in LINKS for n in (a, b)}
    rows = []
    for _, e in eq.iterrows():
        eq_id, reasons = e["equipment_id"], []

        level = levels.get(eq_id)
        cond = CONDITION_POINTS[level]
        if level:
            reasons.append(f"{LEVEL_LABEL[level]} (+{cond})")

        crit = 0
        if eq_id in network_items:
            impact_rows, _, lost = outage_impact(eq_id)
            crit += 10 * sum(r["State"] == "🔴 No supply" for r in impact_rows)
            crit += 15 * sum("battery only" in r["State"] for r in impact_rows)
            if eq_id in RING:
                crit += 5
            if crit:
                reasons.append(f"if it fails: {', '.join(lost) or 'ring loses its backup'} (+{crit})")

        age_years = date.today().year - int(e["manufacture_year"])
        age = min(age_years // 2, 15)
        reasons.append(f"age {age_years} years (+{age})")

        lt = last.get(eq_id)
        days = (date.today() - date.fromisoformat(lt)).days if lt else None
        overdue = 10 if days is None or days > 365 else 0
        if overdue:
            reasons.append("no test record (+10)" if days is None else f"last test {days} days ago (+10)")

        rows.append({"Equipment": eq_id, "Score": cond + crit + age + overdue,
                     "Condition": LEVEL_LABEL.get(level, "🟢 OK"), "Department": department_of(eq_id),
                     "Why": "; ".join(reasons)})
    df = pd.DataFrame(rows).sort_values("Score", ascending=False).reset_index(drop=True)
    df.insert(0, "Rank", range(1, len(df) + 1))
    return df


def priority_page(model):
    st.subheader("📊 Where to go first: maintenance priority")
    st.caption("Risk-based prioritization (an asset health index): a transparent score, not a prediction. "
               "Condition (alarm level: critical +50, warning +25, info +5) + criticality "
               "(loads lost if the item fails: +10 per load, +15 if critical loads fall back to battery, "
               "+5 for ring equipment) + age (+1 per 2 years, max 15) + no test for over a year (+10).")
    df = priority_table(model)
    top = df.iloc[0]
    st.error(f"Go first to **{top['Equipment']}** (score {top['Score']}): {top['Why']}.")
    st.dataframe(df, hide_index=True, width="stretch",
                 column_config={"Score": st.column_config.ProgressColumn(
                     "Score", min_value=0, max_value=int(df["Score"].max()), format="%d")})



# ---------------------------------------------------------------
# Work orders + closed loop (technician records the actual finding)
# ---------------------------------------------------------------
ESCALATE_AFTER_DAYS = {"critical": 1, "warning": 7}


def create_work_orders(findings):
    """One open work order per equipment with a critical or warning finding."""
    created = 0
    for f in findings:
        if f["level"] == "info":
            continue
        existing = query("SELECT wo_id FROM work_orders WHERE equipment_id = ? AND status != 'Closed'",
                         (f["equipment_id"],))
        if existing.empty:
            diag = "; ".join(p for p in f["problems"] if p.startswith("DGA")) or "-"
            execute("""INSERT INTO work_orders (equipment_id, level, department, engineer, problem, created,
                       status, model_diagnosis, actual_finding, closed) VALUES (?, ?, ?, ?, ?, ?, 'Open', ?, '', '')""",
                    (f["equipment_id"], f["level"], f["department"], f["engineer"], " | ".join(f["problems"]),
                     date.today().isoformat(), diag))
            created += 1
    return created


def work_orders_page():
    st.subheader("🔁 Work orders")
    st.caption("Created by the alert system for every critical or warning item. Closed only after a passed retest, "
               "with the technician's actual finding: over time these findings become the confirmed-fault "
               "data that the public dataset lacks.")
    wos = query("SELECT * FROM work_orders ORDER BY wo_id")
    if wos.empty:
        st.info("No work orders yet. Run the alert scan first (🔔 Alert system page).")
        return

    view = wos.copy()
    view["Level"] = view["level"].map(LEVEL_LABEL)
    view["Age (days)"] = [(date.today() - date.fromisoformat(c)).days for c in view["created"]]
    st.dataframe(view[["wo_id", "equipment_id", "Level", "department", "engineer", "status", "created", "Age (days)"]]
                 .rename(columns={"wo_id": "WO", "equipment_id": "Equipment", "department": "Department",
                                  "engineer": "Engineer", "status": "Status", "created": "Created"}),
                 hide_index=True, width="stretch")

    open_wos = wos[wos["status"] != "Closed"]
    if open_wos.empty:
        st.success("All work orders are closed.")
    else:
        wo_id = st.selectbox("Update work order", open_wos["wo_id"].tolist(),
                             format_func=lambda i: f"WO-{i}: {wos.set_index('wo_id').loc[i, 'equipment_id']}")
        w = wos.set_index("wo_id").loc[wo_id]
        st.markdown(f"**Problem:** {w['problem']}")
        age = (date.today() - date.fromisoformat(w["created"])).days
        if w["status"] == "Open" and age >= ESCALATE_AFTER_DAYS[w["level"]]:
            st.warning(f"⏫ Not started after {age} day(s): escalate to the head of section.")
            if st.button("Escalate"):
                ok = send_alert(f"⏫ ESCALATION | WO-{wo_id} {w['equipment_id']}\n⏫ تصعيد | {w['equipment_id']}\n"
                                f"Open Ghost Engineer: {APP_URL}?id={w['equipment_id']}", "critical")
                st.success("Escalation sent.") if ok else st.warning("Telegram not configured.")
        if w["status"] == "Open" and st.button("▶️ Start work (In progress)"):
            execute("UPDATE work_orders SET status = 'In progress' WHERE wo_id = ?", (int(wo_id),))
            st.rerun()

        st.markdown("**Close the work order**")
        retest = query("SELECT test_date, test_type FROM test_results WHERE equipment_id = ? AND result = 'Pass' "
                       "AND test_date >= ?", (w["equipment_id"], w["created"]))
        if retest.empty:
            st.caption("No passed retest recorded since this work order was created. Record it with the "
                       "🧰 Field test on the equipment page (or confirm a new oil sample for DGA problems).")
        finding = st.text_area("Actual finding (what the technician really found)",
                               placeholder="e.g. loose connection in the tap changer, tightened and retested")
        confirmed = st.checkbox("Retest passed / equipment back in normal service", value=not retest.empty)
        if st.button("✅ Close work order", disabled=not (finding.strip() and confirmed)):
            execute("UPDATE work_orders SET status = 'Closed', actual_finding = ?, closed = ? WHERE wo_id = ?",
                    (finding.strip(), date.today().isoformat(), int(wo_id)))
            st.rerun()

    closed = wos[wos["status"] == "Closed"]
    if not closed.empty:
        st.markdown("**📚 Confirmed findings (future training data)**")
        data = closed[["equipment_id", "model_diagnosis", "actual_finding", "closed"]].rename(
            columns={"equipment_id": "Equipment", "model_diagnosis": "Model / rules said",
                     "actual_finding": "Technician found", "closed": "Closed"})
        st.dataframe(data, hide_index=True, width="stretch")
        st.download_button("Download findings (CSV)", data.to_csv(index=False), "confirmed_findings.csv")

# ---------------------------------------------------------------
# 4) Page parts
# ---------------------------------------------------------------
@st.cache_resource
def load_model():
    return joblib.load("ghost_rf.joblib")



def explain_prediction(model, x):
    """Local explanation for one Random Forest prediction (decision-path contributions, Saabas method):
    follow the sample down every tree and add the change in class probability at each split to the gas used there.
    bias + sum of contributions = predicted probability."""
    classes = list(model.classes_)
    contrib = {g: 0.0 for g in GASES_5}
    bias = 0.0
    pred = model.predict(x)[0]
    k = classes.index(pred)
    for tree in model.estimators_:
        t = tree.tree_
        value = t.value[:, 0, :]
        value = value / value.sum(axis=1, keepdims=True)
        node_ids = tree.decision_path(x.values).indices
        bias += value[0, k]
        for parent, child in zip(node_ids[:-1], node_ids[1:]):
            contrib[GASES_5[t.feature[parent]]] += value[child, k] - value[parent, k]
    n = len(model.estimators_)
    return pred, bias / n, {g: c / n for g, c in contrib.items()}


def show_explanation(model, gases):
    x = pd.DataFrame([{g: float(gases[g]) for g in GASES_5}])
    pred, bias, contrib = explain_prediction(model, x)
    with st.expander(f"🔍 Why did the model say {pred}?"):
        df = pd.DataFrame({"Gas": [f"{g} ({FORMULA[g]})" for g in GASES_5],
                           "Value (ppm)": [gases[g] for g in GASES_5],
                           f"Push towards {pred}": [round(contrib[g], 3) for g in GASES_5]})
        df = df.sort_values(f"Push towards {pred}", ascending=False)
        st.bar_chart(df.set_index("Gas")[f"Push towards {pred}"], horizontal=True)
        st.dataframe(df, hide_index=True, width="stretch")
        top = df.iloc[0]
        st.caption(f"Start: {bias:.0%} {pred} (share in the training data). The gases move it to "
                   f"{bias + sum(contrib.values()):.0%}. Biggest push: {top['Gas']}. Positive = towards {pred}, "
                   "negative = against. Local explanation for this sample only (decision-path contributions).")


def show_diagnosis(gases, oil_type, model, high_criticality=None):
    """Per-gas table + result box."""
    status = gas_status(gases, oil_type)
    result = diagnose(gases, status, model)

    st.markdown("**Per-gas assessment (IEEE C57.104-2019)**")
    table = pd.DataFrame({
        "Gas": [f"{g} ({FORMULA[g]})" for g in GAS_COLUMNS],
        "Value (ppm)": [gases[g] for g in GAS_COLUMNS],
        "90th pct limit": [LIMITS[oil_type]["p90"][g] for g in GAS_COLUMNS],
        "95th pct limit": [LIMITS[oil_type]["p95"][g] for g in GAS_COLUMNS],
        "Status": [status[g] for g in GAS_COLUMNS],
    })
    st.dataframe(table, hide_index=True, width="stretch")
    st.caption(f"Oil type: {oil_type}. Limits are statistical (90th / 95th percentile, unknown age). "
               "'Elevated' means a higher probability of a problem, not a confirmed fault.")

    app_result = result["App Result"]
    if app_result == "No fault indication":
        st.success("✅ No fault indication: all gases are within the 90th percentile limits.")
    elif app_result == "Possible paper insulation degradation":
        st.warning("🟠 Possible paper insulation degradation: only CO/CO₂ are elevated. "
                   "The ML model is not used because it does not see CO/CO₂.")
    elif app_result == "Possible partial discharge (H2 elevated)":
        st.warning("🟠 Possible partial discharge: H₂ is elevated while all hydrocarbons are normal. "
                   "The ML model is not used because it gives H₂ little weight and was trained on only one PD case.")
    else:
        st.error(f"🔴 Possible **{result['ML Type']}** fault "
                 f"(model confidence {result['Confidence']:.0%})")
        st.caption("Confidence = agreement between the trees of the Random Forest, not the real probability "
                   "that the fault exists. The model was trained on Duval Triangle labels (85% thermal), "
                   "so it reproduces Duval-style diagnosis and tends to prefer 'Thermal'.")
        show_explanation(model, gases)

    elevated = [f"{g} ({FORMULA[g]})" for g in GAS_COLUMNS if status[g] != "Normal"]
    if elevated:
        st.write("**Elevated gases:** " + ", ".join(elevated))

    # Engineer guide: what to do next
    key = result["ML Type"] if app_result == "ML diagnosis" else app_result
    if high_criticality is not None:
        decision = q_decision(result, status, high_criticality)
        if decision:
            st.info(f"🧠 **Q-learning decision: {decision['action']}** ({decision['action_ar']}) · fault: "
                    f"{decision['fault']} · severity {decision['severity']} of 4 · {decision['criticality'].lower()} "
                    "criticality. Learned in a simulated environment (see the 🧠 Q-learning policy page).")
        else:
            st.info("🧠 Q-learning decision: Monitor (routine). No fault indication.")
    st.markdown("**🧭 What to do next (engineer guide)**")
    for step in GUIDE[key]:
        st.markdown(f"- {step}")
    st.caption(GUIDE_SOURCES + " The guide supports the engineer; it does not replace site procedures, "
               "the manufacturer's instructions or engineering judgement.")



# ---------------------------------------------------------------
# Field checklist (DRAFT steps — Rawan reviews; always follow the site procedure)
# ---------------------------------------------------------------
SAFETY_STEPS = ["Permit to work issued", "Isolate, prove dead, earth and lock out (LOTO)", "PPE worn"]
FIELD_TESTS = {
    "Insulation resistance (Megger)": {
        "for": ["TR", "LVP"], "unit": "MΩ", "rule": "min",
        "limit_label": "Minimum acceptable (datasheet / standard)", "default_limit": 100.0,
        "steps": ["Disconnect connected equipment and surge arresters", "Apply the test voltage for 1 minute",
                  "Record the reading", "Discharge the winding / cable after the test"]},
    "Turns ratio (TTR)": {
        "for": ["TR"], "unit": "ratio", "rule": "tolerance",
        "limit_label": "Nameplate ratio", "default_limit": 25.4,
        "steps": ["Check the tap position", "Connect the TTR leads (HV / LV) per phase",
                  "Measure each phase", "Compare with the nameplate ratio (±0.5%)"]},
    "VCB trip test": {
        "for": ["SWG"], "unit": "ms", "rule": "max",
        "limit_label": "Maximum operating time (manufacturer)", "default_limit": 60.0,
        "steps": ["Breaker in test position", "Connect the breaker timer / analyser",
                  "Trip through the trip coil", "Record the opening time"]},
    "Battery discharge test": {
        "for": ["UPS"], "unit": "min", "rule": "min",
        "limit_label": "Required backup time", "default_limit": 30.0,
        "steps": ["Inform the critical load owners", "Run the UPS on battery under load",
                  "Record backup time and block voltages", "Restore mains and check recharge"]},
}


def judge(rule, value, limit):
    if rule == "min":
        return value >= limit
    if rule == "max":
        return value <= limit
    return abs(value - limit) / limit <= 0.005      # tolerance ±0.5%


def field_checklist(equipment_id):
    prefix = equipment_id.split("-")[0]
    tests = [t for t, d in FIELD_TESTS.items() if prefix in d["for"]]
    if not tests:
        return
    with st.expander("🧰 Field test (technician): record a new result"):
        st.caption("Steps to be reviewed by an experienced engineer. Always follow the "
                   "site procedure. The acceptance limit comes from the datasheet or commissioning standard.")
        test = st.selectbox("Test", tests, key=f"t_{equipment_id}")
        d = FIELD_TESTS[test]
        done = [st.checkbox(f"🦺 {step}", key=f"s_{equipment_id}_{test}_{i}") for i, step in enumerate(SAFETY_STEPS)]
        done += [st.checkbox(f"{i + 1}. {step}", key=f"p_{equipment_id}_{test}_{i}") for i, step in enumerate(d["steps"])]
        c1, c2 = st.columns(2)
        value = c1.number_input(f"Measured ({d['unit']})", min_value=0.0, value=0.0, key=f"v_{equipment_id}_{test}")
        limit = c2.number_input(d["limit_label"], min_value=0.0, value=d["default_limit"], key=f"l_{equipment_id}_{test}")
        if st.button("Save result", key=f"b_{equipment_id}_{test}", disabled=not all(done)):
            ok = judge(d["rule"], value, limit)
            note = "" if ok else f"Measured {value:g} {d['unit']} against limit {limit:g} {d['unit']}. Investigate and retest."
            execute("INSERT INTO test_results (equipment_id, test_date, test_type, result, notes) VALUES (?, ?, ?, ?, ?)",
                    (equipment_id, date.today().isoformat(), f"{test}, field entry", "Pass" if ok else "Fail", note))
            (st.success if ok else st.error)(f"Saved: {'PASS ✅' if ok else 'FAIL ❌'} ({value:g} {d['unit']}). "
                                             "The alert system will use it on its next scan.")
        if not all(done):
            st.caption("Tick every safety and test step to enable Save.")


def equipment_page(equipment_id, model):
    info = query("SELECT * FROM equipment WHERE equipment_id = ?", (equipment_id,))
    if info.empty:
        st.error(f"Equipment '{equipment_id}' not found.")
        return

    row = info.iloc[0]
    st.header(f"🔌 {row['equipment_id']}")
    c1, c2 = st.columns(2)
    c1.markdown(f"**Type:** {row['equipment_type']}  \n**Manufacturer:** {row['manufacturer']}")
    c2.markdown(f"**Manufacture year:** {row['manufacture_year']}  \n**Location:** {row['location']}  \n"
                f"**Phases:** {row['phases']}")
    dept = department_of(equipment_id)
    vendor, contact = VENDORS.get(equipment_id, ("Not in directory", "-"))
    st.markdown(f"**Department:** {dept} · **Responsible:** {ENGINEERS.get(dept, '-')}  \n"
                f"**Maintenance vendor:** {vendor}, {contact}")

    st.subheader("Test history")
    tests = query("SELECT test_date AS Date, test_type AS Test, result AS Result, notes AS \"Recommended action\" "
                  "FROM test_results WHERE equipment_id = ? ORDER BY test_date DESC", (equipment_id,))
    if tests.empty:
        st.write("No tests recorded.")
    else:
        # An open problem = a Fail with no later Pass of the same base test
        open_fails = []
        for _, t in tests[tests["Result"] == "Fail"].iterrows():
            base = t["Test"].split(",")[0].split(" (")[0]
            later_pass = tests[(tests["Date"] > t["Date"]) & (tests["Result"] == "Pass") &
                               (tests["Test"].str.startswith(base))]
            if later_pass.empty:
                open_fails.append(t)
        if open_fails:
            for t in open_fails:
                st.error(f"⚠️ Open problem: {t['Test']} failed on {t['Date']}. {t['Recommended action']}")
        elif (tests["Result"] == "Fail").any():
            st.info("ℹ️ A previous test failed but passed on retest after maintenance.")
        else:
            st.success("✅ All recorded tests passed.")
        st.dataframe(tests, hide_index=True, width="stretch")
    field_checklist(equipment_id)

    dga = query("SELECT * FROM dga_samples WHERE equipment_id = ? ORDER BY sample_date DESC, sample_id DESC",
                (equipment_id,))
    if not dga.empty:
        latest = dga.iloc[0]
        st.subheader(f"Latest DGA sample ({latest['sample_date']})")
        gases = {g: float(latest[g]) for g in GAS_COLUMNS}
        oil_type, ratio = oil_type_from_ratio(latest["Oxygen"], latest["Nitrogen"])
        st.caption(f"O₂/N₂ = {ratio:.2f} → {oil_type}")
        show_diagnosis(gases, oil_type, model, high_criticality=is_high_criticality(equipment_id))


def manual_page(model):
    st.subheader("Manual DGA input")
    c1, c2 = st.columns(2)
    oxygen = c1.number_input("Oxygen O₂ (ppm)", min_value=0.0, value=0.0, step=100.0)
    nitrogen = c2.number_input("Nitrogen N₂ (ppm)", min_value=0.0, value=0.0, step=1000.0)

    if nitrogen > 0:
        oil_type, ratio = oil_type_from_ratio(oxygen, nitrogen)
        st.info(f"O₂/N₂ = {ratio:.2f} → **{oil_type}** (threshold 0.2)")
    else:
        oil_type = st.radio("N₂ not entered. Choose the type:", ["Sealed", "Free-breathing"], horizontal=True)

    gases = {}
    cols = st.columns(2)
    for i, gas in enumerate(GAS_COLUMNS):
        gases[gas] = cols[i % 2].number_input(f"{gas} {FORMULA[gas]} (ppm)", min_value=0.0, value=0.0, step=1.0)

    crit = st.radio("Equipment criticality", ["Low", "High (its outage cuts loads)"], horizontal=True)
    if st.button("Diagnose", type="primary", width="stretch"):
        show_diagnosis(gases, oil_type, model, high_criticality=crit.startswith("High"))


@st.cache_resource
def q_policy_report():
    """Learned policy vs the exact optimum and simple strategies, in the same simulation."""
    Q = load_q_table()
    best = qa.exact_optimum()
    same = int(sum(np.argmax(Q[s]) == np.argmax(best[s]) for s in range(qa.N_STATES)))
    strategies = {
        "Always monitor": lambda st_: 0,
        "Always shutdown": lambda st_: 3,
        "Simple rule: action = severity level": lambda st_: st_[1] - 1,
        "🧠 Q-learning (learned)": lambda st_: qa.decide(Q, *st_),
        "Exact optimum (check only)": lambda st_: int(np.argmax(best[qa.state_index(*st_)])),
    }
    costs = {name: round(qa.average_cost(fn), 2) for name, fn in strategies.items()}
    return Q, same, costs


def q_policy_page():
    st.subheader("🧠 Q-learning maintenance policy")
    st.caption("After the diagnosis, the Q-learning agent chooses what to do with a Q-table learned by trial and error in a "
               "simulated environment. State = fault type × severity (1–4, from the IEEE C57.104 screening) × "
               "criticality. Actions = monitor / schedule maintenance / urgent inspection / shutdown. "
               "Reward = minus the cost, with a heavy penalty for a missed fault that leads to failure and a light "
               "penalty for an unnecessary outage. Code: q_agent.py.")
    Q, same, costs = q_policy_report()
    st.markdown("**Learned policy** (best action in each state)")
    st.dataframe(pd.DataFrame(qa.policy_table(Q), columns=["Fault type", "Severity", "Low criticality",
                                                           "High criticality"]), hide_index=True, width="stretch")
    st.markdown("**Does it work? Average cost per episode in the same simulation** (lower is better)")
    st.dataframe(pd.DataFrame({"Strategy": list(costs), "Average cost": list(costs.values())}),
                 hide_index=True, width="stretch")
    st.caption(f"Q-learning chooses the same action as the exact optimum (value iteration) in {same} of "
               f"{qa.N_STATES} states; where it differs, the two best actions are near-ties.")
    with st.expander("Severity levels and assumptions"):
        st.markdown(
            "**Severity (our scale, derived from the IEEE C57.104 screening):** 1 = one gas Elevated · "
            "2 = two or more Elevated · 3 = any gas High · 4 = acetylene High or three or more gases High.\n\n"
            "**Simulated environment (assumed numbers, no failure history available):** "
            f"failure chance per month by severity {qa.P_FAIL} × fault-type risk {qa.TYPE_RISK} "
            "(paper, partial discharge, thermal, electrical); untreated faults get worse "
            f"({qa.P_WORSEN} × risk per month); when monitoring, low-severity readings can clear on resampling "
            f"{qa.P_CLEAR}. Action costs {qa.ACTION_COST}; missed fault −{qa.MISSED_FAULT_PENALTY:g} "
            f"(×{qa.HIGH_CRITICALITY_FACTOR:g} high criticality); unnecessary outage −{qa.UNNECESSARY_OUTAGE_PENALTY:g}.\n\n"
            "With real work-order history (technicians' confirmed findings) these numbers can be calibrated.")



# ---------------------------------------------------------------
# SCADA feed (SIMULATED). In real use, an online DGA monitor on the transformer measures the gases
# every few hours and sends them to SCADA. Here a button plays that role. The new reading goes through
# the same pipeline as everything else: IEEE check -> Random Forest -> Q-learning agent -> alert.
# ---------------------------------------------------------------
SCADA_SCENARIOS = {  # typical readings in ppm for a sealed transformer (demo values)
    "Normal operation": {"Hydrogen": 30, "Methane": 20, "Ethane": 15, "Ethylene": 10, "Acetylene": 0,
                         "Carbon Monoxide": 300, "Carbon Dioxide": 2500},
    "Partial discharge (hydrogen rising)": {"Hydrogen": 150, "Methane": 20, "Ethane": 15, "Ethylene": 10,
                                            "Acetylene": 0, "Carbon Monoxide": 300, "Carbon Dioxide": 2500},
    "Paper insulation ageing (CO rising)": {"Hydrogen": 30, "Methane": 20, "Ethane": 15, "Ethylene": 10,
                                            "Acetylene": 0, "Carbon Monoxide": 1000, "Carbon Dioxide": 10000},
    "Severe overheating (thermal)": {"Hydrogen": 90, "Methane": 200, "Ethane": 120, "Ethylene": 180,
                                     "Acetylene": 0, "Carbon Monoxide": 600, "Carbon Dioxide": 5000},
    "Arcing (acetylene)": {"Hydrogen": 150, "Methane": 40, "Ethane": 10, "Ethylene": 60, "Acetylene": 25,
                           "Carbon Monoxide": 400, "Carbon Dioxide": 3000},
}
SCADA_OXYGEN, SCADA_NITROGEN = 1500, 45000   # O2/N2 = 0.03 -> sealed transformer


def scada_reading(scenario, rng):
    """One simulated reading from the online DGA monitor: the scenario values with +/-5 % sensor noise."""
    return {gas: round(value * rng.uniform(0.95, 1.05), 1) for gas, value in SCADA_SCENARIOS[scenario].items()}


def scada_page(model):
    st.subheader("📡 SCADA feed (simulated)")
    st.caption("In real use, an online DGA monitor on each transformer sends its gas readings to SCADA. "
               "Here the button plays that role: a new reading arrives and goes straight through the pipeline: "
               "IEEE check → Random Forest diagnosis → Q-learning agent decision → alert.")
    transformers = [e for e in query("SELECT equipment_id FROM equipment")["equipment_id"] if e.startswith("TR")]
    c1, c2 = st.columns(2)
    eq_id = c1.selectbox("Transformer", transformers)
    scenario = c2.selectbox("What the monitor measures", list(SCADA_SCENARIOS))
    send = st.checkbox("Send Telegram alert", value=True)
    if st.button("📡 Receive a new SCADA reading", type="primary", width="stretch"):
        run_scada_reading(model, eq_id, scenario, send)


def demo_link_page(model):
    """Presentation link: ?demo=1&key=<DEMO_KEY> sends one arcing reading for TR-04 straight away,
    so a click on a button in the slides makes the phone ring. The key lives in the app Secrets,
    so the link does nothing on a copy of the app without it."""
    st.subheader("📡 SCADA feed (simulated): live demo")
    if st.session_state.get("demo_sent"):
        st.info("This demo reading was already sent. Open the link again to send another one.")
        return
    st.session_state["demo_sent"] = True
    run_scada_reading(model, "TR-04", "Arcing (acetylene)", send=True)


def run_scada_reading(model, eq_id, scenario, send):
    # 1) The reading arrives and is stored like any other DGA sample
    gases = scada_reading(scenario, np.random.default_rng())
    stamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    execute("""INSERT INTO dga_samples (equipment_id, sample_date, Hydrogen, Methane, Ethane, Ethylene, Acetylene,
               "Carbon Monoxide", "Carbon Dioxide", Oxygen, Nitrogen) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (eq_id, stamp, *[gases[g] for g in GAS_COLUMNS], SCADA_OXYGEN, SCADA_NITROGEN))
    st.markdown(f"**① Reading received from SCADA** · {eq_id} · {stamp}")
    st.dataframe(pd.DataFrame([{f"{FORMULA[g]}": gases[g] for g in GAS_COLUMNS}]), hide_index=True, width="stretch")

    # 2) IEEE check  3) Random Forest  4) Q-learning agent
    status = gas_status(gases, "Sealed")
    result = diagnose(gases, status, model)
    elevated = [f"{FORMULA[g]} {status[g]}" for g in GAS_COLUMNS if status[g] != "Normal"]
    st.markdown("**② IEEE check:** " + (", ".join(elevated) if elevated else "all gases normal"))
    if result["App Result"] == "No fault indication":
        st.success("✅ No fault indication: routine monitoring, no alert sent.")
        return
    diagnosis = (f"{result['ML Type']} fault (Random Forest, {result['Confidence']:.0%} confidence)"
                 if result["App Result"] == "ML diagnosis" else f"{result['App Result']} (rule)")
    st.markdown(f"**③ Diagnosis:** {diagnosis}")
    decision = q_decision(result, status, is_high_criticality(eq_id))
    st.markdown(f"**④ Q-learning agent:** fault {decision['fault']} · severity {decision['severity']} · "
                f"criticality {decision['criticality']} → **{decision['action']}** ({decision['action_ar']})")

    # 5) Alert, using the same alert system as the station scan
    finding = next((f for f in scan_station(model) if f["equipment_id"] == eq_id), None)
    if finding:
        create_work_orders([finding])
        if finding["level"] == "critical":
            st.error(f"🚨 {LEVEL_LABEL['critical']}: {eq_id} needs attention now.")
            try:
                st.audio("ghost_critical_alarm_1.mp3", autoplay=True)
            except Exception:
                pass
        else:
            st.warning(f"{LEVEL_LABEL[finding['level']]}: {eq_id}")
        if send:
            ok = send_alert(alert_text(finding), finding["level"])
            st.markdown("**⑤ Alert:** " + ("📱 sent to Telegram." if ok else "Telegram not configured: shown here only."))
        st.link_button("Open equipment page", f"?id={eq_id}")


def main():
    st.set_page_config(page_title="Ghost Engineer AI", page_icon="⚡", layout="centered")
    st.title("⚡ Ghost Engineer AI")
    st.caption("Substation maintenance assistant: transformer fault diagnosis from Dissolved Gas Analysis (DGA), "
               "test records and an alert system whose action is chosen by a Q-learning agent. "
               "Research prototype for a bootcamp capstone. Not a replacement for engineering judgement.")

    init_database()
    model = load_model()

    # QR code link: ?id=TR-01 opens that equipment page directly
    equipment_id = st.query_params.get("id")
    demo_key = get_secret("DEMO_KEY")

    if st.query_params.get("demo") and demo_key and st.query_params.get("key") == demo_key:
        demo_link_page(model)
        st.divider()
        st.link_button("⬅ Open the full app", "?")
    elif equipment_id:
        equipment_page(equipment_id, model)
        st.divider()
        st.link_button("⬅ All equipment / manual input", "?")
    else:
        ids = query("SELECT equipment_id FROM equipment")["equipment_id"].tolist()
        choice = st.selectbox("Open a page", ["🔔 Alert system: scan the station", "📡 SCADA feed (simulated)",
                                              "🗺️ Substation map",
                                                     "📊 Maintenance priority", "🧠 Q-learning policy",
                                                     "🔁 Work orders",
                                                     "Manual DGA input"] + ids)
        if choice == "🔔 Alert system: scan the station":
            agent_page(model)
        elif choice == "📡 SCADA feed (simulated)":
            scada_page(model)
        elif choice == "🗺️ Substation map":
            map_page(model)
        elif choice == "📊 Maintenance priority":
            priority_page(model)
        elif choice == "🧠 Q-learning policy":
            q_policy_page()
        elif choice == "🔁 Work orders":
            work_orders_page()
        elif choice == "Manual DGA input":
            manual_page(model)
        else:
            equipment_page(choice, model)

    st.caption("Prototype · all equipment, people, companies and contacts shown are fictional.")
    with st.expander("About this prototype"):
        st.markdown(
            "- Data: public DGA dataset, Instituto Tecnológico de Costa Rica (Mendeley, CC BY 4.0).\n"
            "- Model: Random Forest on 5 gases (H₂, CH₄, C₂H₆, C₂H₄, C₂H₂), grouped CV macro-F1 ≈ 0.96.\n"
            "- Labels come from the Duval Triangle, not from confirmed inspections.\n"
            "- All equipment, people, companies, contracts and contacts are fictional.\n"
            "- The system diagnoses the fault type; it does not predict future failures.")


if __name__ == "__main__":
    main()
