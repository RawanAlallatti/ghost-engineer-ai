"""
Ghost Engineer AI - Q-learning maintenance decision agent
==========================================================

What it does
------------
After the app diagnoses a transformer (fault type + severity) it must decide WHAT TO DO.
This module learns that decision with tabular Q-learning in a simple simulated environment.

    state  = (fault type, severity level 1-4, equipment criticality)
    action = monitor / schedule maintenance / urgent inspection / take offline
    reward = minus the cost of the action, with
             - a HEAVY penalty when a fault is missed and the transformer fails
             - a LIGHT penalty for an unnecessary outage (taking it offline at low severity)

The Q-table has one row per state and one column per action. Each cell holds the expected long-run
reward of taking that action in that state. The learned policy = the best action in each row.

IMPORTANT: the environment is SIMULATED. All probabilities and costs below are assumptions
(no failure history is available). They are written in one place so they can be reviewed and,
later, calibrated with real work-order history.

Run this file to train and save the agent:
    python q_agent.py
It writes q_table.npy (the Q-table) and q_policy.csv (the learned policy, readable).
"""
import numpy as np

# ---------------------------------------------------------------------------
# 1) States and actions
# ---------------------------------------------------------------------------
FAULT_TYPES = ["Paper degradation", "Partial discharge", "Thermal", "Electrical"]
SEVERITIES = [1, 2, 3, 4]          # from the IEEE C57.104 screening, see severity_level() below
CRITICALITIES = ["Low", "High"]    # High = losing this item cuts loads (from the substation map)
ACTIONS = ["Monitor", "Schedule maintenance", "Urgent inspection", "Take offline"]
ACTIONS_AR = ["مراقبة", "جدولة صيانة", "فحص عاجل", "فصل المعدة"]

# ---------------------------------------------------------------------------
# 2) The simulated environment (ASSUMED numbers, one month per step)
# ---------------------------------------------------------------------------
TYPE_RISK = [0.4, 0.6, 1.0, 1.6]               # how dangerous each fault type is (Electrical = arcing = worst)
P_FAIL = [0.005, 0.02, 0.08, 0.30]             # chance of failure per month, by severity 1-4 (x TYPE_RISK)
P_WORSEN = 0.15                                # chance per month that an untreated fault gets one level worse (x TYPE_RISK)
P_CLEAR = [0.30, 0.15, 0.05, 0.0]              # when monitoring: chance per month the resample shows no real fault
                                               # (one-off gas, sampling error), by severity 1-4

ACTION_COST = [0.0, 2.0, 5.0, 10.0]            # monitor, schedule, urgent inspection, take offline
OFFLINE_EXTRA_HIGH = 5.0                       # taking a high-criticality item offline interrupts loads
FIX_CHANCE = [0.0, 0.6, 0.8, 1.0]              # chance the action removes the fault this month
FAIL_FACTOR = [1.0, 0.8, 0.4, 0.0]             # share of the failure risk that remains this month (offline = none)

MISSED_FAULT_PENALTY = 100.0                   # HEAVY: the transformer fails while still in service
HIGH_CRITICALITY_FACTOR = 2.0                  # ... twice as bad for a high-criticality item
UNNECESSARY_OUTAGE_PENALTY = 5.0               # LIGHT: taken offline although severity was only 1 or 2

GAMMA = 0.95                                   # how much future months count compared with now
MAX_MONTHS = 12                                # one episode = at most one year


def severity_level(status):
    """Severity 1-4 from the app's IEEE C57.104 screening (status of each gas: Normal / Elevated / High).
    Our own scale derived from the IEEE limits (not the standard's own 'Status' or 'Condition' numbers):
        1 = one gas Elevated (between the 90th and 95th percentile limits)
        2 = two or more gases Elevated, none High
        3 = at least one gas High (above the 95th percentile limit)
        4 = acetylene High (active arcing) or three or more gases High
    """
    high = [g for g, v in status.items() if v == "High"]
    elevated = [g for g, v in status.items() if v == "Elevated"]
    if status.get("Acetylene") == "High" or len(high) >= 3:
        return 4
    if high:
        return 3
    if len(elevated) >= 2:
        return 2
    return 1


def state_index(fault, severity, criticality):
    """Turn (fault type, severity 1-4, criticality) into a row number of the Q-table."""
    return (fault * len(SEVERITIES) + (severity - 1)) * len(CRITICALITIES) + criticality


N_STATES = len(FAULT_TYPES) * len(SEVERITIES) * len(CRITICALITIES)   # 4 x 4 x 2 = 32
N_ACTIONS = len(ACTIONS)                                              # 4


def outcomes(fault, severity, crit, action):
    """All possible results of one month: list of (probability, reward, next state or None if the episode ends)."""
    cost = ACTION_COST[action] + (OFFLINE_EXTRA_HIGH if action == 3 and crit == 1 else 0.0)
    if action == 3 and severity <= 2:
        cost += UNNECESSARY_OUTAGE_PENALTY
    p_fail = P_FAIL[severity - 1] * TYPE_RISK[fault] * FAIL_FACTOR[action]
    penalty = MISSED_FAULT_PENALTY * (HIGH_CRITICALITY_FACTOR if crit == 1 else 1.0)
    p_fix = (1 - p_fail) * (FIX_CHANCE[action] if action > 0 else P_CLEAR[severity - 1])
    p_worse = (1 - p_fail - p_fix) * (P_WORSEN * TYPE_RISK[fault] if severity < 4 else 0.0)
    p_same = 1 - p_fail - p_fix - p_worse
    return [
        (p_fail, -cost - penalty, None),                                   # missed fault -> failure
        (p_fix, -cost, None),                                              # fixed (or cleared) -> done
        (p_worse, -cost, (fault, min(severity + 1, 4), crit)),             # gets worse
        (p_same, -cost, (fault, severity, crit)),                          # stays the same
    ]


def simulate_month(rng, state, action):
    """Sample one month from the environment. Returns (reward, next_state or None)."""
    r = rng.random()
    for p, reward, nxt in outcomes(*state, action):
        if r < p:
            return reward, nxt
        r -= p
    return reward, nxt


# ---------------------------------------------------------------------------
# 3) Q-learning
# ---------------------------------------------------------------------------
def train(episodes=400000, seed=0):
    """Learn the Q-table by trial and error.
    Each episode starts in a random state. The agent explores (random action) with probability epsilon,
    otherwise it takes the best action it knows. After every month it updates one cell of the Q-table:
        Q[s, a] <- Q[s, a] + alpha * (reward + GAMMA * max(Q[next]) - Q[s, a])
    alpha (the learning rate) gets smaller the more often a cell has been tried, so the values settle.
    """
    rng = np.random.default_rng(seed)
    Q = np.zeros((N_STATES, N_ACTIONS))
    tries = np.zeros((N_STATES, N_ACTIONS))
    curve = []
    for ep in range(episodes):
        epsilon = max(0.1, 1.0 - ep / (0.5 * episodes))       # explore a lot at first, less later
        state = (int(rng.integers(len(FAULT_TYPES))), int(rng.integers(1, 5)), int(rng.integers(2)))
        total = 0.0
        for month in range(MAX_MONTHS):
            s = state_index(*state)
            a = int(rng.integers(N_ACTIONS)) if rng.random() < epsilon else int(np.argmax(Q[s]))
            reward, nxt = simulate_month(rng, state, a)
            future = 0.0 if nxt is None else Q[state_index(*nxt)].max()
            tries[s, a] += 1
            alpha = 1.0 / tries[s, a] ** 0.7
            Q[s, a] += alpha * (reward + GAMMA * future - Q[s, a])
            total += reward
            if nxt is None:
                break
            state = nxt
        curve.append(total)
    return Q, curve


def exact_optimum(iterations=500):
    """Value iteration on the same simulated environment: the best possible policy.
    Used only to CHECK that Q-learning learned the right thing."""
    Q = np.zeros((N_STATES, N_ACTIONS))
    for _ in range(iterations):
        V = Q.max(axis=1)
        new = np.zeros_like(Q)
        for f in range(len(FAULT_TYPES)):
            for sev in SEVERITIES:
                for c in range(2):
                    for a in range(N_ACTIONS):
                        new[state_index(f, sev, c), a] = sum(
                            p * (r + (0.0 if nxt is None else GAMMA * V[state_index(*nxt)]))
                            for p, r, nxt in outcomes(f, sev, c, a))
        Q = new
    return Q


def average_cost(policy, episodes=4000, seed=1):
    """Average cost per episode of a policy (a function state -> action) in the simulation."""
    rng = np.random.default_rng(seed)
    total = 0.0
    for _ in range(episodes):
        state = (int(rng.integers(len(FAULT_TYPES))), int(rng.integers(1, 5)), int(rng.integers(2)))
        for month in range(MAX_MONTHS):
            reward, nxt = simulate_month(rng, state, policy(state))
            total -= reward
            if nxt is None:
                break
            state = nxt
    return total / episodes


# ---------------------------------------------------------------------------
# 4) Using the trained agent
# ---------------------------------------------------------------------------
def decide(Q, fault, severity, criticality):
    """The agent's decision for one transformer: index of the best action."""
    return int(np.argmax(Q[state_index(fault, severity, criticality)]))


def policy_table(Q):
    """The learned policy as rows (fault type, severity) x columns (criticality)."""
    rows = []
    for f, name in enumerate(FAULT_TYPES):
        for sev in SEVERITIES:
            rows.append([name, sev] + [ACTIONS[decide(Q, f, sev, c)] for c in range(2)])
    return rows


def save(Q, path="q_table.npy", policy_path="q_policy.csv"):
    np.save(path, Q)
    with open(policy_path, "w", encoding="utf-8") as fh:
        fh.write("fault_type,severity,low_criticality,high_criticality\n")
        for row in policy_table(Q):
            fh.write(",".join(str(x) for x in row) + "\n")


def load(path="q_table.npy"):
    return np.load(path)


if __name__ == "__main__":
    Q, curve = train()
    save(Q)
    best = exact_optimum()
    same = sum(np.argmax(Q[s]) == np.argmax(best[s]) for s in range(N_STATES))
    gap = max(best[s].max() - best[s][np.argmax(Q[s])] for s in range(N_STATES))
    print(f"Saved q_table.npy and q_policy.csv. Q-learning matches the exact optimum in {same} of {N_STATES} states; "
          f"where it differs, its choice costs at most {gap:.1f} more (near-ties).")
    for row in policy_table(Q):
        print(f"{row[0]:<20} severity {row[1]}  low: {row[2]:<22} high: {row[3]}")
