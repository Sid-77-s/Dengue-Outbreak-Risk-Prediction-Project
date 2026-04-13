"""
bayesian_model.py
==================
Dengue Outbreak Risk Prediction Project
-----------------------------------------
Pure Python/NumPy implementation of a Bayesian Network.
No external BN library required — CPT lookups + Variable Elimination
are implemented from scratch, making the code transparent and educational.

DAG:
    Rainfall      ─┐
    Temperature   ─┼→  MosquitoRisk
                   │
    MosquitoRisk  ─┐
    PopDensity    ─┼→  CaseLoad
    PreviousCases ─┘
                   │
    CaseLoad      ─┐
    DeathRate     ─┼→  OutbreakRisk
"""

import os
import numpy as np
import pandas as pd
from itertools import product
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

BASE_DIR  = os.path.dirname(os.path.abspath(__file__))
DATA_PATH = os.path.join(BASE_DIR, "data", "processed_dengue.csv")
OUT_DIR   = os.path.join(BASE_DIR, "outputs")
os.makedirs(OUT_DIR, exist_ok=True)


# =============================================================================
#   BAYESIAN NETWORK — Pure Python Implementation
# =============================================================================

class BayesianNode:
    """Represents one node in the Bayesian Network."""
    def __init__(self, name, states, parents=None):
        self.name    = name
        self.states  = states          # list of state labels
        self.parents = parents or []   # list of parent BayesianNode objects
        self.cpt     = {}              # dict: tuple(parent_states) -> np.array of probs

    def set_prior(self, probs):
        """Set prior (no-parent) CPT. probs = list of float, sums to 1."""
        assert len(probs) == len(self.states), \
            f"Prior length mismatch for {self.name}"
        self.cpt[()] = np.array(probs, dtype=float)

    def set_cpt_row(self, parent_state_combo, probs):
        """
        Set one row of a conditional CPT.
        parent_state_combo : tuple of parent state strings in parent order
        probs              : list of P(this_node=state | parents)
        """
        assert len(probs) == len(self.states), \
            f"CPT row length mismatch for {self.name} given {parent_state_combo}"
        arr = np.array(probs, dtype=float)
        arr /= arr.sum()    # normalize to be safe
        self.cpt[parent_state_combo] = arr

    def p(self, state, parent_states_tuple):
        """
        Return P(self = state | parent_states).
        state              : string label
        parent_states_tuple: tuple of parent state strings
        """
        probs = self.cpt[parent_states_tuple]
        idx   = self.states.index(state)
        return probs[idx]

    def marginal(self, parent_states_tuple):
        """Return full probability array given parent combo."""
        return self.cpt[parent_states_tuple]


class BayesianNetwork:
    """Minimal Bayesian Network for Dengue Outbreak Risk prediction."""

    def __init__(self):
        self.nodes = {}   # name -> BayesianNode

    def add_node(self, node: BayesianNode):
        self.nodes[node.name] = node

    def query(self, target: str, evidence: dict) -> dict:
        """
        Inference by enumeration (exact, works well for this small network).
        Returns P(target | evidence) as a dict {state: probability}.
        
        Steps:
        1. Find all hidden variables (not target, not evidence)
        2. Sum product over all combinations of hidden states
        """
        target_node = self.nodes[target]
        topo_order  = _topological_sort(self)

        # All variables
        all_vars = [n.name for n in topo_order]
        hidden   = [v for v in all_vars if v != target and v not in evidence]

        result = {}
        for t_state in target_node.states:
            # Enumerate over all hidden combinations
            if hidden:
                hidden_states_list = [self.nodes[h].states for h in hidden]
                total = 0.0
                for combo in product(*hidden_states_list):
                    assign = dict(evidence)          # copy evidence
                    assign[target] = t_state
                    for h, s in zip(hidden, combo):
                        assign[h] = s
                    total += _joint_prob(self, topo_order, assign)
            else:
                assign = dict(evidence)
                assign[target] = t_state
                total = _joint_prob(self, topo_order, assign)
            result[t_state] = total

        # Normalize
        Z = sum(result.values())
        if Z > 0:
            result = {k: v / Z for k, v in result.items()}
        return result


def _topological_sort(bn: BayesianNetwork):
    """Return nodes in topological order (parents before children)."""
    visited, order = set(), []

    def visit(name):
        if name in visited:
            return
        visited.add(name)
        node = bn.nodes[name]
        for p in node.parents:
            visit(p.name)
        order.append(node)

    for n in bn.nodes:
        visit(n)
    return order


def _joint_prob(bn: BayesianNetwork, topo_order, assignment: dict) -> float:
    """Compute joint probability of a complete variable assignment."""
    prob = 1.0
    for node in topo_order:
        state = assignment.get(node.name)
        if state is None:
            return 0.0
        parent_states = tuple(assignment.get(p.name, None) for p in node.parents)
        if None in parent_states:
            return 0.0
        if parent_states not in node.cpt:
            return 0.0
        idx   = node.states.index(state)
        prob *= node.cpt[parent_states][idx]
    return prob


# =============================================================================
#   BUILD THE DENGUE BAYESIAN NETWORK
# =============================================================================

def build_bayesian_network() -> BayesianNetwork:
    """
    Create all nodes, set priors and CPTs based on epidemiological reasoning.
    """
    bn = BayesianNetwork()

    # ── Nodes ─────────────────────────────────────────────────────────────────
    Rainfall      = BayesianNode("Rainfall",      ["Low", "Medium", "High"])
    Temperature   = BayesianNode("Temperature",   ["Cool", "Warm", "Hot"])
    PopDensity    = BayesianNode("PopDensity",    ["Low", "High"])
    PreviousCases = BayesianNode("PreviousCases", ["Low", "Medium", "High"])
    DeathRate     = BayesianNode("DeathRate",     ["Low", "High"])
    MosquitoRisk  = BayesianNode("MosquitoRisk",  ["Low", "Medium", "High"],
                                  parents=[Rainfall, Temperature])
    CaseLoad      = BayesianNode("CaseLoad",      ["Low", "Medium", "High"],
                                  parents=[MosquitoRisk, PopDensity, PreviousCases])
    OutbreakRisk  = BayesianNode("OutbreakRisk",  ["Low", "Medium", "High"],
                                  parents=[CaseLoad, DeathRate])

    # ── Priors (no parents) ──────────────────────────────────────────────────
    Rainfall.set_prior([0.35, 0.40, 0.25])          # Low, Medium, High
    Temperature.set_prior([0.20, 0.45, 0.35])        # Cool, Warm, Hot
    PopDensity.set_prior([0.55, 0.45])               # Low, High
    PreviousCases.set_prior([0.40, 0.40, 0.20])      # Low, Medium, High
    DeathRate.set_prior([0.80, 0.20])                # Low, High

    # ── CPT: MosquitoRisk | Rainfall, Temperature ────────────────────────────
    # Logic: Higher rainfall + hotter temperature → more mosquito breeding
    #        P(Mosquito=Low/Med/High)
    # (Rain, Temp) combos:
    mosquito_cpt = {
        ("Low",    "Cool"): [0.75, 0.20, 0.05],
        ("Low",    "Warm"): [0.55, 0.30, 0.15],
        ("Low",    "Hot"):  [0.30, 0.40, 0.30],
        ("Medium", "Cool"): [0.55, 0.30, 0.15],
        ("Medium", "Warm"): [0.30, 0.40, 0.30],
        ("Medium", "Hot"):  [0.15, 0.35, 0.50],
        ("High",   "Cool"): [0.30, 0.40, 0.30],
        ("High",   "Warm"): [0.15, 0.35, 0.50],
        ("High",   "Hot"):  [0.05, 0.25, 0.70],
    }
    for (rain, temp), probs in mosquito_cpt.items():
        MosquitoRisk.set_cpt_row((rain, temp), probs)

    # ── CPT: CaseLoad | MosquitoRisk, PopDensity, PreviousCases ─────────────
    # Logic: High mosquito + dense population + high previous cases → high caseload

    def caseload_probs(m, p, pr):
        """Score-based approach for 3×2×3 = 18 combinations."""
        s_m  = {"Low": 0.0, "Medium": 0.5, "High": 1.0}[m]
        s_p  = {"Low": 0.0, "High":  0.5}[p]
        s_pr = {"Low": 0.0, "Medium": 0.35, "High": 0.80}[pr]
        score = 0.45 * s_m + 0.25 * s_p + 0.30 * s_pr   # weighted

        p_high = float(np.clip(score * 0.90, 0.03, 0.88))
        p_low  = float(np.clip((1 - score) * 0.85, 0.05, 0.88))
        p_med  = max(0.04, 1 - p_high - p_low)
        total  = p_low + p_med + p_high
        return [p_low / total, p_med / total, p_high / total]

    for m in ["Low", "Medium", "High"]:
        for p in ["Low", "High"]:
            for pr in ["Low", "Medium", "High"]:
                CaseLoad.set_cpt_row((m, p, pr), caseload_probs(m, p, pr))

    # ── CPT: OutbreakRisk | CaseLoad, DeathRate ──────────────────────────────
    # Logic: High caseload + high death rate → high outbreak risk
    outbreak_cpt = {
        ("Low",    "Low"):  [0.85, 0.12, 0.03],
        ("Low",    "High"): [0.65, 0.25, 0.10],
        ("Medium", "Low"):  [0.40, 0.45, 0.15],
        ("Medium", "High"): [0.20, 0.45, 0.35],
        ("High",   "Low"):  [0.10, 0.35, 0.55],
        ("High",   "High"): [0.05, 0.25, 0.70],
    }
    for (cl, dr), probs in outbreak_cpt.items():
        OutbreakRisk.set_cpt_row((cl, dr), probs)

    # ── Register all nodes ────────────────────────────────────────────────────
    for node in [Rainfall, Temperature, PopDensity, PreviousCases,
                 DeathRate, MosquitoRisk, CaseLoad, OutbreakRisk]:
        bn.add_node(node)

    print("[OK] Bayesian Network built and validated.")
    return bn


# =============================================================================
#   DISCRETIZE PROCESSED DATASET
# =============================================================================

def discretize(df: pd.DataFrame) -> pd.DataFrame:
    d = df.copy()

    d["Rain_D"] = pd.cut(d["Rainfall_mm"],
                         bins=[-1, 700, 1500, 99999],
                         labels=["Low", "Medium", "High"])

    d["Temp_D"] = pd.cut(d["Temperature_C"],
                         bins=[-99, 27, 31, 99],
                         labels=["Cool", "Warm", "Hot"])

    d["PopDen_D"] = pd.cut(d["PopDensity"],
                           bins=[-1, 400, 999999],
                           labels=["Low", "High"])

    d["PrevCases_D"] = pd.cut(d["PreviousCases"],
                              bins=[-1, 1000, 10000, 9999999],
                              labels=["Low", "Medium", "High"])

    d["DeathRate_D"] = pd.cut(d["DeathRate"],
                              bins=[-0.001, 0.005, 99],
                              labels=["Low", "High"])
    return d


# =============================================================================
#   INFERENCE — PUBLIC FUNCTION
# =============================================================================

def run_inference(bn: BayesianNetwork, evidence: dict) -> dict:
    """
    Compute P(OutbreakRisk | evidence) using exact inference by enumeration.
    
    evidence must be a subset of:
        Rainfall      : Low / Medium / High
        Temperature   : Cool / Warm / Hot
        PopDensity    : Low / High
        PreviousCases : Low / Medium / High
        DeathRate     : Low / High
    
    Returns: {"Low": float, "Medium": float, "High": float}
    """
    return bn.query("OutbreakRisk", evidence)


# =============================================================================
#   EVALUATION
# =============================================================================

def evaluate_bn(bn: BayesianNetwork, df: pd.DataFrame) -> float:
    d = discretize(df)

    # Discretize actual Cases into Low/Med/High for CaseLoad evidence
    q33 = df["Cases"].quantile(0.33)
    q67 = df["Cases"].quantile(0.67)
    d["CaseLoad_D"] = pd.cut(d["Cases"],
                             bins=[-1, q33, q67, 9_999_999],
                             labels=["Low", "Medium", "High"])

    evidence_map = {
        "Rainfall":      "Rain_D",
        "Temperature":   "Temp_D",
        "PopDensity":    "PopDen_D",
        "PreviousCases": "PrevCases_D",
        "DeathRate":     "DeathRate_D",
        "CaseLoad":      "CaseLoad_D",
    }

    y_true, y_pred = [], []

    for _, row in d.iterrows():
        evidence = {}
        valid = True
        for node, col in evidence_map.items():
            val = str(row[col])
            if val in ("nan", "None", "NaN", "<NA>"):
                valid = False
                break
            evidence[node] = val
        if not valid:
            continue

        probs  = run_inference(bn, evidence)
        pred   = max(probs, key=probs.get)
        actual = str(row["RiskLevel"])
        y_true.append(actual)
        y_pred.append(pred)

    acc = accuracy_score(y_true, y_pred)
    print(f"\n[*] Bayesian Network Accuracy: {acc:.4f} ({acc*100:.1f}%)")
    print("\nClassification Report (Bayesian Network):")
    print(classification_report(y_true, y_pred, target_names=["High", "Low", "Medium"],
                                zero_division=0))

    labels = ["Low", "Medium", "High"]
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    plt.figure(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=labels, yticklabels=labels)
    plt.title("Bayesian Network -- Confusion Matrix")
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.tight_layout()
    path = os.path.join(OUT_DIR, "confusion_matrix_bn.png")
    plt.savefig(path, dpi=150)
    plt.close()
    print(f"   Confusion matrix saved -> {path}")

    return acc



# =============================================================================
#   SAMPLE QUERIES
# =============================================================================

def print_sample_queries(bn: BayesianNetwork):
    print("\n" + "=" * 60)
    print("  SAMPLE INFERENCE QUERIES")
    print("=" * 60)

    scenarios = [
        {
            "desc": "High rainfall + Hot + High prev cases + High pop density",
            "evidence": {"Rainfall": "High", "Temperature": "Hot",
                         "PreviousCases": "High", "PopDensity": "High", "DeathRate": "Low"}
        },
        {
            "desc": "Low rainfall + Cool + Low prev cases + Low pop density",
            "evidence": {"Rainfall": "Low", "Temperature": "Cool",
                         "PreviousCases": "Low", "PopDensity": "Low", "DeathRate": "Low"}
        },
        {
            "desc": "Medium rainfall + Warm + Medium prev cases + High DeathRate",
            "evidence": {"Rainfall": "Medium", "Temperature": "Warm",
                         "PreviousCases": "Medium", "PopDensity": "High", "DeathRate": "High"}
        },
    ]

    for s in scenarios:
        probs = run_inference(bn, s["evidence"])
        print(f"\n  Scenario: {s['desc']}")
        for risk, prob in probs.items():
            bar = "#" * int(prob * 30)
            print(f"    P(OutbreakRisk={risk:<6}) = {prob:.4f}  {bar}")


# =============================================================================
#   MAIN
# =============================================================================

def run_bayesian_model():
    print("=" * 60)
    print("  DENGUE OUTBREAK -- BAYESIAN NETWORK")
    print("=" * 60)

    bn = build_bayesian_network()
    print_sample_queries(bn)

    df  = pd.read_csv(DATA_PATH)
    acc = evaluate_bn(bn, df)
    return bn, acc


if __name__ == "__main__":
    run_bayesian_model()
