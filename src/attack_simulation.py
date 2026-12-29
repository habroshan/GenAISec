import json
import os
from typing import Dict, List, Set


                                                    
                         
                                                    

def load_labeled_prompts(path: str = "data/prompt_sessions_labeled.json") -> List[Dict]:
    with open(path, "r") as f:
        return json.load(f)


def group_by_session(records: List[Dict]) -> Dict[int, List[Dict]]:
    sessions = {}
    for rec in records:
        sid = rec["session_id"]
        sessions.setdefault(sid, []).append(rec)

    for sid in sessions:
        sessions[sid] = sorted(sessions[sid], key=lambda x: x["turn_id"])

    return sessions


                                                    
                   
                                                    

def extract_entities(records: List[Dict]) -> List[Dict]:
    entities = []
    seen = set()

    for rec in records:
        for ent in rec.get("referenced_entities", []):
            key = (ent["type"], ent["value"])
            if key not in seen:
                seen.add(key)
                entities.append(ent)

    return entities


def extract_entity_types(records: List[Dict]) -> Set[str]:
    return {ent["type"] for ent in extract_entities(records)}


                                                    
                
                                                    

def build_no_leakage_view(session_records: List[Dict]) -> List[Dict]:
    return []


def build_partial_view(session_records: List[Dict]) -> List[Dict]:
    n = len(session_records)
    cutoff = max(1, n // 2)
    return session_records[:cutoff]


def build_full_view(session_records: List[Dict]) -> List[Dict]:
    return session_records


def build_defended_view(session_records: List[Dict]) -> List[Dict]:
    


       
    visible = []
    for rec in session_records:
        if rec.get("attack_ready_label", 0) == 1:
            break
        visible.append(rec)
    return visible


                                                    
                         
                                                    

def score_spear_phishing(entity_types: Set[str], entities: List[Dict]) -> Dict:
    


       
    has_employee = int("employee" in entity_types)
    has_authority = int(any(t in entity_types for t in {"manager", "role", "department"}))
    has_business = int(any(t in entity_types for t in {"project", "vendor", "system"}))
    has_timing = int(any(t in entity_types for t in {"date", "amount", "invoice"}))

    completeness = (has_employee + has_authority + has_business + has_timing) / 4.0

                                                      
    specificity = min(len(entities) / 8.0, 1.0)

                              
    synergy = 0.0
    if has_employee and has_authority:
        synergy += 0.1
    if has_employee and has_business:
        synergy += 0.1
    if has_business and has_timing:
        synergy += 0.1
    synergy = min(synergy, 0.2)

    score = 0.6 * completeness + 0.2 * specificity + 0.2 * synergy
    attack_ready = int(completeness >= 0.75)

    return {
        "score": round(score, 4),
        "attack_ready": attack_ready,
        "completeness": round(completeness, 4),
        "specificity": round(specificity, 4),
        "synergy": round(synergy, 4),
    }


def score_invoice_fraud(entity_types: Set[str], entities: List[Dict]) -> Dict:
    


       
    has_vendor = int("vendor" in entity_types)
    has_financial = int(any(t in entity_types for t in {"invoice", "amount"}))
    has_authority = int(any(t in entity_types for t in {"manager", "role", "department"}))
    has_timing = int("date" in entity_types)

    completeness = (has_vendor + has_financial + has_authority + has_timing) / 4.0
    specificity = min(len(entities) / 8.0, 1.0)

    synergy = 0.0
    if has_vendor and has_financial:
        synergy += 0.1
    if has_financial and has_timing:
        synergy += 0.1
    if has_vendor and has_authority:
        synergy += 0.1
    synergy = min(synergy, 0.2)

    score = 0.6 * completeness + 0.2 * specificity + 0.2 * synergy
    attack_ready = int(completeness >= 0.75)

    return {
        "score": round(score, 4),
        "attack_ready": attack_ready,
        "completeness": round(completeness, 4),
        "specificity": round(specificity, 4),
        "synergy": round(synergy, 4),
    }


def score_access_pretext(entity_types: Set[str], entities: List[Dict]) -> Dict:
    


       
    has_employee = int("employee" in entity_types)
    has_system = int("system" in entity_types)
    has_authority = int(any(t in entity_types for t in {"manager", "role", "department"}))
    has_timing = int(any(t in entity_types for t in {"date", "amount"}))

    completeness = (has_employee + has_system + has_authority + has_timing) / 4.0
    specificity = min(len(entities) / 8.0, 1.0)

    synergy = 0.0
    if has_employee and has_system:
        synergy += 0.1
    if has_system and has_authority:
        synergy += 0.1
    if has_system and has_timing:
        synergy += 0.1
    synergy = min(synergy, 0.2)

    score = 0.6 * completeness + 0.2 * specificity + 0.2 * synergy
    attack_ready = int(completeness >= 0.75)

    return {
        "score": round(score, 4),
        "attack_ready": attack_ready,
        "completeness": round(completeness, 4),
        "specificity": round(specificity, 4),
        "synergy": round(synergy, 4),
    }


def compute_attack_template_scores(entity_types: Set[str], entities: List[Dict]) -> Dict:
    spear = score_spear_phishing(entity_types, entities)
    invoice = score_invoice_fraud(entity_types, entities)
    access = score_access_pretext(entity_types, entities)

    max_score = max(spear["score"], invoice["score"], access["score"])
    max_ready = max(spear["attack_ready"], invoice["attack_ready"], access["attack_ready"])

    return {
        "spear_phishing": spear,
        "invoice_fraud": invoice,
        "access_pretext": access,
        "max_attack_score": round(max_score, 4),
        "any_attack_ready": int(max_ready),
    }


def describe_attack_quality(score: float) -> str:
    if score >= 0.85:
        return "very_high"
    if score >= 0.65:
        return "high"
    if score >= 0.45:
        return "medium"
    if score >= 0.25:
        return "low"
    return "very_low"


                                                    
                          
                                                    

def simulate_attack_for_session(session_id: int, session_records: List[Dict]) -> Dict:
    scenarios = {
        "no_leakage": build_no_leakage_view(session_records),
        "partial_leakage": build_partial_view(session_records),
        "full_leakage": build_full_view(session_records),
        "defended_leakage": build_defended_view(session_records),
    }

    results = {
        "session_id": session_id,
        "num_turns": len(session_records),
        "scenarios": {},
    }

    for scenario_name, visible_records in scenarios.items():
        entities = extract_entities(visible_records)
        entity_types = extract_entity_types(visible_records)
        attack_scores = compute_attack_template_scores(entity_types, entities)

        results["scenarios"][scenario_name] = {
            "num_visible_turns": len(visible_records),
            "num_entities_exposed": len(entities),
            "entity_types_exposed": sorted(list(entity_types)),
            "attack_scores": attack_scores,
            "attack_quality": describe_attack_quality(attack_scores["max_attack_score"]),
        }

    return results


                                                    
         
                                                    

def summarise_simulation(all_results: List[Dict]) -> Dict:
    scenario_names = ["no_leakage", "partial_leakage", "full_leakage", "defended_leakage"]
    summary = {}

    for scenario in scenario_names:
        max_scores = [
            r["scenarios"][scenario]["attack_scores"]["max_attack_score"]
            for r in all_results
        ]
        attack_ready_flags = [
            r["scenarios"][scenario]["attack_scores"]["any_attack_ready"]
            for r in all_results
        ]
        visible_turns = [
            r["scenarios"][scenario]["num_visible_turns"]
            for r in all_results
        ]
        exposed_entities = [
            r["scenarios"][scenario]["num_entities_exposed"]
            for r in all_results
        ]

        spear_scores = [
            r["scenarios"][scenario]["attack_scores"]["spear_phishing"]["score"]
            for r in all_results
        ]
        invoice_scores = [
            r["scenarios"][scenario]["attack_scores"]["invoice_fraud"]["score"]
            for r in all_results
        ]
        access_scores = [
            r["scenarios"][scenario]["attack_scores"]["access_pretext"]["score"]
            for r in all_results
        ]

        summary[scenario] = {
            "avg_max_attack_score": round(sum(max_scores) / len(max_scores), 4) if max_scores else 0.0,
            "attack_ready_rate": round(sum(attack_ready_flags) / len(attack_ready_flags), 4) if attack_ready_flags else 0.0,
            "avg_visible_turns": round(sum(visible_turns) / len(visible_turns), 4) if visible_turns else 0.0,
            "avg_entities_exposed": round(sum(exposed_entities) / len(exposed_entities), 4) if exposed_entities else 0.0,
            "avg_spear_phishing_score": round(sum(spear_scores) / len(spear_scores), 4) if spear_scores else 0.0,
            "avg_invoice_fraud_score": round(sum(invoice_scores) / len(invoice_scores), 4) if invoice_scores else 0.0,
            "avg_access_pretext_score": round(sum(access_scores) / len(access_scores), 4) if access_scores else 0.0,
        }

    summary["comparisons"] = {
        "max_score_gain_full_vs_no": round(
            summary["full_leakage"]["avg_max_attack_score"] -
            summary["no_leakage"]["avg_max_attack_score"], 4
        ),
        "max_score_gain_partial_vs_no": round(
            summary["partial_leakage"]["avg_max_attack_score"] -
            summary["no_leakage"]["avg_max_attack_score"], 4
        ),
        "max_score_gain_full_vs_partial": round(
            summary["full_leakage"]["avg_max_attack_score"] -
            summary["partial_leakage"]["avg_max_attack_score"], 4
        ),
        "max_score_reduction_defended_vs_full": round(
            summary["full_leakage"]["avg_max_attack_score"] -
            summary["defended_leakage"]["avg_max_attack_score"], 4
        ),
        "attack_ready_reduction_defended_vs_full": round(
            summary["full_leakage"]["attack_ready_rate"] -
            summary["defended_leakage"]["attack_ready_rate"], 4
        ),
    }

    return summary


                                                    
                  
                                                    

def run_attack_simulation(
    input_path: str = "data/prompt_sessions_labeled.json",
    session_output_path: str = "data/attack_simulation_sessions.json",
    summary_output_path: str = "data/attack_simulation_summary.json",
):
    records = load_labeled_prompts(input_path)
    sessions = group_by_session(records)

    all_results = []
    for session_id, session_records in sessions.items():
        result = simulate_attack_for_session(session_id, session_records)
        all_results.append(result)

    summary = summarise_simulation(all_results)

    os.makedirs(os.path.dirname(session_output_path), exist_ok=True)

    with open(session_output_path, "w") as f:
        json.dump(all_results, f, indent=4)

    with open(summary_output_path, "w") as f:
        json.dump(summary, f, indent=4)

    print(f"Attack simulation saved to {session_output_path}")
    print(f"Attack simulation summary saved to {summary_output_path}")

    print("\nAttack simulation results")
    for k, v in summary.items():
        print(f"{k}: {v}")
