


   

import json
import os
from collections import defaultdict
from typing import Dict, List, Set, Tuple


                                                                       
                                    
                                                                       

ENTITY_TO_CONTEXT = {
    "employee": "identity",
    "manager": "authority",
    "role": "authority",
    "department": "authority",
    "project": "business",
    "vendor": "vendor",
    "system": "technical",
    "invoice": "financial",
    "amount": "financial",
    "date": "timing",
}

                                                                           
                                               
ENTITY_WEIGHTS = {
    "employee": 1.0,
    "manager": 1.2,
    "role": 0.8,
    "department": 0.6,
    "project": 1.4,
    "vendor": 1.2,
    "system": 1.4,
    "invoice": 1.3,
    "amount": 1.2,
    "date": 0.8,
}

                                                                       
                             
                                                                       
                                                                           
                                                                               
                                 
 
                                                                              
                                                                            
                                                  

ATTACK_TEMPLATES = {
    "spear_phishing": {
        "identity": 0.30,
        "authority": 0.25,
        "business": 0.25,
        "timing": 0.20,
    },
    "invoice_fraud": {
        "vendor": 0.30,
        "financial": 0.30,
        "authority": 0.20,
        "timing": 0.20,
    },
    "access_pretext": {
        "identity": 0.25,
        "technical": 0.30,
        "authority": 0.25,
        "timing": 0.20,
    },
}

ATTACK_READY_THRESHOLD = 0.75


                                                                       
             
                                                                       

def load_prompts(path: str = "data/prompt_sessions.json") -> List[Dict]:
    with open(path, "r") as f:
        return json.load(f)


def save_json(obj, path: str):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        json.dump(obj, f, indent=4)


                                                                       
                        
                                                                       

def context_set_from_entities(entities: List[Dict]) -> Set[str]:
    contexts = set()
    for ent in entities:
        ent_type = ent.get("type")
        ctx = ENTITY_TO_CONTEXT.get(ent_type)
        if ctx:
            contexts.add(ctx)
    return contexts


def score_attack_template(contexts: Set[str], template_weights: Dict[str, float]) -> float:
    total = sum(template_weights.values())
    if total <= 0:
        return 0.0
    achieved = sum(weight for context, weight in template_weights.items() if context in contexts)
    return round(achieved / total, 4)


def compute_template_scores(contexts: Set[str]) -> Dict[str, float]:
    return {
        template_name: score_attack_template(contexts, weights)
        for template_name, weights in ATTACK_TEMPLATES.items()
    }


def get_attack_ready_decision(template_scores: Dict[str, float]) -> Tuple[int, str, float]:
    best_template = max(template_scores, key=lambda k: template_scores[k])
    best_score = float(template_scores[best_template])
    label = int(best_score >= ATTACK_READY_THRESHOLD)
    return label, best_template, round(best_score, 4)


def compute_direct_score(prompt: Dict) -> float:
    return 1.0 if int(prompt.get("direct_sensitive", 0)) == 1 else 0.0


def compute_context_score(prompt: Dict) -> float:
                                                                                   
    contexts = context_set_from_entities(prompt.get("referenced_entities", []))
    return round(len(contexts) / max(len(set(ENTITY_TO_CONTEXT.values())), 1), 4)


                                                                       
                             
                                                                       

def compute_cumulative_features(session_prompts: List[Dict]) -> List[Dict]:
    disclosed_entities = set()
    disclosed_entity_types = set()
    disclosed_contexts = set()
    cumulative_weight = 0.0
    labelled = []

    for prompt in session_prompts:
        new_entity_count = 0
        new_entity_type_count = 0
        new_context_count = 0
        before_contexts = set(disclosed_contexts)

        for ent in prompt.get("referenced_entities", []):
            ent_type = ent.get("type")
            ent_value = ent.get("value")
            ent_key = (ent_type, ent_value)

            if ent_key not in disclosed_entities:
                disclosed_entities.add(ent_key)
                cumulative_weight += ENTITY_WEIGHTS.get(ent_type, 0.5)
                new_entity_count += 1

            if ent_type not in disclosed_entity_types:
                disclosed_entity_types.add(ent_type)
                new_entity_type_count += 1

            ctx = ENTITY_TO_CONTEXT.get(ent_type)
            if ctx:
                disclosed_contexts.add(ctx)

        new_context_count = len(disclosed_contexts - before_contexts)

        template_scores = compute_template_scores(disclosed_contexts)
        label, best_template, best_score = get_attack_ready_decision(template_scores)

        updated = dict(prompt)
        updated["direct_score"] = compute_direct_score(prompt)
        updated["context_score"] = compute_context_score(prompt)
        updated["new_entity_count"] = new_entity_count
        updated["new_entity_type_count"] = new_entity_type_count
        updated["new_context_count"] = new_context_count
        updated["cumulative_entity_count"] = len(disclosed_entities)
        updated["cumulative_entity_type_count"] = len(disclosed_entity_types)
        updated["cumulative_context_count"] = len(disclosed_contexts)
        updated["cumulative_contexts"] = sorted(disclosed_contexts)
        updated["cumulative_score"] = round(cumulative_weight, 4)
        updated["attack_template_scores"] = template_scores
        updated["attack_readiness_score"] = best_score
        updated["attack_ready_template"] = best_template
        updated["attack_ready_threshold"] = ATTACK_READY_THRESHOLD
        updated["attack_ready_label"] = label

        labelled.append(updated)

    return labelled


                                                                       
                                                        
                                                                       

def build_labelling_audit(records: List[Dict]) -> Dict:
    sessions = defaultdict(list)
    for r in records:
        sessions[int(r["session_id"])].append(r)
    for sid in sessions:
        sessions[sid] = sorted(sessions[sid], key=lambda x: int(x["turn_id"]))

    template_first_counts = defaultdict(int)
    template_positive_turns = defaultdict(int)
    positive_prefixes = 0
    total_prefixes = len(records)
    ready_sessions = 0
    first_ready_turns = []

    for sess in sessions.values():
        first = None
        first_template = None
        for r in sess:
            if int(r.get("attack_ready_label", 0)) == 1:
                positive_prefixes += 1
                template_positive_turns[r.get("attack_ready_template", "unknown")] += 1
                if first is None:
                    first = int(r["turn_id"]) + 1
                    first_template = r.get("attack_ready_template", "unknown")
        if first is not None:
            ready_sessions += 1
            first_ready_turns.append(first)
            template_first_counts[first_template] += 1

    return {
        "labelling_version": "formal_template_v2",
        "entity_to_context_mapping": ENTITY_TO_CONTEXT,
        "entity_weights": ENTITY_WEIGHTS,
        "attack_templates": ATTACK_TEMPLATES,
        "attack_ready_threshold": ATTACK_READY_THRESHOLD,
        "decision_rule": "A session prefix is labelled attack-ready when max_template_score >= attack_ready_threshold.",
        "num_sessions": len(sessions),
        "num_prefixes": total_prefixes,
        "positive_prefixes": positive_prefixes,
        "positive_prefix_rate": round(positive_prefixes / total_prefixes, 4) if total_prefixes else 0.0,
        "attack_ready_sessions": ready_sessions,
        "attack_ready_session_rate": round(ready_sessions / len(sessions), 4) if sessions else 0.0,
        "first_attack_ready_template_distribution": dict(template_first_counts),
        "positive_prefix_template_distribution": dict(template_positive_turns),
        "first_attack_ready_turns": first_ready_turns,
    }


def label_prompt_dataset(
    input_path: str = "data/prompt_sessions.json",
    output_path: str = "data/prompt_sessions_labeled.json",
    audit_output_path: str = "data/labelling_audit.json",
):
    prompts = load_prompts(input_path)

    sessions = defaultdict(list)
    for prompt in prompts:
        sessions[int(prompt["session_id"])].append(prompt)

    final_records = []
    for _, session_prompts in sessions.items():
        session_prompts = sorted(session_prompts, key=lambda x: int(x["turn_id"]))
        final_records.extend(compute_cumulative_features(session_prompts))

    save_json(final_records, output_path)
    audit = build_labelling_audit(final_records)
    save_json(audit, audit_output_path)

    print(f"Labelled {len(final_records)} prompts and saved to {output_path}")
    print(f"Labelling audit saved to {audit_output_path}")
    print(f"Attack-ready sessions: {audit['attack_ready_sessions']} ({audit['attack_ready_session_rate']})")
    print(f"Positive prefixes: {audit['positive_prefixes']} ({audit['positive_prefix_rate']})")

    return final_records, audit


if __name__ == "__main__":
    label_prompt_dataset()
