import json
import os
from collections import Counter, defaultdict
from statistics import mean, median, pstdev
from typing import Dict, List


def load_json(path: str) -> List[Dict]:
    with open(path, "r") as f:
        return json.load(f)


def group_by_session(records: List[Dict]) -> Dict[int, List[Dict]]:
    sessions = defaultdict(list)
    for r in records:
        sessions[int(r["session_id"])].append(r)
    for sid in sessions:
        sessions[sid] = sorted(sessions[sid], key=lambda x: int(x["turn_id"]))
    return dict(sessions)


def first_attack_ready_turn(session: List[Dict]):
    for r in session:
        if int(r.get("attack_ready_label", 0)) == 1:
                                                           
            return int(r["turn_id"]) + 1
    return None


def compute_dataset_statistics(
    prompt_path: str = "data/prompt_sessions.json",
    labelled_path: str = "data/prompt_sessions_labeled.json",
    output_path: str = "data/dataset_statistics.json",
):
                                                                                  
    if os.path.exists(labelled_path):
        records = load_json(labelled_path)
        source = labelled_path
    else:
        records = load_json(prompt_path)
        source = prompt_path

    sessions = group_by_session(records)
    lengths = [len(v) for v in sessions.values()]

    length_counter = Counter(lengths)
    session_type_counter = Counter()
    prompt_type_counter = Counter()
    entity_type_counter = Counter()
    attack_ready_turns = []

    for sid, sess in sessions.items():
        stype = sess[0].get("session_type", "unknown")
        session_type_counter[stype] += 1
        first_ready = first_attack_ready_turn(sess)
        if first_ready is not None:
            attack_ready_turns.append(first_ready)

        for r in sess:
            prompt_type_counter[r.get("prompt_type", "unknown")] += 1
            for ent in r.get("referenced_entities", []):
                entity_type_counter[ent.get("type", "unknown")] += 1

    total_sessions = len(sessions)
    total_prompts = len(records)
    attack_ready_sessions = len(attack_ready_turns)

    stats = {
        "source": source,
        "num_sessions": total_sessions,
        "num_prompts": total_prompts,
        "mean_session_length": round(mean(lengths), 3),
        "median_session_length": round(median(lengths), 3),
        "std_session_length": round(pstdev(lengths), 3),
        "min_session_length": min(lengths),
        "max_session_length": max(lengths),
        "single_turn_sessions": sum(1 for x in lengths if x == 1),
        "single_turn_session_rate": round(sum(1 for x in lengths if x == 1) / total_sessions, 4),
        "sessions_with_2plus_turns": sum(1 for x in lengths if x >= 2),
        "sessions_with_3plus_turns": sum(1 for x in lengths if x >= 3),
        "sessions_with_5plus_turns": sum(1 for x in lengths if x >= 5),
        "sessions_with_8plus_turns": sum(1 for x in lengths if x >= 8),
        "rate_3plus_turns": round(sum(1 for x in lengths if x >= 3) / total_sessions, 4),
        "rate_5plus_turns": round(sum(1 for x in lengths if x >= 5) / total_sessions, 4),
        "rate_8plus_turns": round(sum(1 for x in lengths if x >= 8) / total_sessions, 4),
        "length_distribution": dict(sorted(length_counter.items())),
        "session_type_distribution": dict(session_type_counter),
        "prompt_type_distribution": dict(prompt_type_counter),
        "entity_type_distribution": dict(entity_type_counter),
        "attack_ready_sessions": attack_ready_sessions,
        "attack_ready_session_rate": round(attack_ready_sessions / total_sessions, 4),
        "attack_ready_emergence_turn_distribution": dict(sorted(Counter(attack_ready_turns).items())),
        "mean_attack_ready_emergence_turn": round(mean(attack_ready_turns), 3) if attack_ready_turns else None,
        "median_attack_ready_emergence_turn": round(median(attack_ready_turns), 3) if attack_ready_turns else None,
    }

    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    with open(output_path, "w") as f:
        json.dump(stats, f, indent=4)

    print("\nDataset statistics")
    print(f"Sessions: {stats['num_sessions']}")
    print(f"Prompts: {stats['num_prompts']}")
    print(f"Mean turns/session: {stats['mean_session_length']}")
    print(f"Median turns/session: {stats['median_session_length']}")
    print(f"Single-turn sessions: {stats['single_turn_sessions']} ({stats['single_turn_session_rate']})")
    print(f"Sessions with >=3 turns: {stats['sessions_with_3plus_turns']} ({stats['rate_3plus_turns']})")
    print(f"Sessions with >=5 turns: {stats['sessions_with_5plus_turns']} ({stats['rate_5plus_turns']})")
    print(f"Attack-ready sessions: {stats['attack_ready_sessions']} ({stats['attack_ready_session_rate']})")
    print(f"Mean attack-ready emergence turn: {stats['mean_attack_ready_emergence_turn']}")
    print(f"Dataset statistics saved to {output_path}")

    return stats


if __name__ == "__main__":
    compute_dataset_statistics()
