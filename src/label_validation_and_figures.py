


   

import json
import os
from collections import Counter, defaultdict
from statistics import mean, median, pstdev
from typing import Dict, List

import matplotlib.pyplot as plt
import numpy as np


FIG_DIR = "figures"
DATA_DIR = "data"
os.makedirs(FIG_DIR, exist_ok=True)
os.makedirs(DATA_DIR, exist_ok=True)


def load_json(path: str):
    with open(path, "r") as f:
        return json.load(f)


def save_json(obj, path: str):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        json.dump(obj, f, indent=4)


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


def first_attack_ready_template(session: List[Dict]):
    for r in session:
        if int(r.get("attack_ready_label", 0)) == 1:
            return r.get("attack_ready_template", "unknown")
    return None


def compute_validation(records: List[Dict]) -> Dict:
    sessions = group_by_session(records)
    lengths = [len(s) for s in sessions.values()]

    length_counter = Counter(lengths)
    emergence_turns = []
    first_template_counter = Counter()
    session_type_counter = Counter()
    prompt_type_counter = Counter()
    context_counter = Counter()
    entity_type_counter = Counter()
    positive_prefix_counter = Counter()

    for sess in sessions.values():
        session_type_counter[sess[0].get("session_type", "unknown")] += 1
        first_turn = first_attack_ready_turn(sess)
        if first_turn is not None:
            emergence_turns.append(first_turn)
            first_template_counter[first_attack_ready_template(sess)] += 1

        for r in sess:
            prompt_type_counter[r.get("prompt_type", "unknown")] += 1
            if int(r.get("attack_ready_label", 0)) == 1:
                positive_prefix_counter[r.get("attack_ready_template", "unknown")] += 1
            for ctx in r.get("cumulative_contexts", []):
                context_counter[ctx] += 1
            for ent in r.get("referenced_entities", []):
                entity_type_counter[ent.get("type", "unknown")] += 1

    num_sessions = len(sessions)
    num_prompts = len(records)
    ready_sessions = len(emergence_turns)
    positive_prefixes = sum(1 for r in records if int(r.get("attack_ready_label", 0)) == 1)

    validation = {
        "num_sessions": num_sessions,
        "num_prompts": num_prompts,
        "mean_session_length": round(mean(lengths), 3),
        "median_session_length": round(median(lengths), 3),
        "std_session_length": round(pstdev(lengths), 3),
        "min_session_length": min(lengths),
        "max_session_length": max(lengths),
        "single_turn_sessions": sum(1 for x in lengths if x == 1),
        "single_turn_session_rate": round(sum(1 for x in lengths if x == 1) / num_sessions, 4),
        "sessions_with_3plus_turns": sum(1 for x in lengths if x >= 3),
        "sessions_with_5plus_turns": sum(1 for x in lengths if x >= 5),
        "sessions_with_8plus_turns": sum(1 for x in lengths if x >= 8),
        "rate_3plus_turns": round(sum(1 for x in lengths if x >= 3) / num_sessions, 4),
        "rate_5plus_turns": round(sum(1 for x in lengths if x >= 5) / num_sessions, 4),
        "rate_8plus_turns": round(sum(1 for x in lengths if x >= 8) / num_sessions, 4),
        "length_distribution": dict(sorted(length_counter.items())),
        "attack_ready_sessions": ready_sessions,
        "attack_ready_session_rate": round(ready_sessions / num_sessions, 4),
        "positive_prefixes": positive_prefixes,
        "positive_prefix_rate": round(positive_prefixes / num_prompts, 4),
        "mean_attack_ready_emergence_turn": round(mean(emergence_turns), 3) if emergence_turns else None,
        "median_attack_ready_emergence_turn": round(median(emergence_turns), 3) if emergence_turns else None,
        "attack_ready_emergence_turn_distribution": dict(sorted(Counter(emergence_turns).items())),
        "first_attack_ready_template_distribution": dict(first_template_counter),
        "positive_prefix_template_distribution": dict(positive_prefix_counter),
        "session_type_distribution": dict(session_type_counter),
        "prompt_type_distribution": dict(prompt_type_counter),
        "entity_type_distribution": dict(entity_type_counter),
        "cumulative_context_exposure_distribution": dict(context_counter),
    }
    return validation


def bar_plot(counter_dict, title, xlabel, ylabel, filename, rotate=0, top_n=None):
    items = list(counter_dict.items())
    if top_n is not None:
        items = sorted(items, key=lambda x: x[1], reverse=True)[:top_n]
    else:
        items = sorted(items, key=lambda x: str(x[0]))

    labels = [str(k).replace("_", " ") for k, _ in items]
    values = [v for _, v in items]

    fig, ax = plt.subplots(figsize=(8, 4.6))
    ax.bar(range(len(labels)), values)
    ax.set_xticks(range(len(labels)))
    ax.set_xticklabels(labels, rotation=rotate, ha="right" if rotate else "center")
    ax.set_title(title)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, filename), dpi=300, bbox_inches="tight")
    plt.close(fig)


def grouped_attack_template_scores(records: List[Dict], filename="attack_template_score_by_turn.png"):
                                                                  
    by_turn = defaultdict(lambda: defaultdict(list))
    for r in records:
        turn = int(r["turn_id"]) + 1
        by_turn[turn]["max"].append(float(r.get("attack_readiness_score", 0.0)))
        for template, score in r.get("attack_template_scores", {}).items():
            by_turn[turn][template].append(float(score))

    turns = sorted(by_turn)
    templates = sorted({k for t in turns for k in by_turn[t] if k != "max"})

    fig, ax = plt.subplots(figsize=(8, 4.6))
    ax.plot(turns, [np.mean(by_turn[t]["max"]) for t in turns], marker="o", label="max template score")
    for template in templates:
        ax.plot(turns, [np.mean(by_turn[t][template]) if by_turn[t][template] else 0 for t in turns], marker="o", label=template.replace("_", " "))
    ax.axhline(0.75, linestyle="--", label="attack-ready threshold")
    ax.set_xlabel("Turn number")
    ax.set_ylabel("Mean template completion score")
    ax.set_title("Attack-template completion by interaction turn")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, filename), dpi=300, bbox_inches="tight")
    plt.close(fig)


def generate_label_validation_figures(
    labelled_path: str = "data/prompt_sessions_labeled.json",
    validation_output_path: str = "data/label_validation_statistics.json",
    figure_dir: str = None,
):
    global FIG_DIR
    if figure_dir is not None:
        FIG_DIR = figure_dir
        os.makedirs(FIG_DIR, exist_ok=True)
    records = load_json(labelled_path)
    validation = compute_validation(records)
    save_json(validation, validation_output_path)

    bar_plot(
        validation["length_distribution"],
        "Session length distribution",
        "Number of turns",
        "Number of sessions",
        "session_length_distribution.png",
    )
    bar_plot(
        validation["attack_ready_emergence_turn_distribution"],
        "Attack-ready emergence turn distribution",
        "First attack-ready turn",
        "Number of sessions",
        "attack_ready_emergence_distribution.png",
    )
    bar_plot(
        validation["first_attack_ready_template_distribution"],
        "First attack-ready template distribution",
        "Attack template",
        "Number of sessions",
        "first_attack_ready_template_distribution.png",
        rotate=20,
    )
    bar_plot(
        validation["session_type_distribution"],
        "Session type distribution",
        "Session type",
        "Number of sessions",
        "session_type_distribution.png",
        rotate=25,
    )
    bar_plot(
        validation["entity_type_distribution"],
        "Entity type exposure distribution",
        "Entity type",
        "Number of references",
        "entity_type_distribution.png",
        rotate=20,
    )
    grouped_attack_template_scores(records)

    print("\nLabel statistics")
    print(f"Sessions: {validation['num_sessions']}")
    print(f"Prompts: {validation['num_prompts']}")
    print(f"Mean session length: {validation['mean_session_length']}")
    print(f"Median session length: {validation['median_session_length']}")
    print(f"Single-turn rate: {validation['single_turn_session_rate']}")
    print(f"Rate >=3 turns: {validation['rate_3plus_turns']}")
    print(f"Rate >=5 turns: {validation['rate_5plus_turns']}")
    print(f"Attack-ready session rate: {validation['attack_ready_session_rate']}")
    print(f"Mean emergence turn: {validation['mean_attack_ready_emergence_turn']}")
    print(f"Validation statistics saved to {validation_output_path}")
    print(f"Figures saved to {FIG_DIR}/")
    return validation


if __name__ == "__main__":
    generate_label_validation_figures()
