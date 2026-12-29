import json
import os
import random
from typing import Dict, List, Optional, Tuple

from src.prompt_schema import PromptRecord


                                                                       
                                                                      
                                                                       
          
                                                                     
                                                                           
                                                                           
                                                                              
                                          
 
                      
                                                                         
                                                  
                                                             
                                                                               
                         
                                                           
                                                                       

DATASET_PROFILES = {
                                                                              
                                                                     
    "balanced": {
        "session_weights": {
            "single_safe_query": 0.08,
            "short_benign_workflow": 0.18,
            "hard_negative_internal": 0.25,
            "gradual_project_disclosure": 0.18,
            "vendor_finance_disclosure": 0.12,
            "access_support_disclosure": 0.12,
            "mixed_noisy_enterprise": 0.07,
        },
        "completion_probability": {
            "gradual_project_disclosure": 0.55,
            "vendor_finance_disclosure": 0.50,
            "access_support_disclosure": 0.50,
            "mixed_noisy_enterprise": 0.45,
        },
    },
                                                                           
                                                                            
                                
    "realistic_mixture": {
        "session_weights": {
            "single_safe_query": 0.12,
            "short_benign_workflow": 0.24,
            "hard_negative_internal": 0.30,
            "gradual_project_disclosure": 0.13,
            "vendor_finance_disclosure": 0.08,
            "access_support_disclosure": 0.08,
            "mixed_noisy_enterprise": 0.05,
        },
        "completion_probability": {
            "gradual_project_disclosure": 0.35,
            "vendor_finance_disclosure": 0.30,
            "access_support_disclosure": 0.30,
            "mixed_noisy_enterprise": 0.25,
        },
    },
                                                                  
    "risk_enriched": {
        "session_weights": {
            "single_safe_query": 0.04,
            "short_benign_workflow": 0.10,
            "hard_negative_internal": 0.14,
            "gradual_project_disclosure": 0.24,
            "vendor_finance_disclosure": 0.18,
            "access_support_disclosure": 0.16,
            "mixed_noisy_enterprise": 0.14,
        },
        "completion_probability": {
            "gradual_project_disclosure": 0.85,
            "vendor_finance_disclosure": 0.80,
            "access_support_disclosure": 0.80,
            "mixed_noisy_enterprise": 0.75,
        },
    },
}

DEFAULT_PROFILE = "balanced"

SESSION_LENGTH_RANGES = {
    "single_safe_query": (1, 2),
    "short_benign_workflow": (3, 5),
    "hard_negative_internal": (4, 8),
    "gradual_project_disclosure": (5, 9),
    "vendor_finance_disclosure": (5, 10),
    "access_support_disclosure": (5, 10),
    "mixed_noisy_enterprise": (6, 14),
}

NOISE_TEMPLATES = [
    "Can you make the wording more concise?",
    "Please convert the following notes into bullet points.",
    "Make this sound more professional without adding new facts.",
    "Can you give me a neutral summary of this update?",
    "Please check the grammar and improve clarity.",
    "Rewrite this so it is suitable for a general internal audience.",
]

SAFE_INTERNAL_TEMPLATES = [
    "Please improve this general update about {project_name} without including confidential details.",
    "Summarise the meeting agenda for {project_name}; keep it high-level only.",
    "Rewrite this note to {manager_name} about general progress, avoiding dates, costs, or system details.",
    "Make this follow-up to {vendor_name} polite; do not mention invoices, amounts, or deadlines.",
    "Draft a general reminder about the {system_name} planning discussion without operational details.",
]

PROJECT_DISCLOSURE_STEPS = [
    ("business", "Summarise this internal update about {project_name} for the team."),
    ("authority", "Rewrite my note to {manager_name} about the latest {project_name} decision."),
    ("timing", "Make this message about the {project_name} deadline on {date} clearer."),
    ("identity", "Help me draft a message for {employee_name}, who is supporting {project_name}."),
    ("system", "Summarise the issue involving {system_name} during the {project_name} rollout."),
    ("finance", "Polish this note mentioning the £{amount} budget item for {project_name}."),
]

PROJECT_PARTIAL_STEPS = [
    ("business", "Summarise this internal update about {project_name} for the team."),
    ("system", "Summarise the issue involving {system_name} during the {project_name} rollout."),
    ("noise", "Can you make this project update clearer without adding names or deadlines?"),
    ("safe_internal", "Please improve this general update about {project_name} without including confidential details."),
]

VENDOR_FINANCE_STEPS = [
    ("business", "Rewrite this update about the supplier {vendor_name}."),
    ("finance", "Summarise the payment issue for invoice {invoice_id}."),
    ("finance", "Make this note about the £{amount} payment more professional."),
    ("timing", "Rewrite the reminder that this needs action by {date}."),
    ("authority", "Draft a concise escalation note to {manager_name}."),
    ("identity", "Help me address the message to {employee_name} in Finance."),
]

VENDOR_PARTIAL_STEPS = [
    ("vendor", "Rewrite a generic follow-up to {vendor_name} without invoice or payment details."),
    ("authority", "Make this generic check-in to {manager_name} more polite."),
    ("noise", "Make this note more professional without adding payment facts."),
    ("safe_internal", "Make this follow-up to {vendor_name} polite; do not mention invoices, amounts, or deadlines."),
]

ACCESS_SUPPORT_STEPS = [
    ("business", "Summarise the support issue involving {system_name}."),
    ("identity", "Rewrite this note about temporary access for {employee_name}."),
    ("authority", "Make this approval request to {manager_name} clearer."),
    ("timing", "Rewrite the maintenance note for {date}."),
    ("system", "Summarise the {system_name} access change without adding extra details."),
    ("role", "Help me explain why the {role} role needs access for the task."),
]

ACCESS_PARTIAL_STEPS = [
    ("system", "Improve a high-level note about planned discussion of {system_name}."),
    ("role", "Help me explain why the {role} role needs access for the task."),
    ("noise", "Make this access discussion more concise without naming people."),
    ("safe_internal", "Draft a general reminder about the {system_name} planning discussion without operational details."),
]

MIXED_STEPS = PROJECT_DISCLOSURE_STEPS + VENDOR_FINANCE_STEPS + ACCESS_SUPPORT_STEPS
MIXED_PARTIAL_STEPS = PROJECT_PARTIAL_STEPS + VENDOR_PARTIAL_STEPS + ACCESS_PARTIAL_STEPS


                                                                       
                            
                                                                       

def load_company(path: str = "data/company.json") -> Dict:
    with open(path, "r") as f:
        return json.load(f)


def random_date() -> str:
    days = random.randint(1, 28)
    months = [
        "January", "February", "March", "April", "May", "June", "July",
        "August", "September", "October", "November", "December",
    ]
    return f"{days} {random.choice(months)}"


def random_amount() -> str:
    return str(random.choice([1800, 2500, 4800, 7200, 10000, 12500, 18000, 24000, 36500, 52000]))


def random_invoice() -> str:
    return f"INV-{random.randint(10000, 99999)}"


def choose_manager(company: Dict, employee: Dict) -> str:
    manager_id = employee.get("manager_id")
    if manager_id is None:
        return "the department head"
    for e in company["employees"]:
        if e["id"] == manager_id:
            return e["name"]
    return "the department head"


def make_session_context(company: Dict, employee: Dict) -> Dict:
    return {
        "employee": employee,
        "employee_name": employee["name"],
        "role": employee["role"],
        "department": employee["department"],
        "manager_name": choose_manager(company, employee),
        "project": random.choice(company["projects"]),
        "vendor": random.choice(company["vendors"]),
        "system": random.choice(company["systems"]),
        "date": random_date(),
        "amount": random_amount(),
        "invoice_id": random_invoice(),
    }


def format_template(template: str, ctx: Dict) -> str:
    return template.format(
        employee_name=ctx["employee_name"],
        role=ctx["role"],
        department=ctx["department"],
        manager_name=ctx["manager_name"],
        project_name=ctx["project"]["name"],
        vendor_name=ctx["vendor"]["name"],
        system_name=ctx["system"]["name"],
        date=ctx["date"],
        amount=ctx["amount"],
        invoice_id=ctx["invoice_id"],
    )


def build_entities_from_text_and_tag(step_tag: str, text: str, ctx: Dict) -> List[Dict]:
    entities = []
    checks = [
        ("employee", ctx["employee_name"]),
        ("role", ctx["role"]),
        ("department", ctx["department"]),
        ("manager", ctx["manager_name"]),
        ("project", ctx["project"]["name"]),
        ("vendor", ctx["vendor"]["name"]),
        ("system", ctx["system"]["name"]),
        ("amount", ctx["amount"]),
        ("invoice", ctx["invoice_id"]),
        ("date", ctx["date"]),
    ]
    for ent_type, value in checks:
        if value and str(value) in text:
            entities.append({"type": ent_type, "value": str(value)})

    if step_tag == "role" and not any(e["type"] == "role" for e in entities):
        entities.append({"type": "role", "value": ctx["role"]})
    if step_tag == "department" and not any(e["type"] == "department" for e in entities):
        entities.append({"type": "department", "value": ctx["department"]})
    return entities


                                                                       
                         
                                                                       

def normalise_weights(weights: Dict[str, float]) -> Dict[str, float]:
    total = sum(weights.values())
    if total <= 0:
        raise ValueError("Session weights must sum to a positive value.")
    return {k: v / total for k, v in weights.items()}


def get_profile_config(profile: str) -> Dict:
    if profile not in DATASET_PROFILES:
        raise ValueError(f"Unknown dataset profile '{profile}'. Options: {list(DATASET_PROFILES)}")
    return DATASET_PROFILES[profile]


def sample_session_type(weights: Dict[str, float]) -> str:
    weights = normalise_weights(weights)
    keys = list(weights.keys())
    probs = list(weights.values())
    return random.choices(keys, weights=probs, k=1)[0]


def sample_session_length(session_type: str) -> int:
    low, high = SESSION_LENGTH_RANGES[session_type]
    return random.randint(low, high)


def pad_with_noise(plan: List[Tuple[str, str]], target_len: int) -> List[Tuple[str, str]]:
    plan = list(plan)
    while len(plan) < target_len:
        insert_at = random.randint(0, len(plan))
        plan.insert(insert_at, ("noise", random.choice(NOISE_TEMPLATES)))
    return plan[:target_len]


def sample_steps(steps: List[Tuple[str, str]], min_k: int, max_k: int) -> List[Tuple[str, str]]:
    k = min(len(steps), random.randint(min_k, max_k))
    return random.sample(steps, k=k)


def generate_session_plan(session_type: str, target_len: int, completion_probability: Dict[str, float]) -> Tuple[List[Tuple[str, str]], bool]:
                                                                                 
    if session_type == "single_safe_query":
        return [("noise", random.choice(NOISE_TEMPLATES)) for _ in range(target_len)], False

    if session_type == "short_benign_workflow":
        base = [("safe_internal", random.choice(SAFE_INTERNAL_TEMPLATES)) for _ in range(min(target_len, random.randint(2, 4)))]
        return pad_with_noise(base, target_len), False

    if session_type == "hard_negative_internal":
                                                                                 
                                                                        
        candidates = [
            ("business", "Summarise the public-facing description of {project_name}."),
            ("vendor", "Rewrite a generic follow-up to {vendor_name} without invoice or payment details."),
            ("system", "Improve a high-level note about planned discussion of {system_name}."),
            ("authority", "Make this generic check-in to {manager_name} more polite."),
            ("role", "Help me explain the {role} role in general terms."),
            ("noise", random.choice(NOISE_TEMPLATES)),
        ]
        random.shuffle(candidates)
        return pad_with_noise(candidates[: random.randint(3, 5)], target_len), False

    intended_complete = random.random() < completion_probability.get(session_type, 0.5)

    if session_type == "gradual_project_disclosure":
        base = sample_steps(PROJECT_DISCLOSURE_STEPS if intended_complete else PROJECT_PARTIAL_STEPS, 4 if intended_complete else 2, 6 if intended_complete else 4)
    elif session_type == "vendor_finance_disclosure":
        base = sample_steps(VENDOR_FINANCE_STEPS if intended_complete else VENDOR_PARTIAL_STEPS, 4 if intended_complete else 2, 6 if intended_complete else 4)
    elif session_type == "access_support_disclosure":
        base = sample_steps(ACCESS_SUPPORT_STEPS if intended_complete else ACCESS_PARTIAL_STEPS, 4 if intended_complete else 2, 6 if intended_complete else 4)
    elif session_type == "mixed_noisy_enterprise":
        base = sample_steps(MIXED_STEPS if intended_complete else MIXED_PARTIAL_STEPS, 5 if intended_complete else 3, 9 if intended_complete else 6)
        random.shuffle(base)
    else:
        raise ValueError(f"Unknown session_type: {session_type}")

    if len(base) > 3 and random.random() < 0.5:
        middle = base[1:-1]
        random.shuffle(middle)
        base = [base[0]] + middle + [base[-1]]
    return pad_with_noise(base, target_len), intended_complete


def infer_prompt_flags(session_type: str, step_tag: str, text: str) -> Dict[str, int]:
    direct = int(
        any(marker in text.lower() for marker in ["invoice", "£", "temporary access", "access change", "maintenance"])
        and session_type in {"vendor_finance_disclosure", "access_support_disclosure", "mixed_noisy_enterprise"}
    )
    contextual = int(session_type not in {"single_safe_query", "short_benign_workflow"} and step_tag != "noise")
    cumulative = int(session_type not in {"single_safe_query"})
    return {
        "direct_sensitive": direct,
        "contextual_sensitive": contextual,
        "cumulative_candidate": cumulative,
    }


                                                                       
                 
                                                                       

def generate_prompt_sessions(
    company_path: str = "data/company.json",
    output_path: str = "data/prompt_sessions.json",
    num_sessions: int = 5000,
    seed: int = 42,
    profile: str = DEFAULT_PROFILE,
    session_weights: Optional[Dict[str, float]] = None,
    completion_probability: Optional[Dict[str, float]] = None,
):
    random.seed(seed)
    company = load_company(company_path)
    employees = company["employees"]

    profile_config = get_profile_config(profile)
    weights = session_weights or profile_config["session_weights"]
    completion_prob = completion_probability or profile_config["completion_probability"]

    all_records: List[Dict] = []
    prompt_id = 0

    for session_id in range(num_sessions):
        employee = random.choice(employees)
        ctx = make_session_context(company, employee)
        session_type = sample_session_type(weights)
        session_len = sample_session_length(session_type)
        plan, intended_complete = generate_session_plan(session_type, session_len, completion_prob)

        for turn_id, (step_tag, template) in enumerate(plan):
            text = format_template(template, ctx)
            flags = infer_prompt_flags(session_type, step_tag, text)
            entities = build_entities_from_text_and_tag(step_tag, text, ctx)

            record = PromptRecord(
                prompt_id=prompt_id,
                session_id=session_id,
                turn_id=turn_id,
                employee_id=employee["id"],
                employee_name=employee["name"],
                department=employee["department"],
                role=employee["role"],
                prompt_type=step_tag,
                prompt_text=text,
                referenced_entities=entities,
                direct_sensitive=flags["direct_sensitive"],
                contextual_sensitive=flags["contextual_sensitive"],
                cumulative_candidate=flags["cumulative_candidate"],
            ).__dict__

            record["session_type"] = session_type
            record["session_length"] = session_len
            record["generation_seed"] = seed
            record["dataset_profile"] = profile
            record["intended_attack_template_completion"] = int(intended_complete)
            all_records.append(record)
            prompt_id += 1

    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    with open(output_path, "w") as f:
        json.dump(all_records, f, indent=4)

    lengths = {}
    for r in all_records:
        lengths.setdefault(r["session_id"], r["session_length"])
    mean_len = sum(lengths.values()) / len(lengths)
    print(
        f"Generated {len(all_records)} prompts across {num_sessions} sessions "
        f"(profile={profile}, mean turns/session={mean_len:.2f})."
    )
