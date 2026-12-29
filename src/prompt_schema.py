from dataclasses import dataclass
from typing import List, Dict


@dataclass
class PromptRecord:
    prompt_id: int
    session_id: int
    turn_id: int
    employee_id: int
    employee_name: str
    department: str
    role: str
    prompt_type: str
    prompt_text: str
    referenced_entities: List[Dict]
    direct_sensitive: int
    contextual_sensitive: int
    cumulative_candidate: int