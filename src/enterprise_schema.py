from dataclasses import dataclass
from typing import List, Dict
import random

                             
                     
                             

@dataclass
class Employee:
    id: int
    name: str
    department: str
    role: str
    manager_id: int

@dataclass
class Project:
    id: int
    name: str
    sensitivity: str                                    

@dataclass
class Vendor:
    id: int
    name: str
    service: str

@dataclass
class System:
    id: int
    name: str
    criticality: str                       

                             
                      
                             

@dataclass
class Company:
    name: str
    employees: List[Employee]
    projects: List[Project]
    vendors: List[Vendor]
    systems: List[System]
    relations: List[Dict]