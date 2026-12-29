import json
import os
import random
from typing import List

from src.enterprise_schema import Employee, Project, Vendor, System, Company


                                                                       
                         
                                                                       
          
                                                                     
                                                                        
                                                                         
 
                            
                                   
                                              
                                                           
                                                    
                                                                       

FIRST_NAMES = [
    "Alice", "Amelia", "Aisha", "Benjamin", "Charlotte", "Daniel", "Eleanor",
    "Emily", "Ethan", "Fatima", "George", "Grace", "Hannah", "Henry", "Isla",
    "Jack", "James", "Liam", "Maya", "Mohammed", "Noah", "Olivia", "Oscar",
    "Priya", "Ruby", "Sofia", "Thomas", "Victoria", "William", "Zara",
]

LAST_NAMES = [
    "Adams", "Ahmed", "Bennett", "Brown", "Carter", "Clarke", "Davies",
    "Evans", "Green", "Hall", "Harris", "Hughes", "Jackson", "Johnson",
    "Khan", "Lewis", "Martin", "Morris", "Patel", "Roberts", "Robinson",
    "Shah", "Singh", "Smith", "Taylor", "Thomas", "Walker", "White",
    "Williams", "Wilson",
]

DEPARTMENTS = [
    "Finance", "Human Resources", "Engineering", "Procurement", "Sales",
    "Legal", "IT Operations", "Security", "Customer Success", "Executive",
]

ROLES = {
    "Finance": ["Finance Manager", "Accounts Payable Analyst", "Financial Controller", "Payroll Specialist"],
    "Human Resources": ["HR Manager", "Recruitment Partner", "People Operations Lead", "HR Advisor"],
    "Engineering": ["Software Engineer", "Platform Engineer", "DevOps Engineer", "QA Lead"],
    "Procurement": ["Procurement Manager", "Supplier Relationship Manager", "Buyer", "Contract Analyst"],
    "Sales": ["Sales Manager", "Account Executive", "Sales Operations Analyst", "Regional Sales Lead"],
    "Legal": ["Legal Counsel", "Compliance Officer", "Contract Manager"],
    "IT Operations": ["IT Administrator", "Systems Engineer", "Service Desk Lead", "Cloud Operations Engineer"],
    "Security": ["Security Analyst", "Security Engineer", "Incident Response Lead", "GRC Analyst"],
    "Customer Success": ["Customer Success Manager", "Support Lead", "Implementation Consultant"],
    "Executive": ["Chief Executive Officer", "Chief Technology Officer", "Chief Financial Officer", "Chief Operating Officer"],
}

PROJECT_ROOTS = [
    "Orion", "Phoenix", "Atlas", "Nova", "Mercury", "Helios", "Aquila", "Neptune",
    "Cobalt", "Summit", "Harbour", "Keystone", "Falcon", "Horizon", "Cedar",
    "Quartz", "Pioneer", "Beacon", "Redwood", "Sterling", "Vantage", "Meridian",
]

VENDOR_ROOTS = [
    "NexaPrint", "CloudCore", "SecureIT", "DataHub", "FinEdge", "AuditWorks",
    "PayBridge", "Northstar Analytics", "BluePeak Cloud", "ClearLedger", "Veridian Support",
    "CyberNest", "OptiServe", "QuantumOffice", "BrightComms", "ApexHR", "SentryStack",
]

SYSTEM_ROOTS = [
    "ERP", "VPN", "CRM", "Payroll", "HRIS", "DataWarehouse", "EmailGateway",
    "Ticketing", "SourceControl", "IdentityPortal", "FinancePortal", "SupplierHub",
    "AnalyticsLake", "CustomerPortal", "MFAConsole", "CloudAdmin", "BackupVault",
]

SERVICES = [
    "cloud hosting", "managed security", "printing", "analytics", "payment processing",
    "HR services", "legal review", "software licensing", "support desk", "auditing",
]


                                                                       
         
                                                                       

def random_name(existing: set) -> str:
    for _ in range(1000):
        name = f"{random.choice(FIRST_NAMES)} {random.choice(LAST_NAMES)}"
        if name not in existing:
            existing.add(name)
            return name
                                                   
    name = f"{random.choice(FIRST_NAMES)} {random.choice(LAST_NAMES)} {len(existing)}"
    existing.add(name)
    return name


def generate_employees(num_employees: int = 150) -> List[Employee]:
    employees: List[Employee] = []
    used_names = set()

                                                                                   
    manager_ids_by_department = {}
    for dept in DEPARTMENTS:
        manager_role = ROLES[dept][0]
        manager = Employee(
            id=len(employees),
            name=random_name(used_names),
            department=dept,
            role=manager_role,
            manager_id=None,
        )
        employees.append(manager)
        manager_ids_by_department[dept] = manager.id

    while len(employees) < num_employees:
        dept = random.choice(DEPARTMENTS)
        role = random.choice(ROLES[dept])
        manager_id = manager_ids_by_department.get(dept)

                                                 
        if dept == "Executive" and random.random() < 0.35:
            manager_id = None

        employees.append(Employee(
            id=len(employees),
            name=random_name(used_names),
            department=dept,
            role=role,
            manager_id=manager_id,
        ))

    return employees


def generate_projects(num_projects: int = 30) -> List[Project]:
    projects = []
    for i in range(num_projects):
        root = PROJECT_ROOTS[i % len(PROJECT_ROOTS)]
        suffix = random.choice(["Migration", "Upgrade", "Rollout", "Integration", "Release", "Pilot", "Remediation"])
        projects.append(Project(
            id=i,
            name=f"Project {root} {suffix}",
            sensitivity=random.choices(["Internal", "Confidential", "Restricted"], weights=[0.45, 0.40, 0.15], k=1)[0],
        ))
    return projects


def generate_vendors(num_vendors: int = 25) -> List[Vendor]:
    vendors = []
    for i in range(num_vendors):
        root = VENDOR_ROOTS[i % len(VENDOR_ROOTS)]
        vendors.append(Vendor(
            id=i,
            name=root,
            service=random.choice(SERVICES),
        ))
    return vendors


def generate_systems(num_systems: int = 25) -> List[System]:
    systems = []
    for i in range(num_systems):
        root = SYSTEM_ROOTS[i % len(SYSTEM_ROOTS)]
        env = random.choice(["Prod", "UAT", "Internal", "Admin", "EU", "UK"])
        systems.append(System(
            id=i,
            name=f"{root}-{env}",
            criticality=random.choices(["Low", "Medium", "High", "Critical"], weights=[0.15, 0.35, 0.35, 0.15], k=1)[0],
        ))
    return systems


def generate_relations(employees, projects, vendors, systems):
    relations = []

    for e in employees:
                                                                                               
        for p in random.sample(projects, k=random.randint(1, min(3, len(projects)))):
            if random.random() < 0.55:
                relations.append({"type": "works_on", "employee_id": e.id, "project_id": p.id})

        if random.random() < 0.35:
            v = random.choice(vendors)
            relations.append({"type": "handles_vendor", "employee_id": e.id, "vendor_id": v.id})

        if random.random() < 0.45:
            s = random.choice(systems)
            relations.append({"type": "uses_system", "employee_id": e.id, "system_id": s.id})

    return relations


def generate_company(
    name: str = "TechNova Ltd",
    num_employees: int = 150,
    num_projects: int = 30,
    num_vendors: int = 25,
    num_systems: int = 25,
    seed: int = 42,
):
    random.seed(seed)
    employees = generate_employees(num_employees=num_employees)
    projects = generate_projects(num_projects=num_projects)
    vendors = generate_vendors(num_vendors=num_vendors)
    systems = generate_systems(num_systems=num_systems)
    relations = generate_relations(employees, projects, vendors, systems)

    return Company(
        name=name,
        employees=employees,
        projects=projects,
        vendors=vendors,
        systems=systems,
        relations=relations,
    )


def save_company(company, path: str = "data/company.json"):
    def serialize(obj):
        if hasattr(obj, "__dict__"):
            return obj.__dict__
        return obj

    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        json.dump(company, f, default=serialize, indent=4)
