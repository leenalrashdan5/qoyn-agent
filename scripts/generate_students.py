"""Generate the fictitious student pool (data/students.json).

Every name, e-mail and profile here is synthetic: names are random combinations
of common first names and family names, e-mails use the reserved
example.com domain, and no record describes a real person.
The generator is seeded, so re-running it gives the same file.

    python scripts/generate_students.py
"""
from __future__ import annotations

import json
import random
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "data" / "students.json"
SEED = 2026
COUNT = 300

FIRST_F = ["سلمى", "ليان", "تالا", "جود", "راما", "دانة", "سارة", "نور", "هيا", "ميار", "لانا", "رزان",
           "بيسان", "شهد", "غدير", "آية", "مريم", "يارا", "سديل", "حلا", "ريم", "جنى", "زينة", "لجين"]
FIRST_M = ["أحمد", "عمر", "زيد", "يزن", "خالد", "حمزة", "معاذ", "عبدالله", "محمد", "ليث", "قيس", "أنس",
           "سيف", "باسل", "فارس", "مالك", "إياد", "طارق", "رامي", "هاشم", "وسيم", "جواد", "نزار", "صهيب"]
FAMILY = ["الخطيب", "النجار", "الحداد", "العمري", "الزعبي", "الشريف", "القاسم", "الطراونة", "المومني", "الحسن",
          "البدور", "العبادي", "السعدي", "الكيلاني", "الربضي", "الشوبكي", "الخوالدة", "الملكاوي", "الصمادي",
          "الدباس", "العزام", "الهنداوي", "الفاعوري", "المصري", "الرواشدة", "النعيمات", "الحياري", "الجبور"]
MAJORS = ["علم الحاسوب", "هندسة البرمجيات", "نظم المعلومات الحاسوبية", "علم البيانات والذكاء الاصطناعي",
          "الأمن السيبراني", "هندسة الحاسوب", "الوسائط المتعددة"]

# Archetypes: role, (skill, probability) list, majors that fit.
ARCHETYPES = {
    "frontend": (["html_css:.95", "javascript:.9", "react:.6", "vue:.25", "typescript:.4", "responsive_design:.75",
                  "nextjs:.2", "arabic_localization:.35", "web_accessibility:.15", "git:.8", "figma:.3", "wordpress:.2", "seo:.15"],
                 [0, 1, 2, 6]),
    "backend": (["php:.55", "laravel:.4", "python:.55", "django:.2", "fastapi:.25", "nodejs:.4", "java:.2", "csharp_dotnet:.15",
                 "rest_api:.85", "authentication:.6", "sql:.85", "mysql:.7", "postgresql:.3", "mongodb:.25", "firebase:.2",
                 "payment_gateway:.18", "websockets:.15", "git:.85", "docker:.3", "ecommerce_platforms:.12",
                 "inventory_systems:.12", "booking_systems:.15", "maps_api:.12", "whatsapp_api:.1", "erp_integration:.06",
                 "pos_integration:.06"],
                [0, 1, 2, 5]),
    "mobile": (["flutter:.6", "react_native:.3", "android_kotlin:.3", "ios_swift:.15", "firebase:.6", "push_notifications:.5",
                "rest_api:.6", "maps_api:.3", "git:.8", "ui_design:.2", "arabic_localization:.25"],
               [0, 1, 5]),
    "data": (["python:.8", "sql:.85", "data_analysis:.9", "excel_advanced:.7", "power_bi:.45", "data_visualization:.75",
              "statistics:.55", "etl:.35", "machine_learning:.3", "git:.5"],
             [2, 3, 0]),
    "ai": (["python:.95", "machine_learning:.85", "nlp:.5", "arabic_nlp:.3", "computer_vision:.35", "llm_integration:.55",
            "chatbot_dev:.4", "recommendation_systems:.25", "fastapi:.35", "data_analysis:.5", "git:.75", "iot_embedded:.03"],
           [3, 0]),
    "design": (["ui_design:.95", "ux_research:.6", "figma:.9", "branding:.45", "html_css:.4", "responsive_design:.35",
                "arabic_localization:.4", "digital_marketing:.2"],
               [6, 2]),
    "devops": (["linux_admin:.85", "docker:.75", "ci_cd:.6", "cloud_aws:.5", "web_hosting:.7", "git:.95", "cybersecurity:.45",
                "python:.4", "iot_embedded:.04"],
               [4, 5, 0]),
    "qa": (["manual_testing:.95", "automated_testing:.6", "selenium:.4", "python:.4", "javascript:.35", "git:.7",
            "technical_writing:.4", "project_management:.2"],
           [1, 2]),
}
ROLE_WEIGHTS = {"frontend": 60, "backend": 70, "mobile": 35, "data": 35, "ai": 30, "design": 25, "devops": 20, "qa": 25}
SECOND_ROLE_P = 0.35
EVIDENCE = [("accepted_project", 0.18), ("repo", 0.37), ("declared", 0.45)]


def pick_evidence(rng: random.Random, level: int) -> str:
    # Higher levels are more often backed by evidence.
    boost = (level - 3) * 0.08
    r = rng.random()
    if r < EVIDENCE[0][1] + max(boost, 0) / 2:
        return "accepted_project"
    if r < EVIDENCE[0][1] + EVIDENCE[1][1] + boost:
        return "repo"
    return "declared"


def make_student(rng: random.Random, idx: int) -> dict:
    female = rng.random() < 0.5
    first = rng.choice(FIRST_F if female else FIRST_M)
    name = f"{first} {rng.choice(FAMILY)}"
    roles = [rng.choices(list(ROLE_WEIGHTS), weights=list(ROLE_WEIGHTS.values()))[0]]
    if rng.random() < SECOND_ROLE_P:
        other = rng.choice([r for r in ARCHETYPES if r != roles[0]])
        roles.append(other)

    skills: dict[str, dict] = {}
    for n, role in enumerate(roles):
        spec, majors = ARCHETYPES[role]
        damp = 1.0 if n == 0 else 0.55
        for item in spec:
            sid, p = item.split(":")
            if rng.random() < float(p) * damp:
                level = max(1, min(5, round(rng.gauss(3.0 if n == 0 else 2.4, 0.95))))
                if sid in skills and skills[sid]["level"] >= level:
                    continue
                ev = pick_evidence(rng, level)
                skills[sid] = {"skill": sid, "level": level, "evidence": ev}
    # Always at least two skills.
    if len(skills) < 2:
        skills["git"] = {"skill": "git", "level": 2, "evidence": "declared"}
        skills["html_css"] = {"skill": "html_css", "level": 2, "evidence": "declared"}

    sid_code = f"S{idx:04d}"
    for s in skills.values():
        if s["evidence"] == "repo":
            s["evidence_ref"] = f"{sid_code.lower()}/{s['skill'].replace('_', '-')}-sample (synthetic)"
        elif s["evidence"] == "accepted_project":
            s["evidence_ref"] = f"RLLY-P{rng.randint(100, 999)} (synthetic accepted project)"

    major_idx = rng.choice(ARCHETYPES[roles[0]][1])
    active = rng.random() < 0.12
    return {
        "id": sid_code,
        "name": name,
        "gender": "F" if female else "M",
        "email": f"{sid_code.lower()}@students.example.com",
        "major": MAJORS[major_idx],
        "year": rng.choice([2, 3, 3, 4, 4, 4, 5]),
        "roles": roles,
        "available_hours": rng.choice([4, 6, 6, 8, 8, 10, 10, 12, 12, 15, 20]),
        "active_project": f"RLLY-P{rng.randint(100, 999)}" if active else None,
        "skills": sorted(skills.values(), key=lambda s: (-s["level"], s["skill"])),
    }


def main() -> None:
    rng = random.Random(SEED)
    students = [make_student(rng, i + 1) for i in range(COUNT)]
    OUT.write_text(json.dumps({
        "_note": "Synthetic data generated by scripts/generate_students.py (seed 2026). No real people.",
        "students": students,
    }, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"wrote {len(students)} students -> {OUT}")


if __name__ == "__main__":
    main()
