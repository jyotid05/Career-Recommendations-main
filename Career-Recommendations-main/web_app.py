"""
Module: web_app.py
Description: Production FastAPI Backend powering the Executive UI for
CareerPulse AI Studio.
Fully dynamic: supports custom resume uploads, active candidate pool,
real-time recruiter screening, and interactive 40+ roles exploration.
"""

import os
import glob
import re
import json
import base64
import tempfile
from typing import Optional, Dict, Any, List
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse, FileResponse, JSONResponse
from pydantic import BaseModel

from src.resume_parser import parse_resume
from src.career_recommendation import CareerRecommender
from src.job_matching import JobMatcher
from src.ai_suggestions import (
    generate_professional_summary,
    rewrite_project_description,
    create_learning_roadmap,
    answer_career_question,
    get_active_provider,
    generate_ai_response
)

app = FastAPI(title="CareerPulse AI Studio", version="2.5.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
UPLOADS_DIR = os.path.join(BASE_DIR, "uploads")
os.makedirs(UPLOADS_DIR, exist_ok=True)

recommender = CareerRecommender(
    dataset_path=os.path.join(BASE_DIR, "sample_data", "job_roles_dataset.csv"),
    models_dir=os.path.join(BASE_DIR, "models")
)

SAMPLE_RESUMES = {
    "alex_morgan": {
        "label": "Alex Morgan",
        "role": "Machine Learning Engineer",
        "file": os.path.join(BASE_DIR, "sample_data", "sample_resumes", "alex_morgan_ai_ml_engineer.pdf")
    },
    "sarah_chen": {
        "label": "Sarah Chen",
        "role": "Data Scientist",
        "file": os.path.join(BASE_DIR, "sample_data", "sample_resumes", "sarah_chen_data_scientist.pdf")
    },
    "david_kim": {
        "label": "David Kim",
        "role": "Full Stack Developer",
        "file": os.path.join(BASE_DIR, "sample_data", "sample_resumes", "david_kim_software_engineer.pdf")
    },
    "priya_patel": {
        "label": "Priya Patel",
        "role": "Cloud & DevOps Engineer",
        "file": os.path.join(BASE_DIR, "sample_data", "sample_resumes", "priya_patel_cloud_devops.pdf")
    }
}

SAMPLE_JDS = {
    "ml_engineer": {
        "title": "Machine Learning Engineer (Apex AI)",
        "file": os.path.join(BASE_DIR, "sample_data", "job_descriptions", "ml_engineer_jd.txt")
    },
    "data_scientist": {
        "title": "Senior Data Scientist (InsightMetrics)",
        "file": os.path.join(BASE_DIR, "sample_data", "job_descriptions", "data_scientist_jd.txt")
    },
    "cloud_devops": {
        "title": "Cloud & DevOps Engineer (CloudScale)",
        "file": os.path.join(BASE_DIR, "sample_data", "job_descriptions", "cloud_devops_jd.txt")
    },
    "fullstack": {
        "title": "Full Stack Software Engineer (Nova Web)",
        "file": os.path.join(BASE_DIR, "sample_data", "job_descriptions", "fullstack_jd.txt")
    }
}

# Dynamic session storage
SESSION_CANDIDATE: Dict[str, Any] = {}
CANDIDATE_POOL: List[Dict[str, Any]] = []

def get_ai_cached_path(file_path: Optional[str]) -> Optional[str]:
    if not file_path:
        return None
    return file_path + ".ai_cache.json"

def load_ai_cache(file_path: Optional[str]) -> Optional[Dict[str, Any]]:
    cpath = get_ai_cached_path(file_path)
    if cpath and os.path.exists(cpath):
        try:
            with open(cpath, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception:
            pass
    return None

def save_ai_cache(file_path: Optional[str], data: Dict[str, Any]):
    cpath = get_ai_cached_path(file_path)
    if cpath and data:
        try:
            with open(cpath, "w", encoding="utf-8") as f:
                json.dump(data, f, indent=2)
        except Exception:
            pass

def extract_resume_with_ai(raw_text: str) -> Optional[Dict[str, Any]]:
    """Calls the active Generative AI API to extract exact, structured candidate details."""
    if not raw_text or len(raw_text.strip()) < 20:
        return None
    system_prompt = (
        "You are an expert precision resume extraction and ATS analysis system. "
        "Analyze the provided resume text carefully and output a STRICT, VALID JSON object with these exact keys:\n"
        "name: string, full legal name of candidate (title case)\n"
        "headline: string, professional headline or role\n"
        "email: string or null\n"
        "phone: string or null\n"
        "location: string or null (e.g. City, State)\n"
        "linkedin: string or null (full URL or profile username)\n"
        "github: string or null (full URL or profile username)\n"
        "highest_degree: string, exact degree, major, and institution (e.g. 'Bachelor of Technology (B.Tech) — Computer Science & Information Technology, GITA Autonomous College')\n"
        "estimated_experience_years: float, total professional work and internship experience in years (excluding degree education years, e.g. 1.3 for 16 months)\n"
        "skills: list of specific lowercase strings for all technical skills, programming languages, frameworks, libraries, developer tools, cloud platforms, and databases\n"
        "summary: string, concise 2-3 sentence accurate professional summary directly grounded in the resume\n"
        "action_verbs: list of strong action verbs present in experience and projects\n"
        "education_items: list of strings, each describing a degree, school, years, and grades\n"
        "experience_entries: list of objects with 'title' (string), 'period' (string), and 'bullets' (list of strings)\n"
        "project_entries: list of objects with 'title' (string) and 'bullets' (list of strings)\n"
        "certification_entries: list of strings for certifications, hackathons, or awards\n"
        "Strict rule: Return pure JSON only without commentary. Do not invent details not present in the resume text."
    )
    prompt = f"Resume Text Content:\n{raw_text[:16000]}"
    try:
        res = generate_ai_response(prompt, system_prompt, response_mime_type="application/json", max_tokens=8192)
        if res:
            cleaned = res.strip()
            json_match = re.search(r'\{[\s\S]*\}', cleaned)
            if json_match:
                data = json.loads(json_match.group(0))
            else:
                data = json.loads(cleaned)
            if isinstance(data, dict):
                return data
    except Exception as e:
        print("AI Resume extraction info:", e)
    return None

def enrich_candidate(cand: Dict[str, Any], use_ai: bool = False, force_ai_refresh: bool = False) -> Dict[str, Any]:
    if not cand:
        return cand
    
    file_path = cand.get("file_path")
    raw = cand.get("raw_text", "")
    lines = [l.strip() for l in raw.split("\n") if l.strip()]

    # 1. Clean Candidate Name
    if cand.get("name") and cand["name"].isupper():
        cand["name"] = cand["name"].title()
    elif not cand.get("name") and lines:
        cand["name"] = lines[0].title()

    # 2. Professional Headline
    cand["headline"] = "Full Stack & AI Engineer"
    for l in lines[1:5]:
        if any(term in l.lower() for term in ["developer", "engineer", "scientist", "specialist", "architect", "analyst", "enthusiast"]):
            cand["headline"] = l
            break

    # 3. Contact information (robust multi-pattern extraction)
    if "contact" not in cand or not isinstance(cand["contact"], dict):
        cand["contact"] = {}
    
    email_m = re.search(r'[a-zA-Z0-9_.+-]+@[a-zA-Z0-9-]+\.[a-zA-Z0-9-.]+', raw)
    if email_m:
        cand["contact"]["email"] = email_m.group(0)
    cand["email"] = cand["contact"].get("email")

    phone_m = re.search(r'(?:\+?\d{1,3}[\s-]?)?\(?\d{3}\)?[\s.-]?\d{3}[\s.-]?\d{4}', raw)
    if phone_m:
        cand["contact"]["phone"] = phone_m.group(0)
    cand["phone"] = cand["contact"].get("phone")

    loc_m = re.search(r'([A-Za-z\s]+,\s*[A-Za-z\s]+\s*\d{5,6})', raw)
    if loc_m:
        cand["location"] = loc_m.group(1).strip().replace("\n", " ")
    else:
        cand["location"] = None

    clean_raw = raw.replace("-\n", "").replace("-\r\n", "")
    li_m = re.search(r'(?:https?:\/\/)?(?:www\.)?linkedin\.com\/in\/[a-zA-Z0-9_-]+', clean_raw)
    if li_m:
        cand["linkedin"] = "https://" + li_m.group(0).lstrip("https://").lstrip("http://")
        cand["contact"]["linkedin"] = cand["linkedin"]
    else:
        cand["linkedin"] = cand["contact"].get("linkedin")

    gh_m = re.search(r'(?:https?:\/\/)?(?:www\.)?github\.com\/[a-zA-Z0-9_-]+', clean_raw)
    if gh_m:
        cand["github"] = "https://" + gh_m.group(0).lstrip("https://").lstrip("http://")
        cand["contact"]["github"] = cand["github"]
    else:
        cand["github"] = cand["contact"].get("github")

    # 4. Action Verbs
    if "action_verb_metrics" in cand and isinstance(cand["action_verb_metrics"], dict):
        cand["action_verb_score"] = cand["action_verb_metrics"].get("action_verb_score", 75)
        cand["action_verbs"] = cand["action_verb_metrics"].get("verbs_used", [])
    else:
        cand["action_verb_score"] = 75
        cand["action_verbs"] = ["built", "developed", "designed", "optimized", "implemented", "scaled"]

    # 5. Extract Education Details
    sections = cand.get("sections", {})
    edu_text = sections.get("education", "")
    edu_items = []
    if edu_text:
        edu_lines = [l.strip() for l in edu_text.split("\n") if l.strip()]
        for l in edu_lines:
            if len(l) > 6 and not l.upper() == "EDUCATION":
                edu_items.append(l)
    cand["education_items"] = edu_items

    # 6. Extract Work Experience / Internships
    exp_text = sections.get("experience", "")
    exp_entries = []
    if exp_text:
        cur_exp = None
        for l in exp_text.split("\n"):
            l = l.strip()
            if not l:
                continue
            if ("|" in l or "—" in l or "–" in l or "Intern" in l or "Engineer" in l or "Developer" in l) and not l.startswith("•") and not l.startswith("-"):
                if cur_exp:
                    exp_entries.append(cur_exp)
                cur_exp = {"title": l, "bullets": []}
            elif cur_exp:
                if l.startswith("•") or l.startswith("-"):
                    cur_exp["bullets"].append(l.lstrip("•- "))
                elif not cur_exp.get("period") and any(yr in l for yr in ["2022", "2023", "2024", "2025", "2026", "Present"]):
                    cur_exp["period"] = l
                elif cur_exp["bullets"]:
                    cur_exp["bullets"][-1] += " " + l
                else:
                    cur_exp["bullets"].append(l)
        if cur_exp:
            exp_entries.append(cur_exp)
    cand["experience_entries"] = exp_entries

    # 7. Extract Project Entries
    proj_text = sections.get("projects", "")
    proj_entries = []
    if proj_text:
        cur_proj = None
        for l in proj_text.split("\n"):
            l = l.strip()
            if not l:
                continue
            if ("|" in l or "using" in l.lower() or l.startswith("1.") or l.startswith("2.") or l.startswith("3.") or "project" in l.lower()) and not l.startswith("•") and not l.startswith("-"):
                if cur_proj:
                    proj_entries.append(cur_proj)
                cur_proj = {"title": l, "bullets": []}
            elif cur_proj:
                if l.startswith("•") or l.startswith("-"):
                    cur_proj["bullets"].append(l.lstrip("•- "))
                elif cur_proj["bullets"]:
                    cur_proj["bullets"][-1] += " " + l
                else:
                    cur_proj["bullets"].append(l)
        if cur_proj:
            proj_entries.append(cur_proj)
    cand["project_entries"] = proj_entries

    # 8. Extract Certifications & Achievements
    cert_text = sections.get("certifications", "")
    if not cert_text:
        cert_match = re.search(r'CERTIFICATIONS.*', raw, re.IGNORECASE | re.DOTALL)
        if cert_match:
            cert_text = cert_match.group(0)
    cert_entries = []
    if cert_text:
        for l in cert_text.split("\n"):
            l = l.strip().lstrip("•-* ")
            if l and len(l) > 6 and not l.upper().startswith("CERTIFICATION"):
                cert_entries.append(l)
    cand["certification_entries"] = cert_entries[:9]

    # 9. Professional Summary
    if sections.get("summary"):
        cand["summary"] = sections["summary"]
    elif "PROFESSIONAL SUMMARY" in raw:
        sum_m = re.search(r'PROFESSIONAL SUMMARY\s*\n(.*?)(?=\n[A-Z\s]{4,}|\Z)', raw, re.DOTALL)
        if sum_m:
            cand["summary"] = sum_m.group(1).strip()

    # 10. AI API precision override (Check cache first or execute API call)
    ai_data = None
    if not force_ai_refresh and file_path:
        ai_data = load_ai_cache(file_path)

    if not ai_data and use_ai and raw:
        ai_data = extract_resume_with_ai(raw)
        if ai_data and file_path:
            save_ai_cache(file_path, ai_data)

    if ai_data:
        if ai_data.get("name") and ai_data["name"] != "Candidate":
            cand["name"] = ai_data["name"].title()
        if ai_data.get("headline"):
            cand["headline"] = ai_data["headline"]
        if ai_data.get("email"):
            cand["email"] = ai_data["email"]
            cand["contact"]["email"] = ai_data["email"]
        if ai_data.get("phone"):
            cand["phone"] = ai_data["phone"]
            cand["contact"]["phone"] = ai_data["phone"]
        if ai_data.get("location"):
            cand["location"] = ai_data["location"]
        if ai_data.get("linkedin"):
            cand["linkedin"] = ai_data["linkedin"]
            cand["contact"]["linkedin"] = ai_data["linkedin"]
        if ai_data.get("github"):
            cand["github"] = ai_data["github"]
            cand["contact"]["github"] = ai_data["github"]
        if ai_data.get("highest_degree"):
            cand["highest_degree"] = ai_data["highest_degree"]
        if ai_data.get("estimated_experience_years") is not None:
            try:
                cand["estimated_experience_years"] = round(float(ai_data["estimated_experience_years"]), 1)
            except (ValueError, TypeError):
                pass
        if ai_data.get("summary"):
            cand["summary"] = ai_data["summary"]
        if ai_data.get("action_verbs") and isinstance(ai_data["action_verbs"], list):
            cand["action_verbs"] = ai_data["action_verbs"]
            cand["action_verb_score"] = min(100, max(65, len(ai_data["action_verbs"]) * 8))
        if ai_data.get("education_items") and isinstance(ai_data["education_items"], list) and len(ai_data["education_items"]) > 0:
            cand["education_items"] = ai_data["education_items"]
        if ai_data.get("experience_entries") and isinstance(ai_data["experience_entries"], list) and len(ai_data["experience_entries"]) > 0:
            cand["experience_entries"] = ai_data["experience_entries"]
        if ai_data.get("project_entries") and isinstance(ai_data["project_entries"], list) and len(ai_data["project_entries"]) > 0:
            cand["project_entries"] = ai_data["project_entries"]
        if ai_data.get("certification_entries") and isinstance(ai_data["certification_entries"], list) and len(ai_data["certification_entries"]) > 0:
            cand["certification_entries"] = ai_data["certification_entries"]
        if ai_data.get("skills") and isinstance(ai_data["skills"], list):
            existing = set(cand.get("skills", []))
            for s in ai_data["skills"]:
                if isinstance(s, str) and len(s.strip()) > 1:
                    existing.add(s.lower().strip())
            cand["skills"] = sorted(list(existing))
            cand["total_skills_count"] = len(cand["skills"])
        cand["extracted_via_api"] = True
        cand["provider"] = get_active_provider()

    cand["section_names"] = list(sections.keys())
    return cand

def init_candidate_pool():
    global CANDIDATE_POOL, SESSION_CANDIDATE
    CANDIDATE_POOL = []
    
    # 1. Load any previously uploaded resumes, sorted by latest modification
    if os.path.exists(UPLOADS_DIR):
        pdf_files = [f for f in os.listdir(UPLOADS_DIR) if f.lower().endswith(".pdf")]
        pdf_files.sort(key=lambda f: os.path.getmtime(os.path.join(UPLOADS_DIR, f)), reverse=True)
        for fname in pdf_files:
            fpath = os.path.join(UPLOADS_DIR, fname)
            try:
                # Use AI extraction for uploaded resumes
                cand = enrich_candidate(parse_resume(fpath), use_ai=True)
                cand["file_name"] = fname
                cand["is_sample"] = False
                CANDIDATE_POOL.append(cand)
                if not SESSION_CANDIDATE:
                    SESSION_CANDIDATE = cand
            except Exception as e:
                print("Error loading upload:", fname, e)

    # 2. Load benchmark sample resumes as secondary options
    for k, v in SAMPLE_RESUMES.items():
        try:
            if os.path.exists(v["file"]):
                cand = enrich_candidate(parse_resume(v["file"]), use_ai=False)
                cand["is_sample"] = True
                CANDIDATE_POOL.append(cand)
        except Exception:
            pass

    if CANDIDATE_POOL and not SESSION_CANDIDATE:
        SESSION_CANDIDATE = CANDIDATE_POOL[0]

init_candidate_pool()

class MatchRequest(BaseModel):
    jd_text: str
    jd_title: Optional[str] = "Target Role"

class AIRequest(BaseModel):
    target_role: Optional[str] = "Machine Learning Engineer"
    project_desc: Optional[str] = None
    tech_stack: Optional[str] = None
    missing_skills: Optional[List[str]] = None
    question: Optional[str] = None

class ResumeUploadPayload(BaseModel):
    filename: str
    base64_data: str

class RecruiterScreenRequest(BaseModel):
    jd_id: Optional[str] = "ml_engineer"
    custom_jd_text: Optional[str] = None
    custom_jd_title: Optional[str] = None

@app.get("/api/status")
def get_status():
    return {
        "status": "online",
        "provider": get_active_provider(),
        "candidate_loaded": bool(SESSION_CANDIDATE),
        "candidate_name": SESSION_CANDIDATE.get("name", "None"),
        "total_skills": len(SESSION_CANDIDATE.get("skills", [])),
        "total_pool_count": len(CANDIDATE_POOL),
        "total_catalog_roles": len(recommender.df_roles) if recommender.df_roles is not None else 40
    }

@app.get("/api/sample-data")
def get_sample_data():
    jds = []
    for k, v in SAMPLE_JDS.items():
        with open(v["file"], "r", encoding="utf-8") as f:
            text = f.read()
        jds.append({"id": k, "title": v["title"], "text": text})

    categories = ["All"] + recommender.get_categories()
    return {"jds": jds, "categories": categories}

@app.post("/api/upload-resume-json")
def upload_resume_json(payload: ResumeUploadPayload):
    global SESSION_CANDIDATE, CANDIDATE_POOL
    if not payload.filename.lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Only PDF files are supported.")

    raw_b64 = payload.base64_data
    if "," in raw_b64:
        raw_b64 = raw_b64.split(",", 1)[1]

    try:
        pdf_bytes = base64.b64decode(raw_b64)
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Invalid base64 payload: {e}")

    # Persist copy to uploads/
    os.makedirs(UPLOADS_DIR, exist_ok=True)
    saved_target = os.path.join(UPLOADS_DIR, payload.filename)
    try:
        with open(saved_target, "wb") as f:
            f.write(pdf_bytes)
        cand = enrich_candidate(parse_resume(saved_target), use_ai=True, force_ai_refresh=True)
    except ValueError as ve:
        if os.path.exists(saved_target):
            os.remove(saved_target)
        raise HTTPException(status_code=400, detail=str(ve))
    except Exception as e:
        if os.path.exists(saved_target):
            os.remove(saved_target)
        raise HTTPException(status_code=400, detail=f"Failed to process PDF resume: {e}")

    cand["file_name"] = payload.filename
    cand["is_sample"] = False
    SESSION_CANDIDATE = cand
    
    # Add or update in recruiter candidate pool
    found = False
    for i, c in enumerate(CANDIDATE_POOL):
        if c.get("name") == cand.get("name") or c.get("file_name") == payload.filename:
            CANDIDATE_POOL[i] = cand
            found = True
            break
    if not found:
        # Place newly uploaded candidate at the very front of the screening pool
        CANDIDATE_POOL.insert(0, cand)

    return SESSION_CANDIDATE

@app.post("/api/extract-resume-ai")
def extract_active_resume_ai():
    global SESSION_CANDIDATE, CANDIDATE_POOL
    if not SESSION_CANDIDATE:
        raise HTTPException(status_code=400, detail="No active resume loaded")
    SESSION_CANDIDATE = enrich_candidate(SESSION_CANDIDATE, use_ai=True, force_ai_refresh=True)
    for i, c in enumerate(CANDIDATE_POOL):
        if c.get("name") == SESSION_CANDIDATE.get("name") or c.get("file_name") == SESSION_CANDIDATE.get("file_name"):
            CANDIDATE_POOL[i] = SESSION_CANDIDATE
            break
    return SESSION_CANDIDATE

@app.delete("/api/recruiter-pool/remove")
def remove_candidate_from_pool(candidate_name: str):
    global CANDIDATE_POOL
    CANDIDATE_POOL = [c for c in CANDIDATE_POOL if c.get("name") != candidate_name]
    return {"status": "ok", "remaining_count": len(CANDIDATE_POOL)}

@app.post("/api/recruiter-pool/clear-samples")
def clear_sample_candidates():
    global CANDIDATE_POOL
    CANDIDATE_POOL = [c for c in CANDIDATE_POOL if not c.get("is_sample", False)]
    return {"status": "ok", "remaining_count": len(CANDIDATE_POOL)}

@app.get("/api/active-candidate")
def get_active_candidate():
    global SESSION_CANDIDATE
    if not SESSION_CANDIDATE and CANDIDATE_POOL:
        SESSION_CANDIDATE = CANDIDATE_POOL[0]
    return SESSION_CANDIDATE

@app.get("/api/recommendations")
def get_recommendations(category: Optional[str] = "All", top_k: int = 9):
    global SESSION_CANDIDATE
    if not SESSION_CANDIDATE and CANDIDATE_POOL:
        SESSION_CANDIDATE = CANDIDATE_POOL[0]

    recs = recommender.recommend(
        SESSION_CANDIDATE,
        top_k=top_k,
        category_filter=category if category != "All" else None
    )
    for r in recs:
        r["target_role"] = r.get("role_name", "Target Role")
        r["role_name"] = r.get("role_name", r["target_role"])
        r["compatibility_score"] = r.get("match_percentage", 0)
        r["match_percentage"] = r.get("match_percentage", r["compatibility_score"])
        r["role_description"] = r.get("job_description", "")
        r["job_description"] = r.get("job_description", r["role_description"])
        r["salary_band"] = r.get("avg_salary_range", "$100k - $150k")
        r["avg_salary_range"] = r.get("avg_salary_range", r["salary_band"])
        if "required_skills" not in r:
            r["required_skills"] = list(set(r.get("matched_skills", []) + r.get("missing_skills", [])))

    return {"recommendations": recs, "active_category": category}

@app.post("/api/match-job")
def match_job(req: MatchRequest):
    global SESSION_CANDIDATE
    if not SESSION_CANDIDATE and CANDIDATE_POOL:
        SESSION_CANDIDATE = CANDIDATE_POOL[0]

    matcher = JobMatcher(SESSION_CANDIDATE)
    result = matcher.match(req.jd_text, jd_title=req.jd_title or "Target Role")
    return result

@app.post("/api/ai/summary")
def ai_summary(req: AIRequest):
    global SESSION_CANDIDATE
    if not SESSION_CANDIDATE and CANDIDATE_POOL:
        SESSION_CANDIDATE = CANDIDATE_POOL[0]
    summary = generate_professional_summary(SESSION_CANDIDATE, req.target_role)
    return {"summary": summary, "provider": get_active_provider()}

@app.post("/api/ai/rewrite-project")
def ai_rewrite_project(req: AIRequest):
    desc = req.project_desc or "Built an intelligent end-to-end classification system."
    rewritten = rewrite_project_description(desc, req.target_role, req.tech_stack)
    return {"rewritten": rewritten, "provider": get_active_provider()}

@app.post("/api/ai/roadmap")
def ai_roadmap(req: AIRequest):
    gaps = req.missing_skills or ["Kubernetes", "MLflow", "Vector Databases", "Triton"]
    roadmap = create_learning_roadmap(gaps, req.target_role or "Machine Learning Engineer", 8)
    return {"roadmap": roadmap, "provider": get_active_provider()}

@app.post("/api/ai/chat")
def ai_chat(req: AIRequest):
    global SESSION_CANDIDATE
    if not SESSION_CANDIDATE and CANDIDATE_POOL:
        SESSION_CANDIDATE = CANDIDATE_POOL[0]
    q = req.question or "What career advice do you have for my profile?"
    answer = answer_career_question(SESSION_CANDIDATE, q, req.target_role)
    return {"answer": answer, "provider": get_active_provider()}

@app.post("/api/recruiter-screen")
def recruiter_screen(req: Optional[RecruiterScreenRequest] = None):
    """
    Ranks ALL candidates currently in the screening pool (including the uploaded user resume!)
    against the chosen or custom job description.
    """
    if req and req.custom_jd_text and req.custom_jd_text.strip():
        jd_text = req.custom_jd_text
        title = req.custom_jd_title or "Custom Job Opening"
    else:
        jd_key = req.jd_id if req else "ml_engineer"
        info = SAMPLE_JDS.get(jd_key, SAMPLE_JDS["ml_engineer"])
        with open(info["file"], "r", encoding="utf-8") as f:
            jd_text = f.read()
        title = info["title"]

    leaderboard = []
    for cand in CANDIDATE_POOL:
        try:
            matcher = JobMatcher(cand)
            res = matcher.match(jd_text, jd_title=title)
            res["highest_degree"] = cand.get("highest_degree")
            res["estimated_experience_years"] = cand.get("estimated_experience_years")
            res["file_name"] = cand.get("file_name", "resume.pdf")
            res["is_active_user"] = (cand.get("name") == SESSION_CANDIDATE.get("name"))
            leaderboard.append(res)
        except Exception:
            continue

    leaderboard.sort(key=lambda x: x["overall_match_percentage"], reverse=True)
    return {"leaderboard": leaderboard, "job_title": title, "candidate_count": len(leaderboard)}

@app.get("/api/catalog-roles")
def get_catalog_roles(q: Optional[str] = "", category: Optional[str] = "All"):
    """
    Returns live roles from catalog with optional search query and category filtering.
    """
    if recommender.df_roles is None:
        recommender.train_and_save_model()

    df = recommender.df_roles.copy()
    if category and category != "All":
        df = df[df["category"].str.lower() == category.lower()]

    if q and q.strip():
        query = q.lower().strip()
        mask = (
            df["role_name"].str.lower().str.contains(query, na=False) |
            df["category"].str.lower().str.contains(query, na=False) |
            df["required_skills"].str.lower().str.contains(query, na=False) |
            df["job_description"].str.lower().str.contains(query, na=False)
        )
        df = df[mask]

    records = df.to_dict(orient="records")
    return {"roles": records, "total_found": len(records)}

@app.post("/api/catalog-role-match/{role_id}")
def match_catalog_role(role_id: int):
    """
    Real-time matching of active candidate against any specific catalog role.
    """
    global SESSION_CANDIDATE
    if not SESSION_CANDIDATE and CANDIDATE_POOL:
        SESSION_CANDIDATE = CANDIDATE_POOL[0]

    if recommender.df_roles is None:
        recommender.train_and_save_model()

    matching_rows = recommender.df_roles[recommender.df_roles["role_id"] == role_id]
    if matching_rows.empty:
        raise HTTPException(status_code=404, detail="Role ID not found in catalog")

    role_data = matching_rows.iloc[0].to_dict()
    jd_synth = f"{role_data['role_name']}\n{role_data['category']}\nRequired Skills: {role_data['required_skills']}\nSecondary Skills: {role_data.get('secondary_skills', '')}\nTools: {role_data.get('tools_and_frameworks', '')}\n{role_data['job_description']}"

    matcher = JobMatcher(SESSION_CANDIDATE)
    match_result = matcher.match(jd_synth, jd_title=role_data["role_name"])
    match_result["role_data"] = role_data
    return match_result

@app.get("/reports/{filename}")
def serve_report(filename: str):
    fpath = os.path.join(os.path.dirname(__file__), "reports", filename)
    if os.path.exists(fpath):
        return FileResponse(fpath, media_type="application/pdf", filename=filename)
    raise HTTPException(status_code=404, detail="Report file not found")

@app.get("/", response_class=HTMLResponse)
def serve_ui():
    index_path = os.path.join(os.path.dirname(__file__), "templates", "index.html")
    with open(index_path, "r", encoding="utf-8") as f:
        return f.read()

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("web_app:app", host="0.0.0.0", port=8000, reload=True)
