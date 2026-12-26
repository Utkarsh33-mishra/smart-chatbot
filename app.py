from flask import Flask, jsonify, render_template, request
from bs4 import BeautifulSoup
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from urllib.parse import urlparse, quote_plus
import requests
import re

app = Flask(__name__)

# --- CONFIGURATION & URLS ---
UNIVERSITY_NAME = "Veer Bahadur Singh Purvanchal University (VBSPU)"
UNIVERSITY_URL = "https://www.vbspu.ac.in/en"
OFFICIALS_URL = "https://www.vbspu.ac.in/en/page/officials-details"
VC_URL = "https://www.vbspu.ac.in/en/page/our-vice-chancellor"
REACH_URL = "https://www.vbspu.ac.in/en/page/how-to-reach"
ADMISSION_URL = "https://www.vbspu.ac.in/en/page/admission"
SCHOLARSHIP_URL = "https://scholarship.up.gov.in/"
LIBRARY_URL = "https://vbspu.ac.in/en/page/central-library"
FACILITIES_URL = "https://vbspu.ac.in/en/article/facilities-uns"
COURSES_URL = "https://www.vbspu.ac.in/en/page/courses-uns-institute-of-engineering-and-technology"
ABOUT_URL = "https://www.vbspu.ac.in/en/page/uns-institute-of-engineering-and-technology"
FET_URL = "https://www.vbspu.ac.in/en/page/dean-of-faculty-fet"
CSE_COURSES_URL = "https://www.vbspu.ac.in/en/page/course-department-computer-science-and-engineering"
UNSIET_FACULTY_URL = "https://vbspu.ac.in/en/page/faculty-uns-institute-of-engineering-and-technology"
CSE_FACULTY_URL = "https://vbspu.ac.in/en/page/faculty-department-of-computer-science-and-engineering1"

# NEW ADDITIONS FOR YOUR CATEGORIES
FEE_URL = "https://www.vbspu.ac.in/en/page/admission"
EXAM_URL = "https://www.vbspu.ac.in/"
SYLLABUS_URL = "https://www.vbspu.ac.in/en/page/syllabus"
HOSTEL_URL = "https://www.vbspu.ac.in/en/page/hostels"
PLACEMENT_URL = "https://www.vbspu.ac.in/en/page/training-and-placement-cell"
STUDENT_PORTAL_URL = "https://vbspuerp.in/" # Common ERP portal format

ALLOWED_HOSTS = {"vbspu.ac.in", "www.vbspu.ac.in", "scholarship.up.gov.in", "vbspuerp.in"}

SOURCES = [
    {"name": "VBSPU Official Website", "url": UNIVERSITY_URL, "topics": ["general", "university", "history", "status", "contact"]},
    {"name": "How to Reach VBSPU", "url": REACH_URL, "topics": ["location"]},
    {"name": "Fee Structure", "url": FEE_URL, "topics": ["fee"]},
    {"name": "Examinations", "url": EXAM_URL, "topics": ["examination", "academic_rules"]},
    {"name": "Syllabus", "url": SYLLABUS_URL, "topics": ["courses", "cse_courses"]},
    {"name": "Hostels", "url": HOSTEL_URL, "topics": ["hostel"]},
    {"name": "Placements", "url": PLACEMENT_URL, "topics": ["placement"]},
    {"name": "University Officials", "url": OFFICIALS_URL, "topics": ["contact", "vc", "complaint"]},
    {"name": "Vice-Chancellor Information", "url": VC_URL, "topics": ["vc"]},
    {"name": "VBSPU Admissions", "url": ADMISSION_URL, "topics": ["admission"]},
    {"name": "UP Scholarship Portal", "url": SCHOLARSHIP_URL, "topics": ["scholarship"]},
    {"name": "Central Library", "url": LIBRARY_URL, "topics": ["library"]},
    {"name": "UNSIET Facilities", "url": FACILITIES_URL, "topics": ["facilities", "location"]},
    {"name": "UNSIET Courses", "url": COURSES_URL, "topics": ["courses", "unsiet"]},
    {"name": "UNSIET Introduction", "url": ABOUT_URL, "topics": ["unsiet"]},
    {"name": "Faculty of Engineering", "url": FET_URL, "topics": ["faculty", "courses"]},
    {"name": "CSE Courses", "url": CSE_COURSES_URL, "topics": ["cse_courses"]},
    {"name": "UNSIET Faculty", "url": UNSIET_FACULTY_URL, "topics": ["faculty"]},
    {"name": "CSE Faculty", "url": CSE_FACULTY_URL, "topics": ["cse_faculty"]},
]

# --- NLP & UTILITY FUNCTIONS ---
def normalize(text):
    text = (text or "").lower().replace("b. tech", "btech").replace("b.tech", "btech").replace("m.tech", "mtech")
    text = re.sub(r"[^a-z0-9\s₹]", " ", text)
    return re.sub(r"\s+", " ", text).strip()

def has_any(text, phrases):
    return any(phrase in text for phrase in phrases)

def get_topic(question):
    q = normalize(question)

    # 14. Complaints / Grievances / Feedback
    if has_any(q, ["complaint", "feedback", "grievance", "harassment", "bullying", "anti ragging", "anti-ragging", "problem with", "incorrect information"]):
        return "complaint"

    # 13. Technical Support & Portal
    if has_any(q, ["portal", "password", "login", "reset", "email address in university", "digital identity", "online classes", "technical support", "update my contact"]):
        return "portal"

    # 12. Certificates & ID Cards
    if has_any(q, ["identity card", "id card", "bonafide", "character certificate", "transfer certificate", "degree certificate", "transcript", "migration"]):
        return "certificate"

    # 11. Scholarships
    if has_any(q, ["scholarship", "financial assistance", "dashmottar", "post matric", "pre matric"]):
        return "scholarship"

    # 10. Placements & Career
    if has_any(q, ["placement", "recruit", "internship", "career", "interview", "aptitude", "mock interview", "companies"]):
        return "placement"

    # 9. Campus Facilities
    if has_any(q, ["facility", "facilities", "wifi", "wi-fi", "wi fi", "lab", "sports", "gym", "gymnasium", "medical", "first aid", "first-aid", "cafeteria", "bus", "transportation", "lost item", "emergency"]):
        return "facilities"

    # 8. Hostel
    if has_any(q, ["hostel", "accommodation", "mess", "curfew", "room", "food"]):
        return "hostel"

    # 7. Library
    if has_any(q, ["library", "book", "journal", "question paper", "lecture notes", "fine", "borrow"]):
        return "library"

    # 6. Attendance & Academic Rules
    if has_any(q, ["attendance", "leave", "academic calendar", "semester begin", "semester end", "credit", "promotion", "academic regulation"]):
        return "academic_rules"

    # 5. Examinations & Results
    if has_any(q, ["exam", "examination", "timetable", "admit card", "passing percentage", "grading", "result", "rechecking", "revaluation", "photocopy", "backlog", "marksheet", "fail"]):
        return "examination"

    # 4. Fees (Must be checked BEFORE courses to catch "btech fee")
    if has_any(q, ["fee", "fees", "tuition", "payment", "refund", "late fee", "cost", "charge", "receipt", "installment"]):
        return "fee"

    # 2. Admission
    if has_any(q, ["admission", "apply", "entrance", "eligibility", "jee", "last date", "application form", "document", "status", "cancel"]):
        return "admission"

    # 3. Courses & Departments
    if has_any(q, ["course", "courses", "branch", "branches", "undergraduate", "postgraduate", "phd", "btech", "mtech", "duration", "syllabus", "curriculum", "subject"]):
        if has_any(q, ["cse", "computer science", "artificial intelligence", "data science"]):
            return "cse_courses"
        return "courses"

    if has_any(q, ["faculty", "department", "head of", "hod", "teacher", "professor"]):
        if has_any(q, ["cse", "computer science"]):
            return "cse_faculty"
        return "faculty"

    # 1. General & Admin
    if has_any(q, ["vice chancellor", "director", "vc"]): 
        return "vc"
    if has_any(q, ["contact", "phone number", "email", "helpline", "office hour", "working hour", "administration"]): 
        return "contact"
    if has_any(q, ["where is", "located", "location", "address", "reach", "map"]): 
        return "location"
    if has_any(q, ["name of university", "full form", "public or private", "government", "established", "website", "notice"]): 
        return "university"
    if has_any(q, ["unsiet", "institute", "about college"]): 
        return "unsiet"

    return "general"

def payload(reply, source_name="VBSPU Official Website", source_url=UNIVERSITY_URL, extra_url=None, extra_name=None):
    data = {"reply": reply, "source_name": source_name, "source_url": source_url}
    if extra_url:
        data["additional_source_url"] = extra_url
        data["additional_source_name"] = extra_name or "Additional official source"
    return data

def direct_answer(topic, question):
    q = normalize(question)

    if topic == "university":
        return payload(
            f"{UNIVERSITY_NAME} is a state (government) university established to provide higher education. Visit the official website for working hours and notices.",
            "VBSPU Official Website", UNIVERSITY_URL
        )
    if topic == "location":
        return payload(
            "VBSPU is located in Siddikpur, Jaunpur, Uttar Pradesh. You can reach via road or rail from major cities.",
            "How to Reach VBSPU", REACH_URL,
            "https://www.google.com/maps/search/?api=1&query=" + quote_plus("Veer Bahadur Singh Purvanchal University Jaunpur"),
            "Open VBSPU in Google Maps"
        )
    if topic == "contact":
        return payload(
            "For administration queries, official email addresses, and contact numbers, please refer to the official university directory. Working hours are typically 10:00 AM to 5:00 PM.",
            "University Officials", OFFICIALS_URL
        )
    if topic == "vc":
        return payload(
            "You can find details regarding the current Vice-Chancellor and other top officials on the VC page.",
            "Vice-Chancellor", VC_URL,
            OFFICIALS_URL, "University Officials"
        )
    if topic == "fee":
        return payload(
            "For precise details on B.Tech tuition fees, semester fees, hostel fees, refund policies, and online payment methods, please visit the official VBSPU Fee Structure page.",
            "Fee Structure", FEE_URL
        )
    if topic == "admission":
        return payload(
            "Admissions are generally based on entrance exams (like JEE) and merit. For eligibility, application forms, deadlines, required documents, and cancellation policies, check the Admissions portal.",
            "VBSPU Admissions", ADMISSION_URL
        )
    if topic == "courses":
        return payload(
            "VBSPU offers various Undergraduate (B.Tech), Postgraduate (M.Tech/MBA/MCA), and PhD programs across multiple branches. To view durations, syllabus, and available faculties, check the courses page.",
            "UNSIET Courses", COURSES_URL,
            SYLLABUS_URL, "Course Syllabus"
        )
    if topic == "cse_courses":
        return payload(
            "The Computer Science and Engineering (CSE) department offers B.Tech programs. Subjects include AI, Data Science, and core engineering topics. Check the CSE curriculum here.",
            "CSE Courses", CSE_COURSES_URL,
            SYLLABUS_URL, "Download Syllabus"
        )
    if topic == "faculty":
        return payload(
            "You can find department heads (HODs) and teaching staff details in the UNSIET faculty directory.",
            "UNSIET Faculty", UNSIET_FACULTY_URL
        )
    if topic == "cse_faculty":
        return payload(
            "Details about the Head of Department and professors for Computer Science and Engineering are available on the CSE Faculty page.",
            "CSE Faculty", CSE_FACULTY_URL
        )
    if topic == "examination":
        return payload(
            "VBSPU publishes exam schedules, timetables, and admit card links as PDF notices. To find your timetable, go to the official VBSPU homepage and check the 'Latest News' or 'Notices' section.",
            "VBSPU Official Website (Notices)", EXAM_URL
        )
    if topic == "academic_rules":
        return payload(
            "Generally, a 75% attendance is required. For detailed rules on the credit system, academic calendar, passing percentage, and promotion to the next year, please refer to the Academic Regulations.",
            "Examination Cell", EXAM_URL
        )
    if topic == "library":
        return payload(
            "The Central Library provides books, journals, previous years' question papers, and digital resources. For library cards, borrowing limits, and timings, check the library portal.",
            "Central Library", LIBRARY_URL
        )
    if topic == "hostel":
        return payload(
            "VBSPU provides separate hostels for boys and girls. For mess charges, Wi-Fi availability, room allocation, and hostel rules/curfews, visit the official Hostel page.",
            "VBSPU Hostels", HOSTEL_URL
        )
    if topic == "facilities":
        return payload(
            "Campus facilities include Wi-Fi, computer labs, medical centers, sports grounds, a gymnasium, and cafeterias. Contact the administrative office for specific lab or bus timings.",
            "UNSIET Facilities", FACILITIES_URL
        )
    if topic == "placement":
        return payload(
            "The Training and Placement Cell organizes campus recruitment drives, internships, and mock interviews. Check the placement portal for eligibility and upcoming companies.",
            "Placements & Training", PLACEMENT_URL
        )
    if topic == "scholarship":
        return payload(
            "Students can apply for merit and need-based government scholarships. Submit your documents and track your status via the UP Scholarship Portal.",
            "UP Scholarship Portal", SCHOLARSHIP_URL
        )
    if topic == "certificate":
        return payload(
            "To request a student ID, bonafide certificate, migration/transfer certificate, transcript, or degree, contact the student helpdesk or academic section on campus.",
            "VBSPU Official Website", UNIVERSITY_URL
        )
    if topic == "portal":
        return payload(
            "To log in, reset your password, update contact details, or access online classes, use the VBSPU Student Portal/ERP. If you face technical issues, contact the IT helpdesk.",
            "Student Portal / ERP", STUDENT_PORTAL_URL
        )
    if topic == "complaint":
        return payload(
            "VBSPU has a strict anti-ragging policy. To submit a grievance, report harassment, or provide feedback, contact the Grievance Cell or Anti-Ragging committee immediately.",
            "University Officials", OFFICIALS_URL
        )
    
    return None

# --- WEB SCRAPING & NLP ---
def fetch_documents(topic):
    documents = []
    headers = {"User-Agent": "Mozilla/5.0 (compatible; VBSPUEnquiryBot/2.0)"}
    for source in SOURCES:
        if topic != "general" and topic not in source["topics"]:
            continue
        try:
            response = requests.get(source["url"], headers=headers, timeout=6)
            response.raise_for_status()
            host = urlparse(response.url).hostname or ""
            if host not in ALLOWED_HOSTS:
                continue
            soup = BeautifulSoup(response.text, "html.parser")
            for tag in soup(["script", "style", "nav", "footer", "header", "noscript", "svg", "form"]):
                tag.decompose()
            for element in soup.find_all(["h1", "h2", "h3", "h4", "p", "li", "tr", "td"]):
                text = " ".join(element.get_text(" ", strip=True).split())
                if 10 <= len(text) <= 500:
                    documents.append({"text": text, "name": source["name"], "url": source["url"]})
        except requests.RequestException as exc:
            app.logger.info("Skipping %s: %s", source["name"], exc)

    unique, seen = [], set()
    for doc in documents:
        key = normalize(doc["text"])
        if key and key not in seen:
            seen.add(key)
            unique.append(doc)
    return unique

def find_best_answers(question, documents, limit=3, threshold=0.10):
    if not documents:
        return []
    try:
        vectorizer = TfidfVectorizer(stop_words="english", ngram_range=(1, 2))
        matrix = vectorizer.fit_transform([normalize(question)] + [d["text"] for d in documents])
        scores = cosine_similarity(matrix[0:1], matrix[1:]).flatten()
    except ValueError:
        return []
    ranked = sorted(zip(scores, documents), key=lambda item: item[0], reverse=True)
    return [doc for score, doc in ranked if score >= threshold][:limit]

def concise_snippets(question, docs, limit=3):
    q = normalize(question)
    ranked = find_best_answers(q, docs, limit=limit, threshold=0.10)
    result = []
    for doc in ranked:
        text = re.sub(r"\s+", " ", doc["text"]).strip()
        if len(text) > 240:
            text = text[:237].rsplit(" ", 1)[0] + "..."
        if text not in result:
            result.append(text)
    return result

# --- ROUTES ---
@app.route("/")
def home():
    return render_template("index.html")

@app.route("/health")
def health():
    return jsonify({"status": "running"})

@app.route("/chat", methods=["POST"])
def chat():
    data = request.get_json(silent=True) or {}
    question = (data.get("question") or "").strip()
    if not question:
        return jsonify({"reply": "Please enter a question."}), 400
    if len(question) > 300:
        return jsonify({"reply": "Please keep your question under 300 characters."}), 400

    # 1. Identify Topic
    topic = get_topic(question)
    
    # 2. Check for an immediate, robust direct answer
    direct = direct_answer(topic, question)
    if direct:
        return jsonify(direct)

    # 3. Fallback: Fetch documents and use TF-IDF if it's a niche question
    docs = fetch_documents(topic)
    answers = concise_snippets(question, docs, limit=3)
    if not answers:
        return jsonify(payload(
            "I couldn't verify that specific detail from the configured official pages. Please check the official VBSPU website directly.",
            "VBSPU Official Website", UNIVERSITY_URL
        ))

    reply = "\n".join(f"• {answer}" for answer in answers)
    best = find_best_answers(question, docs, limit=1, threshold=0.10)
    source = best[0] if best else docs[0]
    return jsonify(payload(reply, source["name"], source["url"]))


if __name__ == "__main__":
    app.run(debug=True)