import re
import json
import datetime as dt
import pandas as pd
from typing import Literal
from pydantic import BaseModel, Field, ValidationError
from rank_bm25 import BM25Okapi
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

project_name = "pmo"

# 1. Arabic Normalisation
def normalise(text: str) -> str:
    text = text.translate(str.maketrans("٠١٢٣٤٥٦٧٨٩", "0123456789"))
    text = re.sub(r"[\u064B-\u0652\u0640]", "", text)
    text = re.sub("[إأآ]", "ا", text)
    text = text.replace("ة", "ه").replace("ى", "ي")
    return text.lower()

# 2. Schema & Validation (Pydantic)
issue_types = (
    "delay", "budget_overrun", "scope_creep",
    "resource_shortage", "risk", "quality_issue",
    "vendor_issue", "other", "technical_issue"
)

class ProjectStatusReport(BaseModel):
    project_code: str | None = Field(
        default=None, pattern=r"^(M[1-4]|P[0-9]{2})$"
    )
    date: dt.date | None = None
    issue_type: Literal[issue_types]
    escalation_required: bool

repair_instruction = (
    "Please fix the invalid PMO project report fields "
    "(use English digits for project_code, ISO format YYYY-MM-DD for date, "
    "and an allowed issue_type) and reply with the corrected JSON only."
)

def run_repair_loop(project_code: str, report_date: str, escalation_required: bool, issues_attempts: list[str], max_repairs: int = 2):
    logs = []
    final_result = None
    human_queue = []
    last_error = ""

    for i in range(max_repairs + 1):
        current_issue = issues_attempts[min(i, len(issues_attempts) - 1)]
        reply = {
            "project_code": project_code,
            "date": report_date,
            "issue_type": current_issue,
            "escalation_required": escalation_required
        }
        try:
            validated = ProjectStatusReport.model_validate(reply)
            logs.append({"attempt": i + 1, "status": "Valid", "input": reply, "message": "Accepted"})
            final_result = json.loads(validated.model_dump_json())
            break
        except ValidationError as e:
            last_error = e.errors()[0]["msg"]
            action = "Repair" if i < max_repairs else "Send to Human Queue"
            logs.append({"attempt": i + 1, "status": "Invalid", "input": reply, "message": last_error, "action": action})
    else:
        human_queue.append({"project_code": project_code, "error": last_error})

    return logs, final_result, human_queue

# 3. Knowledge Base (Chunks & Policies)
CHUNKS = [
    {"ref": "P03.1", "text": "PMO Escalation Policy. Eligibility. Escalation is available for delayed projects."},
    {"ref": "P03.2", "text": "PMO Escalation Policy. Reporting Period. Status reports must be submitted within 14 days."},
    {"ref": "P03.3", "text": "PMO Escalation Policy. Escalation Method. Escalations are submitted to the executive PMO committee."}
]

DOCUMENTS = {
    "P03.1": "Escalation for delayed projects.",
    "P03.2": "Status reports within 14 days.",
    "P03.3": "Escalations to the executive PMO committee.",
    "P31.2": "Status reports within 7 days."
}
ACTIVE_REFS = ["P03.1", "P03.2", "P03.3"]

QS = [
    {"question": "When is escalation available?", "source": "P03.1", "lang": "en"},
    {"question": "What is the reporting period?", "source": "P03.2", "lang": "en"},
    {"question": "Who receives the escalations?", "source": "P03.3", "lang": "en"},
    {"question": "متى يكون التصعيد متاحاً للمشاريع؟", "source": "P03.1", "lang": "ar"},
    {"question": "كم مدة رفع تقارير حالة المشروع؟", "source": "P03.2", "lang": "ar"},
    {"question": "من الجهة التي تستلم التصعيدات؟", "source": "P03.3", "lang": "ar"}
]

# 4. Hybrid Search (BM25 + Vectors + RRF)
def tokens(text: str) -> list[str]:
    return normalise(text).replace(".", "").replace(",", "").split()

bm25_index = BM25Okapi([tokens(c["text"]) or ["_"] for c in CHUNKS])

def keyword_search(question: str, k: int = 5):
    scores = bm25_index.get_scores(tokens(question))
    top = sorted(range(len(CHUNKS)), key=lambda i: -scores[i])[:k]
    return [(float(scores[i]), CHUNKS[i]) for i in top]

vectorizer = TfidfVectorizer()
chunk_vectors = vectorizer.fit_transform([c["text"] for c in CHUNKS])

def vector_search(question: str, k: int = 5):
    q_vec = vectorizer.transform([question])
    scores = cosine_similarity(q_vec, chunk_vectors).flatten()
    top = sorted(range(len(CHUNKS)), key=lambda i: -scores[i])[:k]
    return [(float(scores[i]), CHUNKS[i]) for i in top]

def rrf(list_a, list_b, top: int = 5, c: int = 60):
    scores = {}
    chunks_map = {}
    for results_list in (list_a, list_b):
        for rank, (_, chunk) in enumerate(results_list):
            ref = chunk["ref"]
            chunks_map[ref] = chunk
            scores[ref] = scores.get(ref, 0.0) + 1.0 / (c + rank + 1)
    ranked = sorted(scores.items(), key=lambda x: -x[1])[:top]
    return [(score, chunks_map[ref]) for ref, score in ranked]

def hybrid_search(question: str, k: int = 5, depth: int = 20):
    return rrf(keyword_search(question, depth), vector_search(question, depth), top=k)

# 5. Evaluation Metrics
def evaluate(search_fn, questions):
    h1 = h5 = rr = 0
    for q in questions:
        refs = [c["ref"] for _, c in search_fn(q["question"], 5)]
        source = q["source"]
        h1 += source in refs[:1]
        h5 += source in refs
        rr += 1 / (refs.index(source) + 1) if source in refs else 0
    n = len(questions)
    return {
        "Hit@1": round(h1 / n, 2),
        "Hit@5": round(h5 / n, 2),
        "MRR": round(rr / n, 2)
    }

def get_search_evaluation_df() -> pd.DataFrame:
    results = {
        "BM25": evaluate(keyword_search, QS),
        "Vectors": evaluate(vector_search, QS),
        "Hybrid (RRF)": evaluate(hybrid_search, QS)
    }
    return pd.DataFrame(results).T

def get_repair_evaluation_df(total_reports=50, valid_before=40, repaired=9):
    valid_after = valid_before + repaired
    human_queue = total_reports - valid_after
    before_rate = valid_before / total_reports * 100
    after_rate = valid_after / total_reports * 100
    return pd.DataFrame({
        "Stage": ["Before Repair", "After Repair"],
        "Valid Reports": [valid_before, valid_after],
        "Invalid Reports": [total_reports - valid_before, human_queue],
        "Valid Rate (%)": [before_rate, after_rate]
    })

# 6. Citation Checker
def check_citation(answer: str, given_refs: list[str], expected: str):
    ref = answer.split("[")[1].split("]")[0] if "[" in answer and "]" in answer else ""
    checks = {
        "Cited": bool(ref),
        "Exists": ref in DOCUMENTS,
        "Given": ref in given_refs,
        "In Force": ref in ACTIVE_REFS,
        "Supports": expected in answer and expected in DOCUMENTS.get(ref, "")
    }
    decision = "Accepted" if all(checks.values()) else "Rejected"
    return ref, checks, decision
