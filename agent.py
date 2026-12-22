import json
import re
import datetime as dt
from pathlib import Path
from typing import Literal
from pydantic import BaseModel, Field, ValidationError
from rank_bm25 import BM25Okapi
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from google import genai

# 1. التطبيع العربي (Arabic Normalisation)
def normalise(text: str) -> str:
    text = text.translate(str.maketrans("٠١٢٣٤٥٦٧٨٩", "0123456789"))
    text = re.sub(r"[\u064B-\u0652\u0640]", "", text)
    text = re.sub("[إأآ]", "ا", text)
    text = text.replace("ة", "ه").replace("ى", "ي")
    return text.lower()

# 2. تحميل السياسات وتجهيز البحث الهجين (BM25 + Vectors + RRF)
POLICIES_PATH = Path(__file__).parent / "policies.json"
CHUNKS = json.loads(POLICIES_PATH.read_text(encoding="utf-8"))
DOCUMENTS = {c["ref"]: c["text"] for c in CHUNKS}
ACTIVE_REFS = [c["ref"] for c in CHUNKS if c["status"] == "active"]

def tokens(text: str) -> list[str]:
    return normalise(text).replace(".", " ").replace(",", " ").replace(":", " ").split()

bm25_index = BM25Okapi([tokens(c["text"]) or ["_"] for c in CHUNKS])
vectorizer = TfidfVectorizer()
chunk_vectors = vectorizer.fit_transform([normalise(c["text"]) for c in CHUNKS])

def keyword_search(query: str, k: int = 3):
    scores = bm25_index.get_scores(tokens(query))
    top = sorted(range(len(CHUNKS)), key=lambda i: -scores[i])[:k]
    return [(float(scores[i]), CHUNKS[i]) for i in top]

def vector_search(query: str, k: int = 3):
    q_vec = vectorizer.transform([normalise(query)])
    scores = cosine_similarity(q_vec, chunk_vectors).flatten()
    top = sorted(range(len(CHUNKS)), key=lambda i: -scores[i])[:k]
    return [(float(scores[i]), CHUNKS[i]) for i in top]

def rrf(list_a, list_b, top: int = 3, c: int = 60):
    scores, chunks_map = {}, {}
    for results_list in (list_a, list_b):
        for rank, (_, chunk) in enumerate(results_list):
            ref = chunk["ref"]
            chunks_map[ref] = chunk
            scores[ref] = scores.get(ref, 0.0) + 1.0 / (c + rank + 1)
    ranked = sorted(scores.items(), key=lambda x: -x[1])[:top]
    return [(score, chunks_map[ref]) for ref, score in ranked]

def hybrid_search(query: str, k: int = 3):
    return rrf(keyword_search(query, 5), vector_search(query, 5), top=k)

# 3. نموذج التحقق لطلبات التصعيد (Pydantic Validation)
ISSUE_TYPES = (
    "delay", "budget_overrun", "scope_creep",
    "resource_shortage", "risk", "quality_issue",
    "vendor_issue", "other", "technical_issue"
)

class ProjectStatusReport(BaseModel):
    project_code: str | None = Field(default=None, pattern=r"^(M[1-4]|P[0-9]{2})$")
    date: dt.date | None = None
    issue_type: Literal[ISSUE_TYPES]
    escalation_required: bool

# 4. فحص الاستشهادات (Citation Checker)
def check_citations(answer: str, given_refs: list[str]):
    refs = re.findall(r"\[([A-Za-z0-9\.]+)\]", answer)
    if not refs:
        return {"cited": False, "refs": [], "in_force": False, "status": "No Citation"}
    details = []
    all_valid = True
    for ref in refs:
        exists = ref in DOCUMENTS
        given = ref in given_refs
        in_force = ref in ACTIVE_REFS
        if not (exists and given and in_force):
            all_valid = False
        details.append({"ref": ref, "exists": exists, "given": given, "in_force": in_force})
    return {
        "cited": True,
        "refs": refs,
        "details": details,
        "status": "Accepted" if all_valid else "Rejected (Invalid or Deprecated Ref)"
    }

# 5. الدالة الرئيسية للتفاعل مع Gemini
def run_pmo_agent(user_message: str, api_key: str):
    client = genai.Client(api_key=api_key)
    norm_msg = normalise(user_message)

    # أ) استرجاع المقاطع بالبحث الهجين
    retrieved = hybrid_search(norm_msg, k=3)
    given_refs = [c["ref"] for _, c in retrieved]
    context_text = "\n".join(
        [f"[{c['ref']}] (status: {c['status']}): {c['text']}" for _, c in retrieved]
    )

    # ب) توجيه النموذج للإجابة أو استخراج بلاغ تصعيد
    system_prompt = f"""
أنت مساعد ذكي رسمي لمكتب إدارة المشاريع التنفيذي (PMO Smart Assistant).
أجب بنفس لغة المستخدم (عربي أو إنجليزي) وبأسلوب مهني ومختصر.

لديك مهمتان:
1. إذا كان المستخدم يسأل عن سياسة أو إجراء: أجب فقط من المقاطع التالية (تجاهل أي سياسة حالتها deprecated). يجب أن تذكر رمز المرجع بين قوسين مربعين مثل [P03.2].
2. إذا كان المستخدم يبلّغ عن حالة مشروع أو يطلب تصعيداً (مثل تأخر مشروع أو مشكلة): أضف في نهاية ردك بلوك JSON بالصيغة التالية فقط:
```json
{{"project_code": "P27", "date": "{dt.date.today().isoformat()}", "issue_type": "delay", "escalation_required": true}}
