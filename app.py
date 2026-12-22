import streamlit as st
from agent import run_pmo_agent

st.set_page_config(page_title="PMO Smart Assistant", page_icon="💬", layout="wide")

st.title("💬 PMO Smart Assistant")
st.caption("مساعد ذكي لمكتب إدارة المشاريع التنفيذي — مدعوم بـ Gemini + Hybrid Search + Citation Checker + Pydantic")

# جلب مفتاح API من إعدادات Streamlit Secrets أو من الشريط الجانبي
api_key = st.secrets.get("GEMINI_API_KEY", "") if hasattr(st, "secrets") else ""

with st.sidebar:
    st.header("⚙️ الإعدادات")
    if not api_key:
        api_key = st.text_input("أدخل Gemini API Key", type="password")
    else:
        st.success("تم ربط Gemini API بنجاح")

    st.divider()
    st.subheader("💡 أمثلة سريعة للتجربة")
    example_prompts = [
        "كم مدة رفع تقارير حالة المشروع؟",
        "متى يكون التصعيد متاحاً وما هي آليته؟",
        "المشروع رقم P٢٧ تأخر عن موعده وأحتاج تصعيده للجنة",
        "ما هي مراحل تطوير التطبيقات وبوابات العبور؟"
    ]
    for ex in example_prompts:
        if st.button(ex, use_container_width=True):
            st.session_state["pending_prompt"] = ex

    show_trace = st.toggle("إظهار ما حدث في الخلفية (للعرض التقديمي)", value=True)
    if st.button("🗑️ مسح المحادثة", use_container_width=True):
        st.session_state["messages"] = []
        st.rerun()

if "messages" not in st.session_state:
    st.session_state["messages"] = [
        {
            "role": "assistant",
            "content": "أهلاً بك في **مساعد مكتب إدارة المشاريع (PMO)**! يمكنك سؤالي عن سياسات المكتب (التقارير، التصعيد، بوابات العبور) أو إرسال بلاغ عن مشروع متعثر لأستخرج بياناته تلقائياً."
        }
    ]

# عرض سجل المحادثة
for msg in st.session_state["messages"]:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg.get("trace") and show_trace:
            with st.expander("🔍 تفاصيل المعالجة في الخلفية"):
                st.write("**النص بعد التطبيع:**", msg["trace"]["normalised_input"])
                st.write("**المراجع المسترجعة (Hybrid Search):**", [c["ref"] for c in msg["trace"]["retrieved"]])
                st.write("**فحص الاستشهادات:**", msg["trace"]["citation_check"]["status"])
                if msg["trace"]["extracted_json"]:
                    st.write(f"**بيانات البلاغ المستخرجة (Pydantic: {msg['trace']['validation_status']}):**")
                    st.json(msg["trace"]["extracted_json"])

# استقبال رسالة جديدة من مربع الإدخال أو من الأزرار السريعة
prompt = st.chat_input("اكتب سؤالك أو بلاغ حالة المشروع هنا...")
if "pending_prompt" in st.session_state:
    prompt = st.session_state.pop("pending_prompt")

if prompt:
    if not api_key:
        st.warning("يرجى إدخال Gemini API Key أولاً في الشريط الجانبي أو إضافته في Streamlit Secrets.")
        st.stop()

    st.session_state["messages"].append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        with st.spinner("جاري البحث في السياسات والتحليل..."):
            result = run_pmo_agent(prompt, api_key)
            st.markdown(result["answer"])

            if show_trace:
                with st.expander("🔍 تفاصيل المعالجة في الخلفية"):
                    st.write("**النص بعد التطبيع:**", result["normalised_input"])
                    st.write("**المراجع المسترجعة (Hybrid Search):**", [c["ref"] for c in result["retrieved"]])
                    st.write("**فحص الاستشهادات:**", result["citation_check"]["status"])
                    if result["extracted_json"]:
                        st.write(f"**بيانات البلاغ المستخرجة (Pydantic: {result['validation_status']}):**")
                        st.json(result["extracted_json"])

    st.session_state["messages"].append({
        "role": "assistant",
        "content": result["answer"],
        "trace": result
    })
