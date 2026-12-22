import streamlit as st
from pipeline import (
    project_name,
    normalise,
    run_repair_loop,
    repair_instruction,
    hybrid_search,
    check_citation,
    get_search_evaluation_df,
    get_repair_evaluation_df
)

st.set_page_config(page_title="PMO AI Agent", page_icon="📊", layout="wide")

st.title("📊 PMO AI Agent — Live Demo")
st.caption(f"Project: **{project_name.upper()}** | Executive Project Management Office Assistant")

tab1, tab2, tab3, tab4 = st.tabs([
    "1️⃣ التطبيع والتحقق (Repair Loop)",
    "2️⃣ البحث الهجين (Hybrid Search)",
    "3️⃣ فحص الاستشهادات (Citation Checker)",
    "4️⃣ لوحة التقييم (Evaluation)"
])

with tab1:
    st.subheader("معالجة الرسائل العربية والتحقق عبر Pydantic")
    user_msg = st.text_input(
        "أدخل رسالة حالة المشروع:",
        value="المشروع رقم P٢٧ تأخر عن موعده أمس وأحتاج إلى تصعيد الأمر"
    )
    if user_msg:
        st.info(f"**النص بعد التطبيع (Normalised):** {normalise(user_msg)}")

    col1, col2, col3 = st.columns(3)
    with col1:
        p_code = st.text_input("رمز المشروع (project_code)", value="P27")
    with col2:
        r_date = st.text_input("تاريخ التقرير (YYYY-MM-DD)", value="2026-11-14")
    with col3:
        esc = st.checkbox("يتطلب تصعيداً؟ (escalation_required)", value=True)

    attempts_text = st.text_input(
        "محاولات نوع المشكلة (مفصولة بفاصلة لمحاكاة التصحيح الذاتي):",
        value="late, late, delay"
    )

    if st.button("تشغيل التحقق وحلقة الإصلاح"):
        attempts = [a.strip() for a in attempts_text.split(",") if a.strip()]
        logs, final_json, h_queue = run_repair_loop(p_code, r_date, esc, attempts)
        for log in logs:
            if log["status"] == "Valid":
                st.success(f"المحاولة {log['attempt']}: صالحة (Valid)")
            else:
                st.warning(f"المحاولة {log['attempt']}: غير صالحة — {log['message']} | الإجراء: {log['action']}")
        if final_json:
            st.json(final_json)
        elif h_queue:
            st.error(f"تم تحويل الطلب إلى Human Queue: {h_queue}")
            st.code(repair_instruction)

with tab2:
    st.subheader("البحث في سياسة التصعيد (BM25 + Vectors + RRF)")
    query = st.text_input("اسأل الوكيل:", value="How many days to submit a status report?")
    if st.button("بحث هجين"):
        results = hybrid_search(query, k=3)
        for score, chunk in results:
            st.markdown(f"**[{chunk['ref']}]** (Score: `{score:.4f}`) — {chunk['text']}")

with tab3:
    st.subheader("التحقق من صحة الاستشهاد بالسياسة (Citation Checker)")
    ans_choice = st.radio(
        "اختر إجابة لاختبار الفاحص:",
        [
            "Within 14 days. [P03.2]",
            "Within 7 days. [P31.2]"
        ]
    )
    if st.button("فحص الإجابة"):
        ref, checks, decision = check_citation(ans_choice, ["P03.2", "P31.2"], "14 days")
        st.write("**المرجع المستخرج:**", ref)
        st.json(checks)
        if decision == "Accepted":
            st.success(f"القرار النهائي: {decision}")
        else:
            st.error(f"القرار النهائي: {decision} (المرجع غير ساري المفعول أو لا يدعم الإجابة)")

with tab4:
    st.subheader("مؤشرات تقييم الأداء (Evaluation Metrics)")
    st.markdown("**1. تقييم استرجاع المعلومات (Search Evaluation)**")
    st.dataframe(get_search_evaluation_df(), use_container_width=True)
    st.markdown("**2. تقييم حلقة الإصلاح (Repair Rate — Target: 95%)**")
    st.dataframe(get_repair_evaluation_df(), use_container_width=True)
