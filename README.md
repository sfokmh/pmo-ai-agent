# PMO AI Agent
https://pmo-ai-agent-o7vhfs5dgpa8vyrgsiqdnj.streamlit.app/

نظام وكيل ذكاء اصطناعي متكامل لدعم مكتب إدارة المشاريع (PMO) في معالجة تقارير الحالة، واسترجاع السياسات، والتحقق من صحة الإجابات.

## المكونات الرئيسية
- **Arabic Normalisation:** إزالة التشكيل، توحيد الهمزات، وتحويل الأرقام العربية إلى إنجليزية.
- **Structured Output & Repair Loop:** التحقق من البيانات عبر Pydantic مع حلقة إصلاح ذاتي وتوجيه الحالات المتعثرة إلى `human_queue`.
- **Hybrid Search (BM25 + Vectors + RRF):** البحث الهجين في سياسة التصعيد (`PMO Escalation Policy`).
- **Citation Checker:** التحقق من وجود المرجع وسريان مفعوله ودعمه للإجابة قبل قبولها.
- **Evaluation:** قياس `Hit@1` و `Hit@5` و `MRR` ونسبة نجاح الإصلاح (`Before/After Repair`).

## طريقة التشغيل محلياً
```bash
pip install -r requirements.txt
streamlit run app.py
