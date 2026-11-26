import io, json, os, tempfile, time
import pandas as pd
import streamlit as st
from google import genai

st.set_page_config(page_title="AI Call Audit Tool", layout="wide")
st.title("AI Call Audit Tool")

with st.sidebar:
    api_key = st.text_input("Gemini API key (free)", type="password")
    model = st.text_input("Model name", value="gemini-2.5-flash")
    gap = st.slider("Seconds between calls (avoid rate limits)", 0, 30, 8)
    qa_name = st.text_input("QA name")

template = pd.DataFrame({
    "Parameter": ["Greeting", "Active listening", "Correct information", "Closing"],
    "Description": ["Agent greets with brand name and own name",
                    "No interruptions, acknowledges customer",
                    "Gives accurate info as per SOP",
                    "Recaps and offers further help"],
    "Weightage": [10, 20, 50, 20],
    "Fatal": ["No", "No", "Yes", "No"],
})
st.download_button("Download audit form template (CSV)",
                   template.to_csv(index=False), "audit_form_template.csv")

c1, c2 = st.columns(2)
form_file = c1.file_uploader("1. Audit form (xlsx/csv): Parameter, Description, Weightage, Fatal",
                             type=["xlsx", "csv"])
sop_files = c2.file_uploader("2. SOP documents (txt, pdf, docx) - select several",
                             type=["txt", "pdf", "docx"], accept_multiple_files=True)
calls = st.file_uploader("3. Call recordings (mp3, wav, m4a)",
                         type=["mp3", "wav", "m4a", "aac", "ogg"],
                         accept_multiple_files=True)


def read_sop(files):
    text = ""
    for f in files or []:
        name = f.name.lower()
        part = ""
        if name.endswith(".txt"):
            part = f.read().decode("utf-8", errors="ignore")
        elif name.endswith(".pdf"):
            from pypdf import PdfReader
            part = "\n".join(p.extract_text() or "" for p in PdfReader(f).pages)
        elif name.endswith(".docx"):
            import docx
            d = docx.Document(f)
            part = "\n".join(p.text for p in d.paragraphs)
            for t in d.tables:
                for row in t.rows:
                    part += "\n" + " | ".join(c.text.strip() for c in row.cells)
        text += f"\n\n=== {f.name} ===\n{part}"
    return text


def build_prompt(form, sop):
    params = "\n".join(
        f"- {r.Parameter} | Weightage {r.Weightage} | Fatal: {r.Fatal} | Criteria: {r.Description}"
        for r in form.itertuples())
    return f"""You are a strict contact-centre QA auditor. Listen to the full call and audit it.

AUDIT PARAMETERS:
{params}

SOP / CRITICALITY RULES (follow these over your own assumptions):
{sop or 'Not provided'}

For EVERY parameter give result = "Yes", "No" or "NA" (NA only if truly not applicable).
Back each result with a short evidence quote/paraphrase and approximate timestamp (mm:ss).
Return ONLY JSON in this shape:
{{"summary": "2-3 line call summary",
  "customer_sentiment": "Positive/Neutral/Negative",
  "parameters": [{{"parameter": "<exact name>", "result": "Yes|No|NA",
                   "timestamp": "mm:ss", "evidence": "...", "remarks": "coaching feedback"}}]}}"""


def score(form, parameters):
    by = {p["parameter"].strip().lower(): p for p in parameters}
    got = total = 0.0
    fatal_hit = []
    rows = []
    for r in form.itertuples():
        p = by.get(str(r.Parameter).strip().lower(), {})
        res = p.get("result", "NA")
        w = float(r.Weightage)
        if res != "NA":
            total += w
            if res == "Yes":
                got += w
            elif str(r.Fatal).strip().lower() == "yes":
                fatal_hit.append(r.Parameter)
        rows.append({"Parameter": r.Parameter, "Weightage": w, "Fatal": r.Fatal, "Result": res,
                     "Marks": w if res == "Yes" else 0, "Timestamp": p.get("timestamp", ""),
                     "Evidence": p.get("evidence", ""), "Remarks": p.get("remarks", "")})
    pct = 0.0 if fatal_hit else (got / total * 100 if total else 0)
    return pct, fatal_hit, rows


def audit_call(client, uploaded, form, sop):
    suffix = os.path.splitext(uploaded.name)[1]
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        tmp.write(uploaded.getvalue())
    f = client.files.upload(file=tmp.name)
    while f.state and f.state.name == "PROCESSING":
        time.sleep(2)
        f = client.files.get(name=f.name)
    for attempt in range(3):
        try:
            resp = client.models.generate_content(
                model=model, contents=[f, build_prompt(form, sop)],
                config={"response_mime_type": "application/json", "temperature": 0.1})
            return json.loads(resp.text)
        except Exception as e:
            if attempt == 2:
                raise
            time.sleep(20)


if "results" not in st.session_state:
    st.session_state.results = []

if st.button("Run audit", type="primary"):
    if not (api_key and form_file and calls):
        st.error("Please provide API key, audit form and at least one call.")
    else:
        form = pd.read_csv(form_file) if form_file.name.endswith(".csv") else pd.read_excel(form_file)
        form.columns = [c.strip().title() for c in form.columns]
        sop = read_sop(sop_files)
        client = genai.Client(api_key=api_key)
        bar = st.progress(0.0)
        for i, call in enumerate(calls):
            try:
                with st.spinner(f"Auditing {call.name} ({i+1}/{len(calls)})"):
                    out = audit_call(client, call, form, sop)
                    pct, fatal, rows = score(form, out.get("parameters", []))
                st.session_state.results.append({
                    "QA": qa_name, "Call": call.name, "Score %": round(pct, 1),
                    "Fatal": ", ".join(fatal) or "None",
                    "Sentiment": out.get("customer_sentiment", ""),
                    "Summary": out.get("summary", ""), "rows": rows})
            except Exception as e:
                st.warning(f"{call.name} failed: {e}")
            bar.progress((i + 1) / len(calls))
            time.sleep(gap)

res = st.session_state.results
if res:
    st.subheader("Results")
    summary = pd.DataFrame([{k: v for k, v in r.items() if k != "rows"} for r in res])
    st.dataframe(summary)
    for r in res:
        with st.expander(f"{r['Call']}  |  {r['Score %']}%  |  Fatal: {r['Fatal']}"):
            st.write(r["Summary"])
            st.dataframe(pd.DataFrame(r["rows"]))

    buf = io.BytesIO()
    with pd.ExcelWriter(buf, engine="openpyxl") as xw:
        summary.to_excel(xw, sheet_name="Summary", index=False)
        detail = pd.concat([pd.DataFrame(r["rows"]).assign(QA=r["QA"], Call=r["Call"]) for r in res])
        detail.to_excel(xw, sheet_name="Detail", index=False)
    st.download_button("Download Excel report", buf.getvalue(), "audit_report.xlsx")
    if st.button("Clear results"):
        st.session_state.results = []
        st.rerun()
