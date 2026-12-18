# Streamlit interface for comparing financial answers, retrieved evidence and calculation traces.
"""Run from the project root with python -m streamlit run app.py."""
import os
import sys
from pathlib import Path
from time import perf_counter
from html import escape

os.environ.setdefault("USE_TF","0")
sys.path.insert(0,str(Path(__file__).resolve().parent))
import streamlit as st
import pandas as pd
from src.extensions import demo

st.set_page_config(page_title="FinQA · Report explorer",layout="wide")
st.markdown("""
<style>
.block-container {max-width:1360px;padding-top:3.4rem;padding-bottom:4rem}
[data-testid="stSidebar"] {background:rgba(24,130,110,.06)}
[data-testid="stText"] pre {white-space:pre-wrap;overflow-wrap:anywhere}
[data-testid="stSidebar"] h2 {letter-spacing:-.04em}
.kicker {font:700 11px/1.5 monospace;letter-spacing:.13em;color:#117565;margin-bottom:8px}
.question {background:#103438;color:#fafefc;border-radius:16px;padding:24px 28px;margin:6px 0 18px}
.question small {color:#93ded0;font:600 12px monospace;letter-spacing:.08em}
.question h1 {color:white;font-size:1.65rem;line-height:1.32;padding:12px 0 0;letter-spacing:-.02em}
.fact {border-left:3px solid #279480;padding:4px 14px;margin:6px 0 13px;font-size:15px;line-height:1.5}
.fact b {color:#117565;font:600 12px monospace;display:block;margin-bottom:5px}
[data-testid="stMetricValue"] {font-size:1.75rem;overflow-wrap:anywhere}
[data-testid="stBaseButton-primary"] {background:#11695e;border-color:#11695e}
</style>""",unsafe_allow_html=True)


@st.cache_resource
def library():
    return demo.load()


@st.cache_resource
def local_qwen(path):
    return demo.load_qwen(path)


def heading(text):
    st.markdown(f'<div class="kicker">{escape(text)}</div>',unsafe_allow_html=True)


def number(x):
    return "—" if x is None else str(x)


def trace(result):
    execution = result.get("execution")
    if execution is None:
        return
    for step in execution["trace"]:
        values = ", ".join(map(str,step["resolved"]))
        st.code(f'{step["ref"]}   {step["operation"]}({values}) = {step["result"]}',language=None,wrap_lines=True)
    if execution["error"]:
        error = execution["error"]
        st.warning(f"Step {error['step']+1} failed · {error['code'].replace('_',' ')}")
    if execution["answer"]!=result["answer"]:
        st.warning("Local trace differs from the official evaluator. The displayed answer follows official scoring.")


def card(title,source,result,reference,raw=None,direct=False):
    with st.container(border=True):
        st.subheader(title)
        st.caption(source)
        st.metric("Final answer",number(result["answer"]))
        if result["error"]:
            if raw is None:
                st.error(result["error"])
            else:
                st.error("Answer format rejected" if direct else "Program rejected")
                st.caption(str(result["error"]).replace("_"," "))
        else:
            status = "Answer parsed" if direct else "Executed"
            if result["answer"]==reference:
                st.success(status+" · Matches reference")
            else:
                st.warning(status+" · Differs from reference")
        if result.get("program"):
            heading("Generated program")
            st.code(result["program"],language=None,wrap_lines=True)
            heading("Intermediate calculations")
            trace(result)
        elif direct:
            st.caption("Direct mode asks for an answer only. There is no program or execution trace.")
        else:
            st.caption("No validated program was available to execute.")
        if raw is not None:
            with st.expander("Raw model response",expanded=bool(result["error"])):
                st.code(raw or "(empty response)",language=None,wrap_lines=True)


def facts(items):
    for key,text in items:
        st.markdown(f'<div class="fact"><b>{escape(key)}</b>{escape(text)}</div>',unsafe_allow_html=True)


def report_view(row,items):
    keys = {k for k,_ in items}
    for part,start in (("pre_text",0),("table",0),("post_text",len(row["pre_text"]))):
        st.subheader({"pre_text":"Before the table","table":"Financial table","post_text":"After the table"}[part])
        if part=="table":
            labels = [("● " if f"table_{i}" in keys else "")+f"table_{i}" for i in range(len(row[part]))]
            frame = pd.DataFrame(row[part],index=labels)
            frame.columns = [f"Column {i+1}" for i in range(len(frame.columns))]
            st.dataframe(frame,use_container_width=True)
        elif not row[part]:
            st.caption("No text in this section.")
        else:
            for i,text in enumerate(row[part],start):
                key = f"text_{i}"
                if key in keys:
                    facts([(key,text)])
                else:
                    st.text(f"{key}   {text}")


def main():
    try:
        refs,saved,raw = library()
    except (OSError,ValueError,KeyError) as exc:
        st.error(f"Could not verify development artifacts · {exc}")
        st.stop()
    with st.sidebar:
        st.header("FinQA")
        heading("Financial reasoning explorer")
        st.caption("Development split · 883 questions")
        group = st.selectbox("Browse examples",["All questions","Multi-step reasoning","Table operations",
            "Both answers correct","FinQANet execution failure"])
        keys = list(refs)
        if group=="Multi-step reasoning":
            keys = [k for k in keys if len(saved[k]["execution"]["trace"])>1]
        elif group=="Table operations":
            keys = [k for k in keys if "table_" in saved[k]["program"]]
        elif group=="Both answers correct":
            keys = [k for k in keys if demo.finqa(saved[k],refs[k]["table"])["answer"]==
                    refs[k]["qa"]["exe_ans"]==demo.evaluate_one(raw["direct"][k]["raw"],"direct",refs[k]["table"])["answer"]]
        elif group=="FinQANet execution failure":
            keys = [k for k in keys if demo.finqa(saved[k],refs[k]["table"])["error"]]
        key = st.selectbox("Example",keys,index=keys.index(demo.DEFAULT) if demo.DEFAULT in keys else 0,
            format_func=lambda k:k+" · "+refs[k]["qa"]["question"])
        st.caption(f"{len(keys)} examples · Search by ticker, year or question")
        st.divider()
        mode = st.radio("Qwen output",["Direct answer","JSON program"],horizontal=True)
        mode = "direct" if mode=="Direct answer" else "program"
        path = demo.qwen_path()
        choices = ["Replay both","Run FinQANet live"] + (["Run both live"] if path else [])
        action = st.radio("Execution",choices)
        if action=="Replay both":
            st.caption("Re-executes the saved program and validates the recorded Kaggle response.")
        else:
            st.caption("Runs BERT retrieval and generation on CPU. Model loading can take a minute.")
        if not path:
            st.caption("Qwen weights unavailable locally. Kaggle responses are available for every example.")
        run = st.button("Run comparison",type="primary",use_container_width=True)
        if st.button("Clear live results",use_container_width=True):
            st.session_state.pop("live",None)
    row = refs[key]
    question = row["qa"]["question"]
    ref = row["qa"]["exe_ans"]
    st.markdown(f'<div class="question"><small>QUESTION &nbsp; / &nbsp; {escape(key)}</small>'
                f'<h1>{escape(question[:1].upper()+question[1:])}</h1></div>',unsafe_allow_html=True)
    marker = (key,mode,action)
    if st.session_state.get("live",{}).get("marker")!=marker or run:
        st.session_state.pop("live",None)
    if run:
        try:
            start = perf_counter()
            with st.spinner("Running comparison…"):
                fin = saved[key] if action=="Replay both" else demo.live_finqa(row)
                if action=="Run both live":
                    response = demo.live_qwen(local_qwen(path),fin,mode)
                else:
                    response = raw[mode][key]["raw"]
                st.session_state.live = dict(marker=marker,fin=fin,response=response,duration=perf_counter()-start)
        except Exception as exc:
            st.error(f"Run failed · {exc}. Select Replay both to inspect the saved results.")
    current = st.session_state.get("live")
    fin = current["fin"] if current else saved[key]
    response = current["response"] if current else raw[mode][key]["raw"]
    if current:
        st.caption(f"Completed in {current['duration']:.2f} s · Includes loading or replay, excludes scoring")
    elif action!="Replay both":
        st.info("Showing saved results. Select Run comparison to start live inference.")
    live = bool(current and action!="Replay both")
    live_chat = bool(current and action=="Run both live")
    different = not live_chat and list(map(list,fin["facts"]))!=saved[key]["facts"]
    compare,source = st.tabs(["Model comparison","Full report"])
    with compare:
        heading("01   /   Retrieved supporting facts")
        if different:
            st.warning("Live retrieval differs from the saved Qwen input. Both sets are shown separately.")
            st.write("FinQANet")
        facts(fin["facts"])
        if different:
            st.write("Qwen")
            facts(saved[key]["facts"])
        else:
            st.caption("Both models received these BERT-selected facts in report order.")
        with st.expander("Inspect BERT ranking"):
            for rank,(name,text) in enumerate(fin["ranking"],1):
                st.text(f"{rank} · {name}   {text}")
        st.divider()
        heading("02   /   Predictions and reasoning")
        st.metric("Reference answer · evaluation only",number(ref))
        a,b = demo.comparison(row,fin,mode,response)
        left,right = st.columns(2)
        with left:
            card("FinQANet","BERT + LSTM · "+("Live CPU" if live else "Saved program · Re-executed"),a,ref)
        with right:
            card("Qwen2.5 · 1.5B",("Live CPU" if live_chat else "Kaggle replay")+" · "+mode,b,ref,response,mode=="direct")
        with st.expander("Reference program and scoring"):
            st.code(row["qa"]["program"],language=None,wrap_lines=True)
            st.caption("Reference data is for evaluation only. FinQA compares final answers after rounding to five decimals. Ratios use fractional units. The trace uses the local executor and the answer uses the official evaluator.")
    with source:
        st.caption("Highlighted text and rows marked ● are selected FinQANet facts. The first row contains the original column headings.")
        report_view(row,fin["facts"])


if __name__=="__main__":
    main()

