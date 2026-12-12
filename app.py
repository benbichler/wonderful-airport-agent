"""Chat UI for the airport investment agent.

    streamlit run app.py
"""
from __future__ import annotations

import hashlib
import re

import pandas as pd
import streamlit as st

from airport_agent import config, refresh
from airport_agent.agent.loop import Agent
from airport_agent.agent.tools import AirportData
from airport_agent.data import store

st.set_page_config(page_title="Airport Investment Agent", page_icon="✈️", layout="wide")

EXAMPLES = [
    "Which airports in New England are strong candidates for terminal expansion?",
    "Compare LA and Santa Ana airport congestion levels.",
    "What is the percentage of long haul flights out of Anchorage airport?",
    "What is the unmet flight demand in SFO airport and why?",
    "איפה כדאי להשקיע בטקסס?",
]


# Hebrew answers need right-to-left layout; the question box picks its direction from what's typed.
st.markdown("""<style>
.rtl { direction: rtl; text-align: right; }
.rtl table { direction: rtl; }
textarea, [data-testid="stSidebar"] button p { unicode-bidi: plaintext; text-align: start; }
</style>""", unsafe_allow_html=True)


def is_hebrew(text: str) -> bool:
    letters = re.findall(r"[A-Za-z\u0590-\u05FF]", text)
    return bool(letters) and sum("\u0590" <= c <= "\u05FF" for c in letters) / len(letters) > 0.3


def show_text(text: str) -> None:
    if is_hebrew(text):
        # Blank lines around the text keep markdown (tables, lists) working inside the div.
        st.markdown(f'<div class="rtl">\n\n{text}\n\n</div>', unsafe_allow_html=True)
    else:
        st.markdown(text)


@st.cache_resource(show_spinner=False)
def load_data() -> AirportData:
    return AirportData()


def ensure_fresh_data() -> None:
    """Download the data on first run, and again when it's older than REFRESH_AFTER_DAYS."""
    if not refresh.is_stale():
        return
    first_run = store.age_days() is None
    label = "Downloading BTS data for the first time (about 10-15 minutes)..." if first_run \
        else "Monthly data update from BTS..."
    with st.status(label, expanded=True) as status:
        try:
            refresh.refresh()
            load_data.clear()
            status.update(label="Data is up to date", state="complete", expanded=False)
        except Exception as e:
            if first_run:
                status.update(label=f"Download failed: {e}", state="error")
                st.stop()
            # Old data still works, so carry on with it.
            status.update(label=f"Update failed, using existing data: {e}", state="error", expanded=False)


# ---- "How I got this" panel ---------------------------------------------------

SUMMARY_COLUMNS = ["airport", "name", "state", "score", "rank", "passengers_last_12m", "passengers",
                   "departures", "load_factor_pct", "growth_per_year_since_2019_pct", "growth_last_year_pct",
                   "nas_arrival_delay_pct", "nas_cancelled_pct", "weather_disruption_rate_pct", "taxi_out_minutes",
                   "opportunity_score", "opportunity_rank", "notes"]


def airport_rows(rows: list[dict]) -> pd.DataFrame:
    flat = []
    for r in rows:
        row = {k: r.get(k) for k in SUMMARY_COLUMNS if k in r}
        row.update(r.get("components") or {})
        flat.append(row)
    return pd.DataFrame(flat)


def show_result(result: dict) -> None:
    if "error" in result:
        st.warning(result["error"])
        return
    if result.get("headline"):
        st.info(result["headline"])
    if isinstance(result.get("results"), list):
        st.dataframe(airport_rows(result["results"]), hide_index=True, width="stretch")
    if isinstance(result.get("airports"), list):
        st.dataframe(airport_rows(result["airports"]), hide_index=True, width="stretch")
    if result.get("score_breakdown"):
        st.caption("Score breakdown: points each component adds to the score")
        st.dataframe(pd.DataFrame(result["score_breakdown"]), hide_index=True, width="stretch")
    if result.get("routes_with_most_unmet_demand"):
        st.caption("Routes with the most unmet demand")
        st.dataframe(pd.DataFrame(result["routes_with_most_unmet_demand"]), hide_index=True)
    if result.get("top_long_haul_routes"):
        shares = {k: result[k]["share_pct"] for k in ("passenger_flights", "cargo_flights", "all_flights")}
        st.caption("Share of departures by haul length (%)")
        st.dataframe(pd.DataFrame(shares).T, width="stretch")
        st.caption("Busiest long-haul routes")
        st.dataframe(pd.DataFrame(result["top_long_haul_routes"]), hide_index=True)
    context = result.get("context") or []
    if isinstance(context, dict):
        context = [item for items in context.values() for item in items]
    for item in context:
        if isinstance(item, dict):
            links = " ".join(f"[source]({u})" for u in item.get("sources", []))
            st.caption(f"Context: {item.get('fact', '').strip()} {links}")
    with st.popover("Raw tool output"):
        st.json(result)


def show_trace(tool_calls) -> None:
    if not tool_calls:
        return
    with st.expander(f"How I got this ({len(tool_calls)} data lookup{'s' if len(tool_calls) > 1 else ''})"):
        st.caption("Every number in the answer comes from these lookups. The AI only picks them and explains them.")
        for call in tool_calls:
            args = ", ".join(f"{k}={v}" for k, v in call.arguments.items()) or "no arguments"
            st.markdown(f"**{call.name}** ({args}) · {call.ms} ms")
            show_result(call.result)


# ---- page ---------------------------------------------------------------------

if not config.LLM_API_KEY:
    st.error("No API key found. Copy .env.example to .env and set GROQ_API_KEY.")
    st.stop()

ensure_fresh_data()

if "agent" not in st.session_state:
    st.session_state.agent = Agent(load_data())
    st.session_state.messages = []
    st.session_state.last_audio = None

with st.sidebar:
    st.header("✈️ Airport Investment Agent")
    meta = store.meta()
    st.caption(f"BTS data {meta.get('first_month')} to {meta.get('last_month')}, "
               f"updated {str(meta.get('refreshed_at', ''))[:10]}")
    st.caption(f"Model: {config.LLM_MODEL}")

    st.subheader("Try asking")
    for example in EXAMPLES:
        if st.button(example, width="stretch"):
            st.session_state.pending = example

    st.subheader("Ask by voice")
    audio = st.audio_input("Record a question", label_visibility="collapsed")

    st.divider()
    st.caption("Scores are 0-100, built from percentiles against US airports with 500k+ "
               "passengers a year. Each answer also shows where an airport actually ranks.")
    if st.button("New conversation", width="stretch"):
        st.session_state.agent.reset()
        st.session_state.messages = []
        st.rerun()

st.title("Where will airport expansion pay off?")
st.caption("Ask about US airports: rankings, comparisons, congestion, route mix, unmet demand. "
           "English or Hebrew.")

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        show_text(message["content"])
        show_trace(message.get("tool_calls"))

if audio is not None:
    recording = audio.getvalue()
    fingerprint = hashlib.md5(recording).hexdigest()
    if fingerprint != st.session_state.last_audio:  # Streamlit reruns keep the same recording
        st.session_state.last_audio = fingerprint
        try:
            st.session_state.pending = st.session_state.agent.transcribe(recording)
        except Exception as e:
            st.error(f"Couldn't transcribe the recording: {e}")

typed = st.chat_input("Ask a question")
question = typed or st.session_state.pop("pending", None)

if question:
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        show_text(question)
    with st.chat_message("assistant"):
        with st.spinner("Looking at the data..."):
            answer = st.session_state.agent.ask(question)
        show_text(answer.text)
        if answer.provider_error:
            with st.expander("Error details"):
                st.code(answer.provider_error, wrap_lines=True)
        show_trace(answer.tool_calls)
    st.session_state.messages.append({"role": "assistant", "content": answer.text, "tool_calls": answer.tool_calls})
