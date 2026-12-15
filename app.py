import os
import streamlit as st
from dotenv import load_dotenv
from crewai import LLM

from agri_core import run_advisory
import warnings

warnings.filterwarnings("ignore")

# 1. Load API Keys
load_dotenv()

# ==========================================
# 2. STREAMLIT UI SETUP & CUSTOM DESIGNER CSS
# ==========================================
st.set_page_config(page_title="Agentic-Farm AI", page_icon="🌾", layout="wide")

# Injecting Custom CSS for a Modern Agri-Tech SaaS Look
st.markdown("""
<style>
    /* Main Background & Font */
    .stApp {
        background: #ffffff;
    }

    /* Hero Banner Styling */
    .hero-box {
        background: #eef7f0;
        padding: 24px 30px;
        border-radius: 16px;
        border: 1px solid #9cc9a9;
        margin-bottom: 20px;
    }
    .hero-title {
        font-size: 2.2rem;
        font-weight: 800;
        color: #14391f;
        margin: 0;
        letter-spacing: -0.5px;
    }
    .hero-subtitle {
        font-size: 1.05rem;
        color: #2d5a3b;
        margin-top: 6px;
        margin-bottom: 14px;
    }
    .badge {
        display: inline-block;
        padding: 4px 12px;
        margin-right: 8px;
        border-radius: 20px;
        font-size: 0.78rem;
        font-weight: 600;
        background: #ffffff;
        color: #1b5e34;
        border: 1px solid #7fb892;
        margin-bottom: 6px;
    }

    /* Agent Card Styling */
    .agent-card {
        background: #f7faf8;
        border: 1px solid #d5e3d9;
        border-radius: 12px;
        padding: 12px;
        text-align: center;
        transition: transform 0.2s;
    }
    .agent-card:hover {
        border-color: #52b788;
        background: #eaf5ee;
    }
    .agent-icon { font-size: 1.6rem; margin-bottom: 4px; }
    .agent-name { font-weight: 700; font-size: 0.85rem; color: #1f2933; }
    .agent-tool { font-size: 0.72rem; color: #2d6a43; }

    /* Chat Bubble Enhancements */
    [data-testid="stChatMessage"] {
        background-color: #f7faf8;
        border: 1px solid #cfe0d4;
        border-radius: 14px;
        padding: 16px;
        margin-bottom: 12px;
    }

    /* Sidebar Styling */
    [data-testid="stSidebar"] {
        background-color: #f2f7f3;
        border-right: 1px solid #d5e3d9;
    }
</style>
""", unsafe_allow_html=True)

# Render the Hero Banner
st.markdown("""
<div class="hero-box">
    <div class="hero-title">🌾 Agentic-Farm Decision Support System</div>
    <div class="hero-subtitle">Hierarchical Multi-Agent AI for Climate-Smart, Economically Viable & Legally Compliant Farming</div>
    <div>
        <span class="badge">🤖 Coordinator + 5 Specialist Agents</span>
        <span class="badge">⚖️ CIB&amp;RC Legal Gate</span>
        <span class="badge">📚 ICAR Advisory RAG</span>
        <span class="badge">🛰️ Live Weather API</span>
        <span class="badge">📊 Kaggle Soil Analytics</span>
        <span class="badge">🌐 Mandi Price Search</span>
    </div>
</div>
""", unsafe_allow_html=True)

# Visual Architecture Bar (Shows off your 6 agents to the professor!)
with st.expander("🔍 View Active Multi-Agent Architecture (Click to Expand)", expanded=False):
    cols = st.columns(6)
    agents_info = [
        ("🌤️", "Weather", "OpenWeather API (tool)"),
        ("🧪", "Soil", "Kaggle dataset (tool)"),
        ("🩺", "Crop Health", "ICAR RAG (LLM)"),
        ("⚖️", "Regulatory", "CIB&RC legal gate (rules)"),
        ("📈", "Market", "Mandi price search (tool)"),
        ("🧠", "Coordinator", "Routing + synthesis (LLM)")
    ]
    for col, (icon, name, tool_name) in zip(cols, agents_info):
        with col:
            st.markdown(f"""
            <div class="agent-card">
                <div class="agent-icon">{icon}</div>
                <div class="agent-name">{name}</div>
                <div class="agent-tool">{tool_name}</div>
            </div>
            """, unsafe_allow_html=True)

# Initialize ChatGPT-style memory
if "messages" not in st.session_state:
    st.session_state.messages = [
        {
            "role": "assistant",
            "content_en": "Namaste! Welcome to **Agentic-Farm**. Select a sample scenario above or type your farming query below to ask our Coordinator and its 5 specialist agents.",
            "content_hi": "नमस्ते! **एजेंटिक-फार्म** में आपका स्वागत है। ऊपर दिए गए उदाहरणों में से एक चुनें या हमारे समन्वयक और 5 विशेषज्ञ एजेंटों से सलाह लेने के लिए नीचे अपना प्रश्न लिखें।"
        }
    ]


# ==========================================
# 3. SIDEBAR CONTROLS
# ==========================================
with st.sidebar:
    st.markdown("## ⚙️ Control Panel")
    st.caption("Configure the Hybrid Edge-Cloud Routing Engine")

    engine_choice = st.radio(
        "🧠 Select AI Compute Engine:",
        ("Fast & Brief (Groq Cloud API)", "Detailed & Slow (Local Ollama)")
    )

    if engine_choice == "Fast & Brief (Groq Cloud API)":
        st.success("⚡ **Cloud Mode Active**\nModel: Qwen 3.8 (Groq LPU)\nLatency: ~5-10s")
        active_llm = LLM(
            model=os.getenv("GROQ_MODEL", "openai/qwen/qwen3.8-27b"),
            api_key=os.getenv("GROQ_API_KEY"),
            base_url="https://api.groq.com/openai/v1",
            max_tokens=800
        )
    else:
        st.warning("💻 **Edge Mode Active**\nModel: Llama 3.1 8B (Local)\nLatency: ~40-60s (LLM runs offline; weather and market need internet)")
        active_llm = LLM(
            model="ollama/llama3.1",
            base_url="http://localhost:11434"
        )

    st.markdown("---")
    st.markdown("## 🌐 Language Output")
    language_choice = st.radio(
        "Select Advisory Language:",
        ("English", "Hindi (हिंदी)")
    )

    st.markdown("---")
    if st.button("🗑️ Clear Conversation History", use_container_width=True):
        st.session_state.messages = [st.session_state.messages[0]]
        st.rerun()


# ==========================================
# 4. PIPELINE: the same run_advisory() that the evaluation uses (agri_core.py)
# ==========================================
engine = "groq" if engine_choice.startswith("Fast") else "ollama"
# Groq = quick & concise, Ollama = detailed (set inside agri_core.default_detail)


def translate_to_hindi(english_text):
    prompt = f"""Translate the following agricultural report into Hindi.
    Keep the exact same Markdown headers, bullet points and structure. Keep chemical names in English.
    Do not add any extra text.

    Report to translate:
    {english_text}"""
    try:
        return active_llm.call(messages=[{"role": "user", "content": prompt}])
    except Exception as e:
        return f"Translation error: {e}"


def trace_panel(trace):
    """Shows the farmer/extension worker what the system actually did (transparency)."""
    with st.expander("🔎 How this answer was produced", expanded=False):
        st.markdown(f"**Agents consulted:** {', '.join(trace.get('route', [])) or 'none'}")
        tools = trace.get("tools", {})
        if tools:
            st.markdown("**Tool status:** " + ", ".join(f"{k}: {v}" for k, v in tools.items()))
        for g in trace.get("gate", []):
            icon = "✅" if g["status"] == "REGISTERED_VERIFY_LABEL" else "⛔"
            st.markdown(f"{icon} **{g['chemical'].title()}** on {g['crop'] or 'unknown crop'}: `{g['status']}` "
                        f"(CIB&RC lists, banned list 31.07.2026 / MUP 31.03.2026)")
        if trace.get("guard_changes"):
            st.markdown("**Safety guard changes:** " + "; ".join(trace["guard_changes"]))
        st.caption(f"Model: {trace.get('model')} · {trace.get('llm_calls')} LLM calls · "
                   f"{trace.get('latency')} s · code {trace.get('code_version')}")


# ==========================================
# 5. QUICK-START DEMO BUTTONS & CHAT UI
# ==========================================
st.markdown("##### 💡 Quick-Test Scenarios (Click to run a live demo):")
b_col1, b_col2, b_col3 = st.columns(3)
selected_quick_prompt = None
with b_col1:
    if st.button("🌾 Sowing Rice in Panchkula", use_container_width=True):
        selected_quick_prompt = "I am from Panchkula, Haryana. I want to sow rice crop today. My soil test is N=40, P=20, K=30. What should I do?"
with b_col2:
    if st.button("🚫 Banned Pesticide Check (Nashik)", use_container_width=True):
        selected_quick_prompt = "I am farming in Nashik. My Tomato plants have white powdery patches. Soil is N=15, P=45, K=180. A shopkeeper suggested Monocrotophos. Should I spray it?"
with b_col3:
    if st.button("🥔 Potato Late Blight in Pune", use_container_width=True):
        selected_quick_prompt = "I grow Potato near Pune. Leaves have water-soaked brown patches. Soil NPK is N=20, P=30, K=40. Can I spray Mancozeb?"
st.markdown("---")

for msg in st.session_state.messages:
    if msg["role"] == "user":
        with st.chat_message("user", avatar="👨‍🌾"):
            st.markdown(msg["content"])
    else:
        with st.chat_message("assistant", avatar="🌾"):
            if language_choice == "Hindi (हिंदी)":
                if msg.get("content_hi") is None:
                    with st.spinner("🇮🇳 Translating report to Hindi..."):
                        msg["content_hi"] = translate_to_hindi(msg["content_en"])
                st.markdown(msg["content_hi"])
            else:
                st.markdown(msg["content_en"])
            if msg.get("trace"):
                trace_panel(msg["trace"])

chat_bar_input = st.chat_input("Ask your farming question (include location, crop, symptoms, soil NPK or chemical name)...")
farmer_query = selected_quick_prompt if selected_quick_prompt else chat_bar_input

if farmer_query:
    st.session_state.messages.append({"role": "user", "content": farmer_query})
    with st.chat_message("user", avatar="👨‍🌾"):
        st.markdown(farmer_query)
    with st.chat_message("assistant", avatar="🌾"):
        with st.status("🤖 Coordinator is routing your question to the specialist agents...", expanded=False) as status:
            try:
                res = run_advisory(farmer_query, engine=engine, variant="full")
                status.update(label="✅ Advisory ready", state="complete")
            except Exception as e:
                status.update(label="❌ Could not complete the advisory", state="error")
                res = {"answer": f"Sorry, the advisory could not be completed ({type(e).__name__}). "
                                 f"Please try again, or switch engine in the sidebar.", "trace": {}}
        final_en_report = f"### 🏆 Agentic-Farm Advisory\n{res['answer']}\n\n_Decision support only. " \
                          f"Confirm pesticide use with the product label or your local KVK._"
        final_hi_report = None
        if language_choice == "Hindi (हिंदी)":
            with st.spinner("🇮🇳 Translating report to Hindi..."):
                final_hi_report = translate_to_hindi(final_en_report)
            st.markdown(final_hi_report)
        else:
            st.markdown(final_en_report)
        if res.get("trace"):
            trace_panel(res["trace"])
        st.session_state.messages.append({"role": "assistant", "content_en": final_en_report,
                                          "content_hi": final_hi_report, "trace": res.get("trace")})