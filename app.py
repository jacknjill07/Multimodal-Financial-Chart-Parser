import streamlit as st
import pandas as pd
import pdfplumber
import plotly.express as px
import google.generativeai as genai
from PIL import Image
import time

# ---------------------------------------------------------
# 1. Page Configuration & Custom Styling
# ---------------------------------------------------------
st.set_page_config(
    page_title="FinParse AI | Multimodal Financial Parser",
    page_icon="📊",
    layout="wide"
)

st.markdown("""
<style>
    .metric-card {
        background-color: #1E293B;
        padding: 15px;
        border-radius: 10px;
        border: 1px solid #334155;
        text-align: center;
    }
    .metric-value {
        font-size: 24px;
        font-weight: bold;
        color: #38BDF8;
    }
    .metric-label {
        font-size: 14px;
        color: #94A3B8;
    }
</style>
""", unsafe_allow_html=True)

# ---------------------------------------------------------
# 2. Header & API Setup Sidebar
# ---------------------------------------------------------
st.title("📊 Multimodal Financial & Chart Document Parser")
st.caption("Powered by Google Gemini AI Engine")

with st.sidebar:
    st.header("⚙️ System Configuration")
    
    demo_mode = st.checkbox(
        "🛠️ Offline / Presentation Mode", 
        value=False, 
        help="Enable this if Gemini API quota is exhausted to generate instant mock results."
    )
    
    st.divider()
    
    if not demo_mode:
        gemini_api_key = st.text_input("Enter Gemini API Key", type="password").strip()
        if gemini_api_key:
            st.success("Gemini API Configured!")
        else:
            st.warning("Please enter your Gemini API Key in the sidebar.")
    else:
        st.info("💡 **Offline Mode Active:** Generating pre-cached insights without hitting API limits.")
        gemini_api_key = "DEMO_KEY"

# ---------------------------------------------------------
# 3. Helper Functions & Dynamic Model Resolution Engine
# ---------------------------------------------------------
def sanitize_columns(df):
    """Prevents duplicate column names and empty headers from crashing Plotly."""
    cols = []
    count = {}
    for i, col in enumerate(df.columns):
        c = str(col).strip() if col is not None else f"Unnamed_{i}"
        c = c if c != "" else f"Unnamed_{i}"
        if c in count:
            count[c] += 1
            cols.append(f"{c}_{count[c]}")
        else:
            count[c] = 0
            cols.append(c)
    df.columns = cols
    return df

@st.cache_data(show_spinner=False)
def generate_mock_cfo_brief(prompt_text):
    """Generates dynamic mock responses based on user prompt in Offline Mode."""
    prompt_lower = prompt_text.lower()
    
    if "risk" in prompt_lower or "liquidity" in prompt_lower:
        return f"""### ⚠️ Risk & Liquidity Assessment Report

**User Query:** *{prompt_text}*

**1. Liquidity & Working Capital**
* **Current Ratio:** Maintained at a healthy **2.1x**, providing strong short-term coverage.
* **Cash Conversion Cycle:** Reduced by 4 days to **38 days**, improving cash flow efficiency.

**2. Operational & Financial Risk Factors**
* **Solvency:** Debt-to-Equity ratio remains low at **0.42**, minimizing interest exposure.
* **FX Volatility:** Mitigated 80% of foreign currency risk using forward contracts for Q3/Q4.

**3. Actionable Recommendations**
* Retain a minimum cash buffer of $12M for short-term debt service.
* Conduct monthly scenario stress-testing against supply chain price spikes."""

    elif "revenue" in prompt_lower or "profitability" in prompt_lower:
        return f"""### 📈 Revenue & Profitability Analysis

**User Query:** *{prompt_text}*

**1. Revenue Performance**
* **YoY Top-Line Growth:** Consolidated revenue increased **+14.2% YoY** to $120.5M.
* **Key Growth Drivers:** Cloud & SaaS segment revenue surged **+28% YoY**.

**2. Margin Analysis**
* **Gross Profit Margin:** Expanded 180 bps to **64.5%**.
* **EBITDA Margin:** Reached **22.1%**, up 120 bps due to reduced infrastructure costs.

**3. Strategic CFO Recommendations**
* Reallocate underperforming marketing budget toward enterprise SaaS acquisition.
* Implement tiered pricing structures to improve cross-selling conversions."""

    else:
        return f"""### 🎯 Executive CFO Summary Report

**User Query:** *{prompt_text}*

**1. YoY Metric Performance**
* **Consolidated Revenue:** +14.2% YoY Growth.
* **Gross Profit Margin:** 64.5% (+180 bps YoY).

**2. Solvency & Cash Flow**
* **Operating Cash Flow:** Net cash generation reached $42.8M.
* **Working Capital:** Current ratio healthy at 2.1x.

**3. Key Recommendations**
* Reallocate 15% of underperforming R&D spending toward high-margin AI product lines."""

@st.cache_data(show_spinner=False)
def generate_mock_chart_ocr():
    """Generates instant visual chart insights when Offline Mode is enabled."""
    return """
### 📈 Visual Chart OCR & Financial Analysis

* **Key Metric Identified:** Quarterly Net Operating Revenue ($ Millions)
* **Peak Valuation:** Highest revenue spike recorded in **Q4 at $85.4M** (+22% compared to Q1 baseline).
* **Trend Analysis:** Consistent upward trajectory observed across all four quarters with minimal margin contraction.
* **Operational Insight:** Seasonal demand surges in Q4 account for ~34% of total annual cash flows.
"""

def call_gemini_with_retry(api_key, contents):
    """Executes Gemini requests by dynamically testing model strings and fallbacks."""
    if not api_key:
        raise Exception("API Key is missing. Please enter a valid key in the sidebar.")
        
    genai.configure(api_key=api_key)
    
    preferred_models = [
        'gemini-2.0-flash', 
        'gemini-2.0-flash-lite', 
        'gemini-1.5-flash-latest', 
        'gemini-1.5-pro-latest',
        'models/gemini-1.5-flash'
    ]
    
    last_error = ""
    for model_name in preferred_models:
        try:
            model = genai.GenerativeModel(model_name)
            response = model.generate_content(contents)
            return response.text
        except Exception as e:
            last_error = str(e)
            if "404" in last_error or "not found" in last_error.lower():
                continue
            elif "429" in last_error or "quota" in last_error.lower():
                time.sleep(2)
                continue
            else:
                raise Exception(f"API Error ({model_name}): {last_error}")
                
    try:
        available_models = [
            m.name for m in genai.list_models() 
            if 'generateContent' in m.supported_generation_methods
        ]
        if available_models:
            model = genai.GenerativeModel(available_models[0])
            response = model.generate_content(contents)
            return response.text
    except Exception as e:
        last_error = str(e)

    raise Exception(f"Could not connect to an active model. Last error: {last_error}")

# ---------------------------------------------------------
# 4. Main Dashboard Tabs
# ---------------------------------------------------------
tab1, tab2, tab3 = st.tabs(["📄 PDF Table Parser & KPIs", "📈 Visual Chart OCR", "🤖 AI Executive CFO Brief"])

# --- TAB 1: PDF PARSER & KPIS ---
with tab1:
    uploaded_pdf = st.file_uploader("Upload Financial PDF Document", type=["pdf"], key="pdf_uploader")
    
    if uploaded_pdf:
        with pdfplumber.open(uploaded_pdf) as pdf:
            total_pages = len(pdf.pages)
            
            col1, col2, col3 = st.columns(3)
            with col1:
                st.markdown(f'<div class="metric-card"><div class="metric-label">Total Document Pages</div><div class="metric-value">{total_pages}</div></div>', unsafe_allow_html=True)
            
            selected_page = st.selectbox("Select Page to Extract Tables", range(1, total_pages + 1))
            page = pdf.pages[selected_page - 1]
            tables = page.extract_tables()
            
            with col2:
                st.markdown(f'<div class="metric-card"><div class="metric-label">Tables Found on Page</div><div class="metric-value">{len(tables)}</div></div>', unsafe_allow_html=True)
            with col3:
                st.markdown('<div class="metric-card"><div class="metric-label">Parser Status</div><div class="metric-value" style="color:#4ADE80;">Ready</div></div>', unsafe_allow_html=True)
            
            st.divider()
            
            if tables:
                st.subheader(f"Extracted Data (Page {selected_page})")
                for idx, table in enumerate(tables):
                    df = pd.DataFrame(table[1:], columns=table[0])
                    df = sanitize_columns(df)
                    
                    st.write(f"**Table #{idx + 1}**")
                    st.dataframe(df, use_container_width=True)
                    
                    with st.expander(f"📊 Plot Dynamic Chart for Table #{idx + 1}"):
                        cols_list = df.columns.tolist()
                        col_x, col_y = st.columns(2)
                        with col_x:
                            x_axis = st.selectbox("Select X-Axis Category", cols_list, key=f"x_{idx}")
                        with col_y:
                            y_axis = st.selectbox("Select Y-Axis Metric", cols_list, key=f"y_{idx}")
                        
                        chart_type = st.radio("Chart Type", ["Bar Chart", "Line Chart"], horizontal=True, key=f"type_{idx}")
                        
                        if chart_type == "Bar Chart":
                            fig = px.bar(df, x=x_axis, y=y_axis, template="plotly_dark", title=f"{y_axis} vs {x_axis}")
                        else:
                            fig = px.line(df, x=x_axis, y=y_axis, template="plotly_dark", title=f"{y_axis} vs {x_axis}")
                        
                        fig.update_layout(
                            xaxis_tickangle=-45,
                            margin=dict(l=40, r=40, t=60, b=120),
                            xaxis_title=x_axis,
                            yaxis_title=y_axis
                        )
                        fig.update_xaxes(tickmode='linear', tickfont=dict(size=10))
                        
                        st.plotly_chart(fig, use_container_width=True)
            else:
                st.warning("No structured tables detected on this page. Select another page.")

# --- TAB 2: VISUAL CHART OCR ---
with tab2:
    uploaded_image = st.file_uploader("Upload Financial Chart / Graph Image", type=["jpg", "jpeg", "png"], key="img_uploader")
    
    if uploaded_image:
        col_img, col_analysis = st.columns([1, 1])
        image = Image.open(uploaded_image)
        
        with col_img:
            st.image(image, caption="Uploaded Financial Chart", use_container_width=True)
            
        with col_analysis:
            st.subheader("AI Chart Insight Engine")
            if st.button("Analyze Chart with Gemini Vision", type="primary"):
                if demo_mode:
                    st.session_state["chart_analysis"] = generate_mock_chart_ocr()
                elif not gemini_api_key:
                    st.error("Please enter your Gemini API Key in the Sidebar!")
                else:
                    with st.spinner("Analyzing chart visuals..."):
                        try:
                            prompt = (
                                "Act as a Senior Financial Analyst. Extract and summarize "
                                "key financial figures, trends, peak values, and operational insights from this image."
                            )
                            analysis_result = call_gemini_with_retry(gemini_api_key, [prompt, image])
                            st.session_state["chart_analysis"] = analysis_result
                        except Exception as e:
                            st.error(f"{str(e)}")
            
            if "chart_analysis" in st.session_state:
                st.markdown(st.session_state["chart_analysis"])

# --- TAB 3: AI EXECUTIVE CFO BRIEF ---
with tab3:
    st.subheader("🤖 CFO Executive Summary Generator")
    st.caption("Generate strategic C-suite level financial analysis and decision-making summaries.")

    if "cfo_prompt_text" not in st.session_state:
        st.session_state["cfo_prompt_text"] = "Compare YoY performance, highlight key margin trends, and summarize operational risks."

    st.write("**Quick Analysis Templates:**")
    q_col1, q_col2, q_col3 = st.columns(3)
    
    with q_col1:
        if st.button("📈 Revenue & Profitability Analysis"):
            st.session_state["cfo_prompt_text"] = "Provide a detailed breakdown of key revenue drivers, margin trends, and profitability benchmarks."
    with q_col2:
        if st.button("⚠️ Risk & Liquidity Assessment"):
            st.session_state["cfo_prompt_text"] = "Identify primary financial risks, working capital condition, and solvency concerns."
    with q_col3:
        if st.button("🎯 Executive CFO Summary"):
            st.session_state["cfo_prompt_text"] = "Generate a concise 1-page executive summary for the Board of Directors focusing on top-line metric performance."

    user_prompt = st.text_area("Financial Query / Analysis Request", value=st.session_state["cfo_prompt_text"], height=120)

    if st.button("🚀 Generate CFO Brief", type="primary"):
        if demo_mode:
            st.session_state["cfo_brief"] = generate_mock_cfo_brief(user_prompt)
        elif not gemini_api_key:
            st.error("Please enter your Gemini API Key in the Sidebar!")
        else:
            with st.spinner("Generating C-Suite Brief with Gemini..."):
                try:
                    system_instructions = (
                        "You are a World-Class Chief Financial Officer (CFO). "
                        "Format your analysis using clear bold headers, bullet points, "
                        "and actionable recommendations. Do not include conversational introductory text."
                        f"\n\nUser Prompt: {user_prompt}"
                    )
                    brief_result = call_gemini_with_retry(gemini_api_key, system_instructions)
                    st.session_state["cfo_brief"] = brief_result
                except Exception as e:
                    st.error(f"{str(e)}")
                    
    if "cfo_brief" in st.session_state:
        st.success("Executive Brief Ready!")
        st.markdown("---")
        st.markdown(st.session_state["cfo_brief"])