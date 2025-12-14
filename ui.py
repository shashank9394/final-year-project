import streamlit as st
import pandas as pd
import base64
import io
import matplotlib.pyplot as plt


def setup_pg():
    """Setup page - apply custom CSS styling"""
    apply_custom_css()
    st.markdown("""
    <style>
        document.addEventListener("DOMContentLoaded", function() {
            // Try to load the logo, if it fails, show fallback text
            var logoImg = document.querySelector('.logo-image');
            if (logoImg) {
                logoImg.onerror = function() {
                    var logoContainer = document.querySelector('.logo-container');
                    if (logoContainer) {
                        logoContainer.innerHTML = '<div style="font-size:40px;">🤖</div>';
                    }
                };
            }
        });
    </style>
    """, unsafe_allow_html=True)


def display_header():
    """Display the app header with logo and title"""
    try:
        with open("logo.png", "rb") as image_file:
            logo_base64 = base64.b64encode(image_file.read()).decode()
            logo_html = f'<img src="data:image/png;base64,{logo_base64}" alt="RecruiTech AI Logo" class="logo-image" style="max-height:100px;">'
    except Exception:
        logo_html = '<div style="font-size: 50px; text-align: center;">🤖</div>'

    st.markdown(f"""
<div class="main-header">
    <div class="header-container">
        <div class="logo-container" style="text-align: center; margin-bottom: 20px;">
            {logo_html}
        </div>
        <div class="title-container" style="text-align: center;">
            <h1>RecruiTech AI</h1>
            <p>Smart Resume Analysis & Interview Preparation System</p>
        </div>
    </div>
</div>
""", unsafe_allow_html=True)


def apply_custom_css(accent_color="#d32f2f"):
    """Apply custom CSS styling"""
    st.markdown(f"""
        <style>
            .main {{
                background-color: #000000 !important;
                color: white !important;
            }}
             
            .stTabs [aria-selected="true"] {{
                background-color: #000000 !important;
                border-bottom: 3px solid {accent_color} !important;
                color: {accent_color} !important;
            }}

            .stButton>button:hover {{
                filter: brightness(85%);
            }}

            div.stAlert {{
                background-color: #4a0000 !important;
                color: white !important;
            }}

            .stTextInput input, .stTextArea textarea, .stSelectbox div {{
                background-color: #222222 !important;
                color: white !important;
            }}

            hr {{
                border: none;
                height: 2px;
                background-image: linear-gradient(to right, black 50%, {accent_color} 50%);
            }}

            .stMarkdown, .stMarkdown p {{
                color: white !important;
            }}

            .skill-tag {{
                display: inline-block;
                background-color: {accent_color};
                color: white;
                padding: 5px 12px;
                border-radius: 15px;
                margin: 5px;
                font-weight: bold;
            }}

            .skill-tag.missing {{
                background-color: #444;
            }}

            .strengths-improvements {{
                display: flex;
                gap: 20px;
            }}

            .strengths, .improvements > div {{
                flex: 1;
            }}

            .card {{
                background-color: #111111;
                border-radius: 10px;
                padding: 20px;
                margin-bottom: 20px;
                border-left: 4px solid {accent_color};
            }}

            .improvement-item {{
                background-color: #222222;
                padding: 15px;
                margin: 10px 0;
                border-radius: 5px;
            }}

            .comparison-container {{
                display: flex;
                gap: 20px;
                margin-top: 15px;
            }}

            .comparison-box {{
                flex: 1;
                background-color: #333333;
                padding: 15px;
                border-radius: 5px;
            }}

            .weakness-detail {{
                background-color: #330000;
                padding: 10px 15px;
                margin: 5px 0;
                border-radius: 5px;
                border-left: 3px solid #66ff66;
            }}

            .example-detail {{
                background-color: #000033;
                padding: 10px 15px;
                margin: 5px 0;
                border-radius: 5px;
                border-left: 3px solid #6666ff;
            }}

            .download-btn {{
                display: inline-block;
                background-color: {accent_color};
                color: white;
                padding: 8px 16px;
                border-radius: 5px;
                text-decoration: none;
                margin: 10px 0;
                text-align: center;
            }}

            .download-btn:hover {{
                filter: brightness(85%);
            }}

            .pie-chart-container {{
                padding: 10px;
                background-color: #111111;
                border-radius: 10px;
                margin-bottom: 15px;
            }}

            .model-badge {{
                display: inline-block;
                background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
                color: white;
                padding: 5px 15px;
                border-radius: 20px;
                font-size: 0.85rem;
                font-weight: bold;
                margin-left: 10px;
            }}
        </style>
    """, unsafe_allow_html=True)


def setup_sidebar():
    """Setup sidebar with configuration options"""
    with st.sidebar:
        st.header("⚙️ Configurations")

        # Model Selection
        st.subheader("🤖 AI Model Selection")
        model_type = st.selectbox(
            "Choose AI Model:",
            options=["Groq", "Gemini", "OpenAI"],
            index=0,  # Default to Groq
            help="Select the AI model to power resume analysis"
        )
        
        # Display model info
        model_info = {
            "Groq": "⚡ Groq - Lightning fast inference",
            "Gemini": "🔷 Google Gemini - Powerful analysis",
            "OpenAI": "🟢 OpenAI GPT - Advanced reasoning"
        }
        st.info(model_info[model_type])

        st.markdown("---")
        st.subheader("🔑 API Keys")
        
        # Show appropriate API key input based on selected model
        groq_key = ""
        gemini_key = ""
        openai_key = ""
        
        if model_type == "Groq":
            groq_key = st.text_input(
                "Groq API Key", 
                type="password",
                help="Get your API key from https://console.groq.com/keys"
            )
        elif model_type == "Gemini":
            gemini_key = st.text_input(
                "Google Gemini API Key", 
                type="password", 
                help="Get your API key from https://makersuite.google.com/app/apikey"
            )
        elif model_type == "OpenAI":
            openai_key = st.text_input(
                "OpenAI API Key", 
                type="password",
                help="Get your API key from https://platform.openai.com/api-keys"
            )

        st.markdown("---")

        st.subheader("🎨 Theme")
        theme_color = st.color_picker("Accent Color", value="#d32f2f")
        st.markdown(f"""
            <style>
                .stButton button, .main-header, .stTabs [aria-selected="true"] {{
                    background-color: {theme_color} !important;
                    border-color: {theme_color} !important;
                }}
            </style>
        """, unsafe_allow_html=True)
        
        st.markdown("---")

        st.markdown(f"""
            <div style="text-align: center; margin-top: 20px;">
                <p>RecruiTech AI Recruitment Agent</p>
                <p style="font-size: 0.8rem; color: #666;">Version 2.1.0 - Multi-Model Support</p>
                <span class="model-badge">Powered by {model_type}</span>
            </div>
        """, unsafe_allow_html=True)
        
    return {
        "model_type": model_type.lower(),
        "groq_api_key": groq_key,
        "gemini_api_key": gemini_key,
        "openai_api_key": openai_key,
        "theme_color": theme_color  
    }


def role_selection_section(role_requirements):
    """Display role selection section"""
    st.markdown('<div class="card">', unsafe_allow_html=True)

    col1, col2 = st.columns([2, 1])

    with col1:
        role = st.selectbox("Select the role you are applying for:", list(role_requirements.keys()))

    with col2:
        upload_jd = st.checkbox("Upload custom job description instead")

    custom_jd = None
    if upload_jd:
        custom_jd = st.file_uploader("Upload Job Description (PDF or TXT)", type=["pdf", "txt"])
        if custom_jd:
            st.success("✅ Custom Job Description uploaded successfully!")

    if not upload_jd:
        st.info(f"📋 Required skills: {', '.join(role_requirements[role])}")
        st.markdown(f"<p>🎯 Cutoff Score for selection: <b>75/100</b></p>", unsafe_allow_html=True)

    st.markdown('</div>', unsafe_allow_html=True)

    return role, custom_jd


def resume_upload_section():
    """Display resume upload section"""
    st.markdown("""
        <div class="card">
            <h3>📄 Upload Your Resume</h3>
            <p>Supported formats: PDF, TXT</p>
        </div>
    """, unsafe_allow_html=True) 

    uploaded_resume = st.file_uploader("Choose your resume file", type=["pdf", "txt"], label_visibility="collapsed")

    return uploaded_resume


def create_score_pie_chart(score):
    """Create a pie chart showing the score visualization"""   
    fig, ax = plt.subplots(figsize=(4, 4), facecolor='#111111')

    # Data
    sizes = [score, 100 - score]
    labels = ['', '']
    colors = ['#d32f2f', '#333333']
    explode = (0.05, 0)

    # Plot
    wedges, texts = ax.pie(
        sizes,
        labels=labels,
        colors=colors,
        explode=explode,
        startangle=90,
        wedgeprops={'width': 0.5, 'edgecolor': 'black', 'linewidth': 1}
    )   

    centre_circle = plt.Circle((0, 0), 0.25, fc='#111111')                     
    ax.add_artist(centre_circle)

    ax.set_aspect('equal')

    ax.text(0, 0, f"{score}%", ha='center', va='center', fontsize=24, color='white', fontweight='bold')

    status = "PASS" if score >= 75 else "FAIL"
    status_color = "#4CAF50" if score >= 75 else "#d32f2f"
    ax.text(0, -0.15, status, ha='center', va='center', fontsize=14, color=status_color, fontweight='bold')

    ax.set_facecolor('#111111') 

    return fig


def display_analysis_results(analysis_result):
    """Display the analysis results"""
    if not analysis_result:
        return
    
    overall_score = analysis_result.get('overall_score', 0)
    selected = analysis_result.get('selected', False)
    skill_scores = analysis_result.get('skill_scores', {})
    detailed_weaknesses = analysis_result.get('detailed_weaknesses', [])
    strengths = analysis_result.get('strengths', [])
    missing_skills = analysis_result.get('missing_skills', [])
    
    st.markdown('<div class="card">', unsafe_allow_html=True)

    # Display current model being used
    if 'current_model_type' in st.session_state:
        model_name = st.session_state.current_model_type.capitalize()
        st.markdown(
            f'<div style="text-align: right; font-size: 0.8rem; color: #888; margin-bottom: 10px;">Analysis by <span class="model-badge">{model_name}</span></div>',
            unsafe_allow_html=True
        )

    col1, col2 = st.columns([1, 2])

    with col1:
        st.metric("Overall Score", f"{overall_score}/100")
        fig = create_score_pie_chart(overall_score)
        st.pyplot(fig)

    with col2:
        if selected:
            st.markdown("<h2 style='color: #4CAF50;'>🎉 Congratulations! You have been selected for the next round.</h2>", unsafe_allow_html=True)    
        else:
            st.markdown("<h2 style='color: #d32f2f;'>❌ Unfortunately, you have not been selected for the next round.</h2>", unsafe_allow_html=True)
        st.write(analysis_result.get('reasoning', ''))

    st.markdown('<hr>', unsafe_allow_html=True)

    st.markdown('<div class="strengths-improvements">', unsafe_allow_html=True)            

    # Strengths 
    st.markdown('<div>', unsafe_allow_html=True)
    st.subheader("💪 Strengths")
    strengths = analysis_result.get('strengths', [])
    if strengths:
        for skill in strengths:
            st.markdown(f'<div class="skill-tag">{skill} ({skill_scores.get(skill, "N/A")}/10)</div>', unsafe_allow_html=True)
    else:
        st.write("No strengths identified.")
    st.markdown('</div>', unsafe_allow_html=True)

    # Weaknesses
    st.markdown('<div>', unsafe_allow_html=True)
    st.subheader("📈 Areas for Improvement")
    missing_skills = analysis_result.get('missing_skills', [])
    if missing_skills:
        for skill in missing_skills:
            st.markdown(f'<div class="skill-tag missing">{skill} ({skill_scores.get(skill, "N/A")}/10)</div>', unsafe_allow_html=True)
    else:
        st.write("No areas for improvement identified.")
    st.markdown('</div>', unsafe_allow_html=True)

    st.markdown('</div>', unsafe_allow_html=True)

    # Detailed Weaknesses
    if detailed_weaknesses:
        st.markdown('<hr>', unsafe_allow_html=True)
        st.subheader("🔍 Detailed Weaknesses & Examples")

        for weakness in detailed_weaknesses:
            skill_name = weakness.get('skill', '')
            score = weakness.get('score', '0')

            with st.expander(f"📌 {skill_name} (Score: {score}/10)"):
                detail = weakness.get('detail', 'No specific details provided.')
                if detail.startswith('```json') or '{' in detail:
                    detail = "The resume lacks examples of this skill."

                st.markdown(f'<div class="weakness-detail"><strong>Issue:</strong> {detail}</div>', unsafe_allow_html=True)
                    
                if 'suggestions' in weakness and weakness['suggestions']:
                    st.markdown("<strong>💡 How to Improve:</strong>", unsafe_allow_html=True) 

                    for i, suggestion in enumerate(weakness['suggestions']):
                        st.markdown(f'<div class="improvement-item">{i+1}. {suggestion}</div>', unsafe_allow_html=True)

                if 'example' in weakness and weakness['example']:
                    st.markdown("<strong>✨ Example additions:</strong>", unsafe_allow_html=True)       
                    st.markdown(f'<div class="example-detail">{weakness["example"]}</div>', unsafe_allow_html=True)

    st.markdown("---")
    col1, col2, col3 = st.columns([1, 2, 1])
    with col2:
        report_content = f"""# Resume Analysis Report

## Overall Score: {overall_score}/100   

Status: {"Selected" if selected else "Not Selected"}

## Analysis Reasoning
{analysis_result.get('reasoning', 'No Reasoning Provided.')}

## Strengths
{", ".join(strengths if strengths else ["None identified."])}

## Areas for Improvement
{", ".join(missing_skills if missing_skills else ["None identified."])}

## Detailed Weaknesses & Examples
"""
        for weakness in detailed_weaknesses:
            skill_name = weakness.get('skill', '')
            score = weakness.get('score', '0')
            detail = weakness.get('detail', 'No specific details provided.')

            if detail.startswith('```json') or '{' in detail:
                detail = "The resume lacks examples of this skill."

            report_content += f"\n### {skill_name} (Score: {score}/10)\n"
            report_content += f"**Issue:** {detail}\n"

            if 'suggestions' in weakness and weakness['suggestions']:
                report_content += "**How to Improve:**\n"
                for i, suggestion in enumerate(weakness['suggestions']):
                    report_content += f"- {suggestion}\n"

            if 'example' in weakness and weakness['example']:
                report_content += f"**Example additions:** {weakness['example']}\n"        

        report_content += "\n---\nAnalysis provided by RecruiTech AI Recruitment Agent."        

        report_b64 = base64.b64encode(report_content.encode()).decode()
        href = f'<a class="download-btn" href="data:text/plain;base64,{report_b64}" download="resume_analysis_report.txt">📥 Download Analysis Report</a>'
        st.markdown(href, unsafe_allow_html=True)

    st.markdown('</div>', unsafe_allow_html=True)


def resume_qa_section(has_resume, ask_question_func=None):
    """Display resume Q&A section"""
    if not has_resume: 
        st.warning("⚠️ Please upload a resume to enable the Q&A section.")
        return

    st.markdown('<div class="card">', unsafe_allow_html=True)       

    st.subheader("💬 Ask Questions about Your Resume")
    user_question = st.text_input("Enter your question here:", placeholder="What are the candidate's key strengths?")

    if user_question and ask_question_func:
        with st.spinner("🤔 Fetching answer..."):
            response = ask_question_func(user_question)

            st.markdown('<div style="background-color: #111122; padding: 15px; border-radius: 5px; border-left: 5px solid #d32f2f">', unsafe_allow_html=True)

            st.write(response)
            st.markdown('</div>', unsafe_allow_html=True)

    with st.expander("💡 Example Questions"):
        example_questions = [  
            "What are the candidate's key strengths?",
            "Which areas does the candidate need to improve?",
            "Does the candidate have experience with project management?",
            "What technical skills does the candidate possess?",
            "How well does the candidate's experience align with the job requirements?"
        ]

        for question in example_questions:
            if st.button(question, key=f"q_{question}"):
                st.session_state.current_question = question
                st.rerun()

    st.markdown('</div>', unsafe_allow_html=True)


def interview_questions_section(has_resume, generate_questions_func=None):
    """Display interview questions generation section"""
    if not has_resume:
        st.warning("⚠️ Please upload a resume to enable the Interview Question Generation section.")
        return

    st.markdown('<div class="card">', unsafe_allow_html=True)           

    col1, col2 = st.columns(2)

    with col1:
        question_type = st.multiselect(
            "Select Interview Question Types:",
            options=["Basic", "Technical", "Situational", "HR"],
            default=["Basic", "Technical"]
        )
    with col2:
        difficulty_level = st.select_slider(
            "Question Difficulty Level:",
            options=["Easy", "Medium", "Hard"],
        )    

    num_questions = st.slider(
        "Number of Questions:", 3, 20, 5)

    if st.button("🎯 Generate Interview Questions"):
        if generate_questions_func:
            with st.spinner("⚙️ Generating interview questions..."):
                questions = generate_questions_func(
                    question_type, difficulty_level, num_questions
                )

                download_content = f"# Interview Questions\n\n"   
                download_content += f"Difficulty: {difficulty_level}\n"
                download_content += f"Types: {', '.join(question_type)}\n\n"

                for i, (q_type, question) in enumerate(questions):
                    with st.expander(f"❓ {q_type}: {question[:50]}..."):
                        st.write(question)

                        if q_type == "Coding":
                            st.code("# Write your code here\n", language='python')

                    download_content += f"## {i+1}. {q_type}: {question}\n\n"

                    if q_type == "Coding":
                        download_content += "\n```python\n# Write your code here\n```\n\n"

                download_content += "\n---\nGenerated by RecruiTech AI Recruitment Agent."        

                if questions:
                    st.markdown("---")
                    question_bytes = download_content.encode()
                    b64 = base64.b64encode(question_bytes).decode()
                    href = f'<a class="download-btn" href="data:text/markdown;base64,{b64}" download="interview_questions.md">📥 Download Interview Questions</a>'
                    st.markdown(href, unsafe_allow_html=True)

    st.markdown('</div>', unsafe_allow_html=True)


def resume_improvement_section(has_resume, improve_resume_func=None):    
    """Display resume improvement suggestions section"""
    if not has_resume:
        st.warning("⚠️ Please upload a resume to enable the Resume Improvement section.")
        return
    
    st.markdown('<div class="card">', unsafe_allow_html=True)

    improvement_areas = st.multiselect(
        "Select Areas to Improve:",
        ["Skills Highlighting", "Experience", "Content", "Education", "Certifications", "Projects"],
        default=["Skills Highlighting", "Content", "Experience"]
    )

    target_role = st.text_input("Target role (optional):", placeholder="e.g., Senior Data Scientist at Google")

    if st.button("🚀 Generate Resume Improvements"):
        if improve_resume_func:
            with st.spinner("⚙️ Generating resume improvement suggestions..."):
                improvements = improve_resume_func(improvement_areas, target_role)

                download_content = f"# Resume Improvement Suggestions\n\nTarget Role: {target_role if target_role else 'N/A'}\n\n"

                for area, suggestion_data in improvements.items():
                    with st.expander(f"✨ Improvements for {area}", expanded=True):
                        st.markdown(f"<p>{suggestion_data.get('description', '')}</p>", unsafe_allow_html=True)

                        st.subheader("📋 Specific Suggestions")
                        for i, suggestion in enumerate(suggestion_data.get('specific', [])):
                            st.markdown(f"<div class='improvement-item'><strong>{i+1}.</strong> {suggestion}</div>", unsafe_allow_html=True)

                        if "before_after" in suggestion_data:
                            st.markdown('<div class="comparison-container">', unsafe_allow_html=True)

                            st.markdown('<div class="comparison-box">', unsafe_allow_html=True)
                            st.markdown("<strong>📝 Before:</strong>", unsafe_allow_html=True)
                            st.markdown(f"<pre>{suggestion_data['before_after']['before']}</pre>", unsafe_allow_html=True)
                            st.markdown('</div>', unsafe_allow_html=True)

                            st.markdown('<div class="comparison-box">', unsafe_allow_html=True)
                            st.markdown("<strong>✅ After:</strong>", unsafe_allow_html=True)
                            st.markdown(f"<pre>{suggestion_data['before_after']['after']}</pre>", unsafe_allow_html=True)
                            st.markdown('</div>', unsafe_allow_html=True)

                            st.markdown('</div>', unsafe_allow_html=True)

                    download_content += f"## Improvements for {area}\n\n"
                    download_content += f"{suggestion_data.get('description', '')}\n\n"
                    download_content += "### Specific Suggestions\n"
                    for i, suggestion in enumerate(suggestion_data.get('specific', [])):
                        download_content += f"{i+1}. {suggestion}\n\n"  
                    download_content += "\n"

                    if "before_after" in suggestion_data:
                        download_content += "#### Before:\n"
                        download_content += f"```\n{suggestion_data['before_after']['before']}\n```\n\n"
                        download_content += "#### After:\n"
                        download_content += f"```\n{suggestion_data['before_after']['after']}\n```\n\n"           

                download_content += "\n---\nGenerated by RecruiTech AI Recruitment Agent."        

                st.markdown('---')

                report_bytes = download_content.encode()
                b64 = base64.b64encode(report_bytes).decode()
                href = f'<a class="download-btn" href="data:text/markdown;base64,{b64}" download="resume_improvement_suggestions.md">📥 Download Improvement Suggestions</a>'
                st.markdown(href, unsafe_allow_html=True)

    st.markdown('</div>', unsafe_allow_html=True)


def improved_resume_section(has_resume, get_improved_resume_func=None):
    """Display improved resume generation section"""
    if not has_resume:
        st.warning("⚠️ Please upload and analyze a resume first.")
        return

    st.markdown('<div class="card">', unsafe_allow_html=True)           

    target_role = st.text_input("🎯 Target Role (optional):", placeholder="e.g., Senior Data Scientist at Google")

    highlight_skills = st.text_area("📋 Paste your JD to get updated Resume", placeholder="Paste the full job description here or list skills like: Python, Machine Learning, Data Analysis")

    if st.button("✨ Generate Improved Resume"):
        if get_improved_resume_func:
            with st.spinner("⚙️ Generating improved resume..."):
                improved_resume = get_improved_resume_func(target_role, highlight_skills)

                st.subheader("📄 Improved Resume Content")
                st.text_area("Improved Resume", value=improved_resume, height=400, disabled=True)

                col1, col2 = st.columns(2)

                with col1:
                    resume_bytes = improved_resume.encode()
                    b64 = base64.b64encode(resume_bytes).decode()
                    href = f'<a class="download-btn" href="data:text/plain;base64,{b64}" download="improved_resume.txt">📥 Download as Text</a>'
                    st.markdown(href, unsafe_allow_html=True)
                with col2:
                    md_content = f"""# {target_role if target_role else 'Professional'} Resume

{improved_resume}          

---
Generated by RecruiTech AI Recruitment Agent.
                    """
                    md_bytes = md_content.encode()
                    b64 = base64.b64encode(md_bytes).decode()
                    href = f'<a class="download-btn" href="data:text/markdown;base64,{b64}" download="improved_resume.md">📥 Download as Markdown</a>'
                    st.markdown(href, unsafe_allow_html=True)

    st.markdown('</div>', unsafe_allow_html=True)


def create_tabs():
    """Create the main tabs for the app"""
    return st.tabs([
        "📊 Resume Analysis",
        "💬 Resume Q&A",
        "❓ Interview Questions",
        "💡 Resume Improvement",
        "✨ Improved Resume"
    ])