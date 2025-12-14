import streamlit as st

st.set_page_config(
    page_title="RecruiTech AI",
    page_icon="🤖",
    layout="wide",
)

import ui
from agents import ResumeAnalysisAgent
import atexit


# Role requirements dictionary
ROLE_REQUIREMENTS = {
    "AI/ML Engineer": [
        "Python", 
        "PyTorch", 
        "TensorFlow", 
        "Machine Learning", 
        "Deep Learning",
        "MLOps", 
        "Scikit-Learn", 
        "NLP", 
        "Computer Vision", 
        "Reinforcement Learning",
        "Hugging Face", 
        "Data Engineering", 
        "Feature Engineering", 
        "AutoML"
    ],
    "Frontend Engineer": [
        "React", 
        "Vue", 
        "Angular", 
        "HTML5", 
        "CSS3", 
        "JavaScript", 
        "TypeScript",
        "Next.js", 
        "Svelte", 
        "Bootstrap", 
        "Tailwind CSS", 
        "GraphQL", 
        "Redux",
        "WebAssembly", 
        "Three.js", 
        "Performance Optimization"
    ],
    "Backend Engineer": [
        "Python", 
        "Java", 
        "Node.js", 
        "REST APIs", 
        "Cloud services", 
        "Kubernetes",
        "Docker", 
        "GraphQL", 
        "Microservices", 
        "gRPC", 
        "Spring Boot", 
        "Flask",
        "FastAPI", 
        "SQL & NoSQL Databases", 
        "Redis", 
        "RabbitMQ", 
        "CI/CD"
    ],
    "Data Engineer": [
        "Python", 
        "SQL", 
        "Apache Spark", 
        "Hadoop", 
        "Kafka", 
        "ETL Pipelines",
        "Airflow", 
        "BigQuery", 
        "Redshift", 
        "Data Warehousing", 
        "Snowflake",
        "Azure Data Factory", 
        "GCP", 
        "AWS Glue", 
        "DBT"
    ],
    "Full Stack Developer": [
        "JavaScript", 
        "TypeScript", 
        "React", 
        "Node.js", 
        "Express", 
        "MongoDB",
        "SQL", 
        "HTML5", 
        "CSS3", 
        "RESTful APIs", 
        "Git", 
        "CI/CD", 
        "Cloud Services",
        "Responsive Design", 
        "Authentication & Authorization"
    ],
    "Product Manager": [
        "Product Strategy", 
        "User Research", 
        "Agile Methodologies", 
        "Roadmapping",
        "Market Analysis", 
        "Stakeholder Management", 
        "Data Analysis", 
        "User Stories",
        "Product Lifecycle", 
        "A/B Testing", 
        "KPI Definition", 
        "Prioritization",
        "Competitive Analysis", 
        "Customer Journey Mapping"
    ],
    "Data Scientist": [
        "Python", 
        "R", 
        "SQL", 
        "Machine Learning", 
        "Statistics", 
        "Data Visualization",
        "Pandas", 
        "NumPy", 
        "Scikit-learn", 
        "Jupyter", 
        "Hypothesis Testing",
        "Experimental Design", 
        "Feature Engineering", 
        "Model Evaluation"
    ],
}


if 'resume_agent' not in st.session_state:
    st.session_state.resume_agent = None

if 'resume_analyzed' not in st.session_state:
    st.session_state.resume_analyzed = False

if 'analysis_results' not in st.session_state:
    st.session_state.analysis_results = None


def setup_agent(config):
    """Set up the resume analysis agent with the provided configuration"""
    model_type = config["model_type"]
    
    # Check for appropriate API key based on model type
    if model_type == "groq" and not config["groq_api_key"]:
        st.error("⚠️ Please enter your Groq API Key in the sidebar.")
        return None
    elif model_type == "gemini" and not config["gemini_api_key"]:
        st.error("⚠️ Please enter your Google Gemini API Key in the sidebar.")
        return None
    elif model_type == "openai" and not config["openai_api_key"]:
        st.error("⚠️ Please enter your OpenAI API Key in the sidebar.")
        return None
    
    # Get the appropriate API key
    api_key = None
    if model_type == "groq":
        api_key = config["groq_api_key"]
    elif model_type == "gemini":
        api_key = config["gemini_api_key"]
    elif model_type == "openai":
        api_key = config["openai_api_key"]
    
    # Initialize or update the agent
    if st.session_state.resume_agent is None or st.session_state.get('current_model_type') != model_type:
        st.session_state.resume_agent = ResumeAnalysisAgent(
            api_key=api_key, 
            model_type=model_type
        )
        st.session_state.current_model_type = model_type
    else:
        # Update the existing agent's API key
        st.session_state.resume_agent.api_key = api_key

    return st.session_state.resume_agent


def analyze_resume(agent, resume_file, role, custom_jd):
    """Analyze the resume with the agent"""
    if not resume_file:
        st.error("⚠️ Please upload a resume.")
        return None

    try:
        with st.spinner("🔍 Analyzing resume... This may take a minute."):
            if custom_jd:
                result = agent.analyze_resume(resume_file, custom_jd=custom_jd)
            else:
                result = agent.analyze_resume(
                    resume_file, 
                    role_requirements=ROLE_REQUIREMENTS[role]
                )
        
        st.session_state.resume_analyzed = True
        st.session_state.analysis_results = result
        st.success("✅ Resume analyzed successfully!")
        return result
    except Exception as e:
        st.error(f"❌ An error occurred during analysis: {e}")
        return None


def ask_question(agent, question):
    """Ask a question about the resume"""
    try:
        with st.spinner(f"Asking agent: {question}"):
            response = agent.ask_question(question)
            return response
    except Exception as e:
        return f"Error: {e}"


def generate_interview_questions(agent, question_types, difficulty, num_questions):
    """Generate interview questions based on the resume"""     
    try:
        with st.spinner("Generating interview questions..."):
            questions = agent.generate_interview_questions(question_types, difficulty, num_questions)
            return questions
    except Exception as e:
        st.error(f"❌ Error generating questions: {e}")
        return []


def improve_resume(agent, improvement_areas, target_role):
    """Generate resume improvement suggestions"""  
    try:
        with st.spinner("Analyzing and generating improvements..."):
           return agent.improve_resume(improvement_areas, target_role)
    except Exception as e:
        st.error(f"❌ Error generating improvements: {e}")
        return {}


def get_improved_resume(agent, target_role, highlight_skills):
    """Get an improved version of the resume"""
    try:
        with st.spinner("Creating improved resume..."):
            return agent.get_improved_resume(target_role, highlight_skills)
    except Exception as e:
        st.error(f"⚠️ Error creating improved resume: {e}")
        return "Error generating improved resume."


def cleanup():
    """Clean up resources when the app exits"""
    if st.session_state.resume_agent:
        st.session_state.resume_agent.cleanup()  

atexit.register(cleanup)


def main():
    # Setup page UI
    ui.setup_pg()
    ui.display_header()

    # Set up sidebar and get configuration
    config = ui.setup_sidebar()

    # Set up the agent
    agent = setup_agent(config)

    # Create tabs for different functionalities
    tabs = ui.create_tabs()

    # Tab 1: Resume Analysis
    with tabs[0]:
        role, custom_jd = ui.role_selection_section(ROLE_REQUIREMENTS)
        uploaded_resume = ui.resume_upload_section()

        # Center the Analyze button
        col1, col2, col3 = st.columns([1, 1, 1])
        with col2:
            if st.button("🔎 Analyze Resume", type="primary"):
                # Check prerequisites and trigger analysis
                if agent and uploaded_resume:
                    analyze_resume(agent, uploaded_resume, role, custom_jd)

        # Display analysis result (only once)
        if st.session_state.analysis_results:
            ui.display_analysis_results(st.session_state.analysis_results)

    # Tab 2: Resume Q&A
    with tabs[1]:
        if st.session_state.resume_analyzed and st.session_state.resume_agent:
            ui.resume_qa_section(
                has_resume=True,
                ask_question_func=lambda q: ask_question(st.session_state.resume_agent, q)
            )
        else:
            st.warning("⚠️ Please upload and analyze a resume first in the 'Resume Analysis' tab.")

    # Tab 3: Interview Questions
    with tabs[2]: 
        if st.session_state.resume_analyzed and st.session_state.resume_agent:
            ui.interview_questions_section(
                has_resume=True,
                generate_questions_func=lambda types, diff, num: 
                    generate_interview_questions(st.session_state.resume_agent, types, diff, num)
            )
        else:
            st.warning("⚠️ Please upload and analyze a resume first in the 'Resume Analysis' tab.")

    # Tab 4: Resume Improvement
    with tabs[3]:
        if st.session_state.resume_analyzed and st.session_state.resume_agent:
            ui.resume_improvement_section(       
                has_resume=True,
                improve_resume_func=lambda areas, role: 
                    improve_resume(st.session_state.resume_agent, areas, role)
            )
        else:
            st.warning("⚠️ Please upload and analyze a resume first in the 'Resume Analysis' tab.")    

    # Tab 5: Improved Resume
    with tabs[4]: 
        if st.session_state.resume_analyzed and st.session_state.resume_agent:
            ui.improved_resume_section(
                has_resume=True,
                get_improved_resume_func=lambda role, skills: 
                    get_improved_resume(st.session_state.resume_agent, role, skills)
            )
        else:
            st.warning("⚠️ Please upload and analyze a resume first in the 'Resume Analysis' tab.")


if __name__ == "__main__":
    main()