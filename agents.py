import re
import tempfile
import PyPDF2
import io
import os
import json
from typing import List, Dict, Any, Union
from concurrent.futures import ThreadPoolExecutor
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# Import all model libraries
from groq import Groq  # For Groq API
import google.generativeai as genai  # For Gemini
from openai import OpenAI  # For OpenAI


class ModelProvider:
    """Base class for model providers"""
    def generate(self, prompt: str) -> str:
        raise NotImplementedError


class GroqProvider(ModelProvider):
    """Groq API Provider"""
    def __init__(self, api_key: str):
        self.client = Groq(api_key=api_key)
        self.model = "llama-3.3-70b-versatile"  # Fast and capable model
    
    def generate(self, prompt: str) -> str:
        try:
            response = self.client.chat.completions.create(
                model=self.model,
                messages=[
                    {"role": "system", "content": "You are a helpful AI assistant specialized in resume analysis and career guidance."},
                    {"role": "user", "content": prompt}
                ],
                temperature=0.7,
                max_tokens=2048
            )
            return response.choices[0].message.content
        except Exception as e:
            raise Exception(f"Groq API error: {str(e)}")


class GeminiProvider(ModelProvider):
    """Gemini API Provider"""
    def __init__(self, api_key: str):
        self.api_key = api_key
        genai.configure(api_key=api_key)
        self.model = genai.GenerativeModel('gemini-2.0-flash-exp')
    
    def generate(self, prompt: str) -> str:
        try:
            response = self.model.generate_content(prompt)
            return response.text
        except Exception as e:
            raise Exception(f"Gemini API error: {str(e)}")


class OpenAIProvider(ModelProvider):
    """OpenAI API Provider"""
    def __init__(self, api_key: str):
        self.client = OpenAI(api_key=api_key)
        self.model = "gpt-4o-mini"
    
    def generate(self, prompt: str) -> str:
        try:
            response = self.client.chat.completions.create(
                model=self.model,
                messages=[
                    {"role": "system", "content": "You are a helpful AI assistant specialized in resume analysis and career guidance."},
                    {"role": "user", "content": prompt}
                ],
                temperature=0.7
            )
            return response.choices[0].message.content
        except Exception as e:
            raise Exception(f"OpenAI API error: {str(e)}")


class ResumeAnalysisAgent:
    def __init__(self, api_key, model_type="groq", cutoff_score=75):
        """
        Initialize the Resume Analysis Agent with multi-model support
        
        Args:
            api_key: API key for the selected model
            model_type: Type of model to use ("groq", "gemini", or "openai")
            cutoff_score: Minimum score for resume selection
        """
        self.api_key = api_key
        self.model_type = model_type.lower()
        self.cutoff_score = cutoff_score
        
        # Initialize the appropriate model provider
        if self.model_type == "groq":
            self.provider = GroqProvider(api_key)
        elif self.model_type == "gemini":
            self.provider = GeminiProvider(api_key)
        elif self.model_type == "openai":
            self.provider = OpenAIProvider(api_key)
        else:
            raise ValueError(f"Unsupported model type: {model_type}. Choose from 'groq', 'gemini', or 'openai'")
        
        self.resume_text = None
        self.analysis_result = None
        self.jd_text = None
        self.extracted_skills = None
        self.resume_weaknesses = []
        self.resume_strengths = []
        self.improvement_suggestions = {}
        
        # Simple vectorizer for similarity search
        self.vectorizer = TfidfVectorizer(max_features=1000)
        self.resume_chunks = []

    def extract_text_from_pdf(self, pdf_file):
        """Extract text from a PDF file"""   
        try:
            if hasattr(pdf_file, 'getvalue'): 
                pdf_file = pdf_file.getvalue()
                pdf_file_like = io.BytesIO(pdf_file)
                reader = PyPDF2.PdfReader(pdf_file_like)
            else:
                reader = PyPDF2.PdfReader(pdf_file) 

            text = ""
            for page in reader.pages:
                text += page.extract_text()   
            return text
        except Exception as e:
            print(f"Error extracting text from PDF: {e}")
            return ""
        
    def extract_txt_from_txt(self, txt_file):
        """Extract text from a TXT file"""
        try:
            if hasattr(txt_file, 'getvalue'):
               return txt_file.getvalue().decode('utf-8')
            else:
                with open(txt_file, 'r', encoding='utf-8') as file:
                    return file.read()
        except Exception as e:
            print(f"Error extracting text from TXT: {e}")
            return ""       

    def extract_text_from_file(self, file):
        """Extract text from a file (PDF or TXT)"""
        if hasattr(file, 'name'):
            file_extension = file.name.split('.')[-1].lower()
        else:
            file_extension = file.split('.')[-1].lower()

        if file_extension == 'pdf':
            return self.extract_text_from_pdf(file) 
        elif file_extension == 'txt':
            return self.extract_txt_from_txt(file)  
        else:
            print(f"Unsupported file extension: {file_extension}")
            return ""
    
    def chunk_text(self, text, chunk_size=1000, overlap=200):
        """Split text into chunks for better processing"""
        chunks = []
        start = 0
        text_length = len(text)
        
        while start < text_length:
            end = start + chunk_size
            chunk = text[start:end]
            chunks.append(chunk)
            start += chunk_size - overlap
            
        return chunks
    
    def find_relevant_context(self, query, top_k=3):
        """Find relevant chunks from resume for a query"""
        if not self.resume_chunks:
            return self.resume_text[:2000]
        
        try:
            # Create query vector
            all_texts = self.resume_chunks + [query]
            tfidf_matrix = self.vectorizer.fit_transform(all_texts)
            
            # Calculate similarity
            query_vector = tfidf_matrix[-1]
            chunk_vectors = tfidf_matrix[:-1]
            similarities = cosine_similarity(query_vector, chunk_vectors)[0]
            
            # Get top k chunks
            top_indices = np.argsort(similarities)[-top_k:][::-1]
            relevant_chunks = [self.resume_chunks[i] for i in top_indices]
            
            return "\n\n".join(relevant_chunks)
        except:
            return self.resume_text[:2000]

    def analyze_skill(self, skill):
        """Analyze a skill in the resume using the selected model"""
        try:
            context = self.find_relevant_context(skill)
            
            prompt = f"""Based on this resume excerpt, rate how well the candidate demonstrates the skill "{skill}" on a scale of 0 to 10.

Resume Excerpt:
{context}

Provide your response in this exact format:
Score: [number from 0-10]
Reasoning: [brief explanation]
"""
            
            answer = self.provider.generate(prompt)
            
            match = re.search(r"Score:\s*(\d{1,2})", answer)
            score = int(match.group(1)) if match else 0
            
            reasoning_match = re.search(r"Reasoning:\s*(.+)", answer, re.DOTALL)
            reasoning = reasoning_match.group(1).strip() if reasoning_match else ""
            
            return skill, min(score, 10), reasoning
        except Exception as e:
            print(f"Error analyzing skill {skill}: {e}")
            return skill, 0, "Error analyzing skill"
    
    def analyze_resume_weaknesses(self):
        """Analyze resume weaknesses based on missing skills"""
        if not self.extracted_skills or not self.analysis_result:
            return []

        weaknesses = []

        for skill in self.analysis_result.get("missing_skills", []):
            prompt = f"""Analyze why this resume is weak in demonstrating proficiency in "{skill}".

Resume Content:
{self.resume_text[:3000]}...

Provide your analysis in this JSON format (no markdown, just pure JSON):
{{
"weakness": "A concise description of what is missing or problematic (1-2 sentences)",
"improvement_suggestions": ["Specific suggestion 1", "Specific suggestion 2", "Specific suggestion 3"],
"example_addition": "A specific bullet point that could be added to showcase this skill"
}}
"""

            try:
                weakness_content = self.provider.generate(prompt).strip()
                
                # Remove markdown code blocks if present
                weakness_content = re.sub(r'```json\s*|\s*```', '', weakness_content)
                
                weakness_data = json.loads(weakness_content)
                weakness_detail = {
                    "skill": skill,
                    "score": self.analysis_result.get("skill_scores", {}).get(skill, 0),
                    "detail": weakness_data.get("weakness", "No specific detail provided."),
                    "suggestions": weakness_data.get("improvement_suggestions", []),
                    "example": weakness_data.get("example_addition", "")
                }

                weaknesses.append(weakness_detail)

                self.improvement_suggestions[skill] = {
                    "suggestions": weakness_data.get("improvement_suggestions", []),
                    "example": weakness_data.get("example_addition", "")
                }
            except json.JSONDecodeError as e:
                print(f"JSON decode error for skill {skill}: {e}")
                weaknesses.append({
                    "skill": skill,
                    "score": self.analysis_result.get("skill_scores", {}).get(skill, 0),
                    "detail": "Unable to analyze weakness"
                })
            except Exception as e:
                print(f"Error analyzing weakness for skill {skill}: {e}")
        
        self.resume_weaknesses = weaknesses
        return weaknesses

    def extract_skills_from_jd(self, jd_text):
        """Extract skills from a job description"""
        try:
            prompt = f"""Extract a comprehensive list of technical skills, technologies, and competencies required from this job description.

Job Description: 
{jd_text}

Return ONLY a Python list of strings, nothing else. Example: ["Python", "Machine Learning", "SQL"]
"""
            
            skills_text = self.provider.generate(prompt)

            match = re.search(r'\[(.*?)\]', skills_text, re.DOTALL)
            if match:
                skills_text = match.group(0)

            try:
                skills_list = eval(skills_text)
                if isinstance(skills_list, list):
                    return skills_list
            except Exception:
                pass

            skills = []
            for line in skills_text.split('\n'):
                line = line.strip()
                
                if line.startswith('- ') or line.startswith('* '):
                    skill = line[2:].strip()
                    if skill:
                        skills.append(skill)
                
                elif line.startswith("'") and line.endswith("'"):
                    skill = line.strip("'")
                    if skill:
                        skills.append(skill)
            
            return skills
        except Exception as e:
            print(f"Error extracting skills from job description: {e}")
            return []
        
    def semantic_skill_analysis(self, resume_text, skills):
        """Analyze skills semantically"""
        skill_scores = {}
        skill_reasoning = {}
        missing_skills = []
        total_score = 0

        # Process skills in parallel
        with ThreadPoolExecutor(max_workers=5) as executor:
            results = list(executor.map(self.analyze_skill, skills))

        for skill, score, reasoning in results:
            skill_scores[skill] = score
            skill_reasoning[skill] = reasoning
            total_score += score
            if score <= 5:
                missing_skills.append(skill)
                
        overall_score = int((total_score / (10 * len(skills))) * 100) if skills else 0
        selected = overall_score >= self.cutoff_score

        reasoning = "Candidate evaluated based on explicit resume content using semantic similarity and clear numeric scoring."
        strengths = [skill for skill, score in skill_scores.items() if score >= 7]
        improvement_areas = missing_skills if not selected else []

        self.resume_strengths = strengths

        return {
            "overall_score": overall_score,
            "skill_scores": skill_scores,
            "skill_reasoning": skill_reasoning,
            "selected": selected,
            "reasoning": reasoning,
            "missing_skills": missing_skills,
            "strengths": strengths,
            "improvement_areas": improvement_areas
        }

    def analyze_resume(self, resume_file, role_requirements=None, custom_jd=None):
        """Analyze a resume against role requirements or a custom JD"""
        self.resume_text = self.extract_text_from_file(resume_file)
        
        # Chunk the resume for better processing
        self.resume_chunks = self.chunk_text(self.resume_text)

        with tempfile.NamedTemporaryFile(delete=False, suffix='.txt', mode='w',
            encoding='utf-8') as tmp:
            tmp.write(self.resume_text)
            self.resume_file_path = tmp.name

        if custom_jd:
            self.jd_text = self.extract_text_from_file(custom_jd)
            self.extracted_skills = self.extract_skills_from_jd(self.jd_text)
            self.analysis_result = self.semantic_skill_analysis(self.resume_text, self.extracted_skills)
        
        elif role_requirements:
            self.extracted_skills = role_requirements
            self.analysis_result = self.semantic_skill_analysis(self.resume_text, role_requirements)

        if self.analysis_result and "missing_skills" in self.analysis_result and self.analysis_result["missing_skills"]:
            self.analyze_resume_weaknesses()
            self.analysis_result["detailed_weaknesses"] = self.resume_weaknesses
            
        return self.analysis_result

    def ask_question(self, question):
        """Ask a question about the resume"""
        if not self.resume_text:
            return "Please analyze a resume first."

        try:
            context = self.find_relevant_context(question)
            
            prompt = f"""Based on this resume excerpt, answer the following question:

Question: {question}

Resume Excerpt:
{context}

Provide a clear, concise answer based only on the information in the resume.
"""
            
            return self.provider.generate(prompt)
        except Exception as e:
            print(f"Error asking question: {e}")
            return f"Error: {e}"

    def generate_interview_questions(self, question_types, difficulty, num_questions):
        """Generate personalized interview questions"""
        if not self.resume_text or not self.extracted_skills:
            return []
        try:
            context = f"""
Resume Content:
{self.resume_text[:2000]}...

Skills to focus on: {', '.join(self.extracted_skills)}
Strengths: {', '.join(self.analysis_result.get('strengths', []))}
Areas for improvement: {', '.join(self.analysis_result.get('missing_skills', []))}
""" 

            prompt = f"""Generate {num_questions} personalized {difficulty.lower()} level interview questions for this candidate based on their resume and skills.

Include only these question types: {', '.join(question_types)}

{context}

For each question:
1. Label the question type clearly
2. Make it specific to their background
3. For coding questions, include a clear problem statement

Format each question like this:
Type: [Question Type]
Question: [The actual question]

---
"""

            questions_text = self.provider.generate(prompt)
    
            questions = []
            
            # Parse the response
            sections = questions_text.split('---')
            for section in sections:
                section = section.strip()
                if not section:
                    continue
                
                type_match = re.search(r'Type:\s*(.+)', section)
                question_match = re.search(r'Question:\s*(.+)', section, re.DOTALL)
                
                if type_match and question_match:
                    q_type = type_match.group(1).strip()
                    question = question_match.group(1).strip()
                    
                    for requested_type in question_types:
                        if requested_type.lower() in q_type.lower():
                            questions.append((requested_type, question))
                            break

            return questions[:num_questions]

        except Exception as e:
            print(f"Error generating interview questions: {e}")
            return []

    def improve_resume(self, improvement_areas, target_role=""):
        """Generate resume improvement suggestions"""    
        if not self.resume_text:
            return {}
        try:
            improvements = {}

            for area in improvement_areas:
                if area == "Skills Highlighting" and self.resume_weaknesses:
                    skill_improvements = {
                        "description": "Your resume needs to better highlight key skills that are important for the role.",
                        "specific": []
                    }
                
                    before_after_examples = {}
                
                    for weakness in self.resume_weaknesses:
                        skill_name = weakness.get("skill", "")
                        if "suggestions" in weakness and weakness["suggestions"]:
                            for suggestion in weakness["suggestions"]:
                                skill_improvements["specific"].append(f"**{skill_name}**: {suggestion}")
            
                        if "example" in weakness and weakness["example"]:
                            resume_chunks = self.resume_text.split('\n\n')
                            relevant_chunk = ""
                        
                            for chunk in resume_chunks:
                                if skill_name.lower() in chunk.lower() or "experience" in chunk.lower():
                                    relevant_chunk = chunk
                                    break

                            if relevant_chunk:
                                before_after_examples = {
                                    "before": relevant_chunk.strip(),
                                    "after": relevant_chunk.strip() + "\n" + weakness["example"]
                                }
            
                    if before_after_examples:
                        skill_improvements["before_after"] = before_after_examples
                    improvements["Skills Highlighting"] = skill_improvements

            remaining_areas = [area for area in improvement_areas if area not in improvements]
        
            if remaining_areas:
                weaknesses_text = ""
                if self.resume_weaknesses:
                    weaknesses_text = "Resume Weaknesses:\n" 
                    for i, weakness in enumerate(self.resume_weaknesses):
                        weaknesses_text += f"{i+1}. {weakness['skill']}: {weakness['detail']}\n"
                        if "suggestions" in weakness:
                            for j, sugg in enumerate(weakness["suggestions"]):
                                weaknesses_text += f"   - {sugg}\n" 

                context = f"""
Resume Content:                
{self.resume_text}

Skills to focus on: {', '.join(self.extracted_skills) if self.extracted_skills else 'None'}
Strengths: {', '.join(self.analysis_result.get('strengths', [])) if self.analysis_result else 'None'}
Areas for improvement: {', '.join(self.analysis_result.get('missing_skills', [])) if self.analysis_result else 'None'}
{weaknesses_text}

Target role: {target_role if target_role else "Not specified"}
"""
                        
                prompt = f"""Provide detailed suggestions to improve this resume in these areas: {', '.join(remaining_areas)}.

{context}

For each improvement area, provide:
1. A general description of what needs improvement
2. 3-5 specific actionable suggestions
3. Where relevant, provide a before/after example

Return as JSON (no markdown):
{{
  "Area Name": {{
    "description": "...",
    "specific": ["suggestion 1", "suggestion 2", ...],
    "before_after": {{"before": "...", "after": "..."}}
  }}
}}
"""
            
                content = self.provider.generate(prompt)
            
                # Remove markdown if present
                content = re.sub(r'```json\s*|\s*```', '', content)
            
                try:
                    ai_improvements = json.loads(content)
                    improvements.update(ai_improvements)
                except json.JSONDecodeError:
                    # Fallback parsing
                    pass

            for area in improvement_areas:
                if area not in improvements:
                    improvements[area] = {
                        "description": f"Improvement needed in {area}.",
                        "specific": ["Review and enhance this area."]
                    }
                    
            return improvements

        except Exception as e:
            print(f"Error generating resume improvements: {e}")
            return {area: {"description": "Error generating improvements.", "specific": []} for area in improvement_areas}

    def get_improved_resume(self, target_role="", highlight_skills=""):
        """Generate an improved version of the resume"""
        if not self.resume_text:
            return "Please upload and analyze a resume first."
    
        try:
            skills_to_highlight = []
            if highlight_skills:
                if len(highlight_skills) > 100:
                    self.jd_text = highlight_skills
                    try:
                        parsed_skills = self.extract_skills_from_jd(highlight_skills)
                        if parsed_skills:
                            skills_to_highlight = parsed_skills
                        else:
                            skills_to_highlight = [s.strip() for s in highlight_skills.split(",") if s.strip()]   
                    except:
                        skills_to_highlight = [s.strip() for s in highlight_skills.split(",") if s.strip()]
                else:
                    skills_to_highlight = [s.strip() for s in highlight_skills.split(",") if s.strip()]                
    
            if not skills_to_highlight and self.analysis_result:
                skills_to_highlight = self.analysis_result.get('missing_skills', [])        
                skills_to_highlight.extend([
                    skill for skill in self.analysis_result.get('strengths', [])
                    if skill not in skills_to_highlight
                ])
    
            if self.extracted_skills:
                skills_to_highlight.extend([
                    skill for skill in self.extracted_skills
                    if skill not in skills_to_highlight
                ])
    
            weakness_context = ""
            improvement_examples = ""
    
            if self.resume_weaknesses:
                weakness_context = "Address these specific weaknesses:\n"
                for weakness in self.resume_weaknesses:
                    skill_name = weakness.get("skill", "")
                    weakness_context += f"- {skill_name}: {weakness.get('detail', '')}\n"
                    if 'suggestions' in weakness and weakness['suggestions']:
                        weakness_context += "Suggested improvements:\n"
                        for suggestion in weakness['suggestions']:
                            weakness_context += f"* {suggestion}\n"
                    if 'example' in weakness and weakness['example']:
                        improvement_examples += f"For {skill_name}: {weakness['example']}\n\n"
    
            jd_context = ""
            if self.jd_text:
                jd_context = f"Job Description:\n{self.jd_text}\n"
            elif target_role:
                jd_context = f"Target Role: {target_role}\n"
    
            prompt = f"""Rewrite and improve this resume to make it highly optimized for the target job.

{jd_context}

Original Resume:
{self.resume_text}

Skills to highlight: {', '.join(skills_to_highlight)}

{weakness_context}

{improvement_examples}

Please improve the resume by:
1. Adding strong, quantifiable bullet points for key skills
2. Highlighting the specified skills strategically for ATS scanning
3. Addressing the weaknesses with specific suggestions
4. Incorporating the example additions where relevant
5. Structuring for clarity and impact
6. Using industry-standard terminology
7. Adding measurable outcomes and achievements

Return ONLY the improved resume text, no explanations.
"""
            
            improved_resume = self.provider.generate(prompt).strip()
    
            with tempfile.NamedTemporaryFile(delete=False, suffix='.txt', mode='w', encoding='utf-8') as tmp:
                tmp.write(improved_resume)
                self.improved_resume_path = tmp.name
    
            return improved_resume
    
        except Exception as e:
            print(f"Error generating improved resume: {e}")
            return "Error generating improved resume. Please try again."

    def cleanup(self):
        """Clean up temporary files"""
        try:
            if hasattr(self, 'resume_file_path') and os.path.exists(self.resume_file_path):
                os.remove(self.resume_file_path)
            if hasattr(self, 'improved_resume_path') and os.path.exists(self.improved_resume_path):
                os.remove(self.improved_resume_path)
        except Exception as e:
            print(f"Error during cleanup: {e}")