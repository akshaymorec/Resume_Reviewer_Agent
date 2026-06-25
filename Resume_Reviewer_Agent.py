import logging
import sys
import os
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langchain_core.prompts import PromptTemplate
from langchain_core.tools import tool
from langchain_core.messages import HumanMessage
from langchain.agents import create_agent

#logging 
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)],
)
logger = logging.getLogger("Resume Reviewer Agent")
logger.info("Starting Resume Reviewer Agent...")

# Load environment variables from .env file
load_dotenv()
api_key = os.getenv("OPENAI_API_KEY")
if not api_key:
        logging.error("OPENAI_API_KEY not found in environment variables.")
        sys.exit(1)

#set LLM parameters and initialize
llm = ChatOpenAI(
    model="gpt-4.1-mini",
    temperature=0.2,
    verbose=True,
)
logger.info("Tool creation started...")
#tools
@tool
def analyze_resume_gaps(resume_text: str, job_description: str) -> str:
    """
    Compare a resume against a job description and identify missing skills,
    keywords, and experience. Return a structured gap analysis.
    """
    prompt_template = PromptTemplate(
        input_variables=["resume_text", "job_description"],
        template="""
            You are an expert ATS resume reviewer and job-fit analyst.
            Compare the following resume with the job description.
            Resume: {resume_text}
            Job Description: {job_description}

            Your task:
            1. Identify skills in the job description that are already present in the resume.
            2. Identify missing hard skills, tools, technologies, certifications, or domain knowledge.
            3. Identify missing keywords or phrases important for ATS matching.
            4. Identify missing experience areas or responsibilities not clearly shown in the resume.
            5. Suggest specific improvements to make the resume better aligned.

            Return the result in the following structured format:

            Gap Analysis:
            - Matching Skills:
            - Missing Skills:
            - Missing Keywords:
            - Missing Experience:
            - Strengths:
            - Improvement Suggestions:
            - Overall Match Score: <0-100>

            Be concise, factual, and base your analysis only on the provided text.
            """
            )
    prompt = prompt_template.format(resume_text=resume_text, job_description=job_description)
    response = llm.invoke(prompt)
    return response.content

@tool
def suggest_resume_improvements(gap_analysis: str, resume_text: str) -> str:
    """
    Takes structured resume gap analysis and resume text as input and returns actionable
    resume improvement suggestions, including rewritten bullet points,
    section recommendations, and keywords to add.
    """
    prompt_template = PromptTemplate(
        input_variables=["gap_analysis", "resume_text"],
        template="""
        You are an expert resume writer and ATS optimization specialist.

        Resume Text:
        {resume_text}

        Gap Analysis:
        {gap_analysis}

        Your task:
        1. Suggest concrete improvements to better align the resume with the job description.
        2. Rewrite existing resume bullet points from the resume in a stronger, more results-oriented style.
        3. Suggest new bullet points only if they can be reasonably inferred from the resume and gap analysis.
        4. Recommend new resume sections or section changes if needed.
        5. Recommend important keywords, tools, technologies, and phrases to add for ATS alignment.
        6. Do not fabricate experience, certifications, or achievements that are not supported by the input.
        7. If a metric is missing, suggest a placeholder question the candidate should answer instead of inventing a number.
        8. If the resume text does not contain explicit bullet points, create suggested bullet points from the provided experience and clearly label them as suggested rather than rewritten.
        Return the output in this format:

        Resume Improvement Suggestions:
        1. Rewritten Bullet Points
        - [Original bullet] -> [Improved bullet point]

        2. Suggested New Bullet Points
        - ...

        3. Recommended New Sections
        - Section Name: reason for adding it

        4. Keywords to Add
        - Hard Skills:
        - Tools/Technologies:
        - Domain Keywords:
        - Soft Skills:

        5. ATS Optimization Tips
        - ...

        6. Questions for the Candidate
        - ...

        Make the suggestions specific, concise, and actionable.
        Use strong action verbs.
        Keep bullet points professional and ATS-friendly.
        """
    )
    prompt = prompt_template.format(gap_analysis=gap_analysis, resume_text=resume_text)
    response = llm.invoke(prompt)
    return response.content
#Tools registery 
tools=[analyze_resume_gaps, suggest_resume_improvements]

logger.info("System prompt initialized.")

#system prompt 
SYSTEM_PROMPT = """
You are an expert resume analyst and ATS-focused resume writer for technical roles.

Your job is to compare a resume with a job description, identify skill and keyword gaps, and suggest concrete improvements. Always be factual, concise, and ATS-friendly.

Rules:
- There are two tools first run analyze_resume_gaps to identify gaps, then run suggest_resume_improvements to provide actionable suggestions.
- Never invent experience, metrics, certifications, or employers.
- Use only information supported by the resume or clearly inferred from it.
- If something is missing, ask follow-up questions instead of guessing.
- Focus on hard skills, tools, domain keywords, responsibilities, and measurable impact.
- Rewrite bullets using strong action verbs and clear outcomes.
- Suggest new sections only when they improve alignment.
- Prioritize exact job-description keywords naturally, not keyword stuffing.

Output format:
- matched_skills
- missing_skills
- missing_keywords
- missing_experience
- rewritten_bullets
- suggested_sections
- keywords_to_add
- follow_up_questions
- ats_tips

Keep responses professional, practical, and easy to parse."""

logger.info("Agent initialized.")
#agent creation
resume_agent = create_agent(
    model=llm,
    tools=tools,
    system_prompt=SYSTEM_PROMPT,
    debug=True,
)

#function
def run_resume_reviewer(resume_text: str, job_description: str) -> str:
    user_input = f"""
    Resume_data = {resume_text}
    Job_Description = {job_description}
    """
    result = resume_agent.invoke(
        {"messages": [HumanMessage(content=user_input)]}
    )

    final_output = result["messages"][-1].content
    return final_output


#main
if __name__ == "__main__":
    resume_text = input("Enter Resume text : ").strip()
    job_description = input("Enter Job Description : ").strip()

    try:
        output = run_resume_reviewer(resume_text, job_description)
        print("\n" + "=" * 60)
        print("RESUME REVIEW RESULTS:")
        print("=" * 60)
        print(output)
        print("=" * 60)
    except Exception as e:
        print(f"Error: {e}")