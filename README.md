# Resume Reviewer Agent

A LangChain-based AI agent that reviews a resume against a job description and suggests targeted, ATS-friendly improvements.

## Overview

This project accepts two user inputs:
- Resume text
- Job description

The agent compares the resume with the job requirements, identifies skill and keyword gaps, and suggests practical improvements such as stronger bullet points, missing sections, and relevant keywords.

## Use Case

A user pastes their resume text and a target job description. The agent:
1. Analyzes the resume against the job description.
2. Identifies missing skills, keywords, and experience areas.
3. Suggests actionable resume improvements.

## Architecture

The solution uses:
- **LangChain Agent** for orchestration
- **ChatOpenAI** as the LLM
- **Two custom tools** for analysis and recommendations
- **PromptTemplate** for prompt construction

## Tools

### 1. `analyze_resume_gaps`
**Input:** `resume_text`, `job_description`

**Purpose:**
Compares the resume with the job description and identifies:
- Matching skills
- Missing skills
- Missing keywords
- Missing experience
- Strengths
- Improvement suggestions
- Overall match score

### 2. `suggest_resume_improvements`
**Input:** `gap_analysis`, `resume_text`

**Purpose:**
Generates concrete, actionable suggestions such as:
- Rewritten bullet points
- Suggested new bullet points
- Recommended new resume sections
- Keywords to add
- ATS optimization tips
- Follow-up questions for missing metrics or unsupported claims

## Features

- ATS-focused resume analysis
- Gap identification against a job posting
- Resume improvement suggestions based on actual resume content
- Safer output by discouraging fabricated experience or metrics
- Modular tool-based design using LangChain

## Project Flow

```text
User Input
   ↓
Resume Reviewer Agent
   ↓
Tool 1: analyze_resume_gaps
   ↓
Tool 2: suggest_resume_improvements
   ↓
Final Resume Review Output
```

## Requirements

Install the required packages:

```bash
pip install langchain langchain-openai python-dotenv
```

## Environment Setup

Create a `.env` file in the project root:

```env
OPENAI_API_KEY=your_openai_api_key_here
```

## Code Structure

Main components in the script:

- Logging setup
- Environment variable loading
- LLM initialization
- Tool definitions
- System prompt definition
- Agent creation
- Main runtime function
- CLI input/output handling

## Model Configuration

The code uses:

```python
llm = ChatOpenAI(
    model="gpt-4.1-mini",
    temperature=0.2,
    verbose=True,
)
```

### Why `temperature=0.2`?
A lower temperature helps produce more consistent and factual outputs, which is useful for resume analysis and ATS alignment tasks.

## System Prompt Intent

The system prompt defines the agent as an expert resume analyst and ATS-focused writer for technical roles. It instructs the agent to:
- Use Tool 1 first, then Tool 2
- Avoid inventing experience, metrics, certifications, or employers
- Focus on hard skills, tools, domain keywords, and measurable impact
- Suggest practical, easy-to-parse improvements

## Running the Script

Run the Python file:

```bash
python your_script_name.py
```

You will be prompted to enter:
- Resume text
- Job description

Example:

```text
Enter Resume text : RPA and AI Automation Specialist with 11+ years of experience...
Enter Job Description : Responsible for delivering assigned activities on time...
```

## Output

The script prints the final review to the terminal, typically including:
- Skills matched to the job description
- Missing skills and keywords
- Missing experience areas
- Rewritten or suggested bullet points
- Suggested resume sections
- ATS keyword recommendations
- Follow-up questions for the candidate

## Strengths of This Approach

- Simple CLI-based usage
- Easy to understand and extend
- Clear separation of analysis and improvement steps
- Good fit for technical resume tailoring use cases

## Suggested Future Improvements

- Enforce strict JSON output for easier downstream parsing
- Add Pydantic models for structured validation
- Replace the agent with a deterministic sequential pipeline if strict tool order is required
- Add support for PDF/DOCX resume parsing
- Build a web UI or Streamlit front end
- Export final suggestions to Markdown, DOCX, or JSON

## Example High-Level Function

```python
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
```

## Notes

- The current implementation is suitable for a working prototype.
- Tool ordering is guided by the system prompt, though agent behavior may still vary.
- For production scenarios, structured output and more deterministic orchestration are recommended.

## License

Use and adapt this project as needed for learning, internal tooling, or resume optimization workflows.
