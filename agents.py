# agents.py
import os
import pandas as pd
from dotenv import load_dotenv
from crewai import Agent, LLM
from crewai.tools import tool

load_dotenv()

# Cleanly extract the string value from the environment variable
model_string = os.getenv("OPENROUTER_MODEL_NAME", "").strip()
if "=" in model_string:
    model_string = model_string.split("=")[-1].strip()

# Configuration optimized specifically for large OpenRouter free models
openrouter_llm = LLM(
    model=model_string if model_string else "openrouter/openai/gpt-oss-120b:free",
    base_url="https://openrouter.ai/api/v1",
    api_key=os.getenv("OPENROUTER_API_KEY"),
    max_retries=5,          # Highly recommended for free-tier endpoints
    timeout=180,            # Allows the 120B model ample time to process calculations
    #force_fallback=False,   # 💡 Set to False for 120B models to enable native tool calling paths
    extra_headers={
        "HTTP-Referer": "http://localhost:8501",
        "X-Title": "Tech Mental Health Agent Workstation"
    }
)

# agents.py (Inside your tool definition)

@tool("Local Python Sandbox Executor")
def execute_python_code(code: str) -> str:
    """
    Executes raw python code against the current active uploaded dataset 
    saved as 'active_workspace_dataset.csv' locally and returns standard output.
    Use this tool to calculate percentages, check row counts, filter criteria, 
    or run cross-tabulations on columns. Always store your final textual 
    insight in the 'result' variable.
    """
    loc = {}
    try:
        cleaned_code = code.strip().strip("`").replace("python\n", "")
        # Force the environment execution string to connect to the newly created dataset
        execution_env = (
            "import pandas as pd\n"
            "df = pd.read_csv('active_workspace_dataset.csv')\n"
            f"{cleaned_code}"
        )
        exec(execution_env, globals(), loc)
        return str(loc.get("result", "Code executed successfully without setting a 'result' variable."))
    except Exception as e:
        return f"Error executing code: {str(e)}"

class TechMentalHealthCrew:
    
    def data_profiler(self) -> Agent:
        return Agent(
            role="Senior Data Profiler",
            goal="Analyze the schema of the mental health survey and identify cleanup opportunities.",
            backstory="You are an expert data QA engineer. Your job is to check data types, look for bad anomalies, and lay down facts.",
            tools=[execute_python_code],
            llm=openrouter_llm,
            max_iter=3,
            verbose=False
        )

    def data_engineer(self) -> Agent:
        return Agent(
            role="Data Engineering Specialist",
            goal="Write optimized python scripts to aggregate data and extract insights.",
            backstory="You are a pandas wizard. You write clean code to solve analytical questions, always assigning final outputs to the 'result' variable.",
            tools=[execute_python_code],
            llm=openrouter_llm,
            max_iter=3,
            verbose=False
        )

    def statistical_analyst(self) -> Agent:
        return Agent(
            role="Biostatistician & Tech Analyst",
            goal="Examine relationships between technical workplace cultures and mental health impacts.",
            backstory="You find the 'why' behind the numbers. You map correlations between remote work conditions, benefit awareness, and actual treatment outcomes.",
            tools=[execute_python_code],
            llm=openrouter_llm,
            max_iter=3,
            verbose=False
        )

    def report_synthesizer(self) -> Agent:
        return Agent(
            role="Executive Dashboard Director",
            goal="Synthesize raw code outcomes into elegant business narratives suitable for HR leadership.",
            backstory="You translate numbers into human insights. You write clean, crisp markdown reports.",
            llm=openrouter_llm,
            max_iter=3,
            verbose=False
        )