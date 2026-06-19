
# tasks.py
from crewai import Task
from textwrap import dedent

class TechMentalHealthTasks:

    def profile_task(self, agent, dataset_context: str) -> Task:
        return Task(
            description=dedent(f"""\
                Analyze the schema of the active uploaded dataset based on this context:
                {dataset_context}
                
                Identify missing values, high-level structural column types, and data anomalies."""),
            expected_output="A comprehensive data profiling breakdown listing columns, null-counts, and structural flaws.",
            agent=agent
        )

    def engineer_task(self, agent, dataset_context: str) -> Task:
        return Task(
            description=dedent(f"""\
                Write and execute Python code using your pandas sandbox tool to query the data file.
                Refer to this dataset structure:
                {dataset_context}
                
                Calculate key baseline distributions, isolate value counts, and group columns to discover basic metrics.
                Always save your textual analytics summaries inside the 'result' variable in your sandbox environment."""),
            expected_output="Aggregated quantitative summaries extracted via structural pandas calculations.",
            agent=agent
        )

    def analyze_task(self, agent, dataset_context: str) -> Task:
        return Task(
            description=dedent(f"""\
                Investigate core cross-variable dependencies and trends in the dataset using this structural context:
                {dataset_context}
                
                Write execution code to correlate key categorical attributes and summarize behavioral patterns or shifts."""),
            expected_output="Detailed narrative correlation blueprints linking organizational variables together.",
            agent=agent
        )

    def synthesize_task(self, agent, context_tasks, dataset_context: str) -> Task:
        return Task(
            description=dedent(f"""\
                Compile all computational results, distributions, and relationship trends from previous tasks.
                Dataset Overview:
                {dataset_context}
                
                Synthesize these technical components into an executive-ready strategic roadmap report with clean markdown headers."""),
            expected_output="An elegant, corporate-ready markdown executive roadmap detailing operational conclusions and tactical steps.",
            context=context_tasks,
            agent=agent
        )