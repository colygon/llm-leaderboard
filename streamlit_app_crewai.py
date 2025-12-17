"""
CrewAI Insights Module for LLM Leaderboard

This module provides AI-powered insights on the LLM leaderboard data using CrewAI.
It's designed as an optional feature that enhances the existing leaderboard display.
"""

import os
from typing import Optional, Dict, List
import pandas as pd
from crewai import Agent, Task, Crew, Process
from langchain_openai import ChatOpenAI


class LLMLeaderboardInsights:
    """
    AI-powered insights generator for LLM Leaderboard data.
    Uses CrewAI to analyze trends, compare models, and provide recommendations.
    """

    def __init__(self, api_key: Optional[str] = None):
        """
        Initialize the insights generator with OpenAI API configuration.

        Args:
            api_key: OpenAI API key. If None, uses OPENAI_API_KEY env variable.
        """
        self.api_key = api_key or os.getenv("OPENAI_API_KEY")

        if not self.api_key:
            raise ValueError(
                "OpenAI API key required. Set OPENAI_API_KEY environment variable "
                "or pass api_key parameter."
            )

        # Initialize LLM
        self.llm = ChatOpenAI(
            model="gpt-4",
            temperature=0.7,
            api_key=self.api_key
        )

        # Initialize agents
        self._setup_agents()

    def _setup_agents(self):
        """Set up the three specialized CrewAI agents."""

        # Agent 1: Data Analyst
        self.data_analyst = Agent(
            role="LLM Performance Data Analyst",
            goal="Analyze leaderboard trends and patterns in model performance across benchmarks",
            backstory="""You are an expert data analyst specializing in AI model evaluation.
            You excel at identifying patterns, trends, and statistical insights from benchmark data.
            You understand various NLP benchmarks including HellaSwag, MMLU, HumanEval, and others.
            Your analysis is always data-driven, objective, and actionable.""",
            verbose=True,
            allow_delegation=False,
            llm=self.llm
        )

        # Agent 2: Model Comparator
        self.model_comparator = Agent(
            role="LLM Model Comparison Specialist",
            goal="Compare specific models across different metrics and provide detailed comparisons",
            backstory="""You are a specialist in comparing large language models.
            You understand the nuances of different model architectures, sizes, and training approaches.
            You can identify strengths and weaknesses of models across various benchmarks.
            You provide fair, balanced comparisons that help users make informed decisions.""",
            verbose=True,
            allow_delegation=False,
            llm=self.llm
        )

        # Agent 3: Insights Generator
        self.insights_generator = Agent(
            role="AI Strategy Insights Generator",
            goal="Synthesize analysis and comparisons into actionable recommendations",
            backstory="""You are a strategic AI consultant who translates technical analysis
            into actionable insights and recommendations. You understand both technical
            performance metrics and practical business considerations like cost, deployment,
            and licensing. You provide clear, practical guidance for model selection.""",
            verbose=True,
            allow_delegation=True,
            llm=self.llm
        )

    def _prepare_data_summary(self, df: pd.DataFrame) -> str:
        """Convert DataFrame to a summary string for agent analysis."""
        summary = f"Leaderboard Data Summary:\n"
        summary += f"Total models: {len(df)}\n"
        summary += f"Open models: {df['Open?'].sum() if 'Open?' in df.columns else 'N/A'}\n"
        summary += f"Benchmarks covered: {len([c for c in df.columns if c not in ['Open?', 'Publisher']])}\n\n"

        # Add top performers
        summary += "Sample of models and their performance:\n"
        summary += df.head(10).to_string() + "\n"

        return summary

    def analyze_trends(self, df: pd.DataFrame) -> str:
        """
        Analyze overall trends in the leaderboard data.

        Args:
            df: DataFrame containing leaderboard data

        Returns:
            Analysis report as a string
        """
        data_summary = self._prepare_data_summary(df)

        task = Task(
            description=f"""Analyze the following LLM leaderboard data and identify key trends:

            {data_summary}

            Focus on:
            1. Performance patterns across different model sizes
            2. Trends in open vs closed models
            3. Benchmark-specific insights (which benchmarks show the most variance?)
            4. Notable outliers or surprising results
            5. Overall state of LLM capabilities

            Provide a comprehensive analysis with specific data points.""",
            agent=self.data_analyst,
            expected_output="A detailed analysis report with specific trends and patterns"
        )

        crew = Crew(
            agents=[self.data_analyst],
            tasks=[task],
            process=Process.sequential,
            verbose=True
        )

        result = crew.kickoff()
        return str(result)

    def compare_models(
        self,
        df: pd.DataFrame,
        model_names: List[str]
    ) -> str:
        """
        Compare specific models in detail.

        Args:
            df: DataFrame containing leaderboard data
            model_names: List of model names to compare

        Returns:
            Comparison report as a string
        """
        # Filter data for specified models
        models_data = df.loc[df.index.isin(model_names)]

        if len(models_data) == 0:
            return "Error: None of the specified models were found in the leaderboard."

        models_str = models_data.to_string()

        task = Task(
            description=f"""Compare the following models in detail:

            {models_str}

            Provide a comprehensive comparison covering:
            1. Performance differences across benchmarks
            2. Strengths and weaknesses of each model
            3. Open vs closed source considerations
            4. Which model excels at what tasks
            5. Trade-offs between models

            Be specific and cite actual benchmark scores.""",
            agent=self.model_comparator,
            expected_output="A detailed comparison report with specific metrics"
        )

        crew = Crew(
            agents=[self.model_comparator],
            tasks=[task],
            process=Process.sequential,
            verbose=True
        )

        result = crew.kickoff()
        return str(result)

    def generate_recommendations(
        self,
        df: pd.DataFrame,
        use_case: Optional[str] = None,
        constraints: Optional[Dict] = None
    ) -> str:
        """
        Generate model recommendations based on use case and constraints.

        Args:
            df: DataFrame containing leaderboard data
            use_case: Description of the intended use case
            constraints: Dictionary of constraints (e.g., {'open_only': True, 'min_mmlu': 0.5})

        Returns:
            Recommendations report as a string
        """
        data_summary = self._prepare_data_summary(df)

        # Build constraints description
        constraints_str = ""
        if constraints:
            constraints_str = "Constraints:\n"
            for key, value in constraints.items():
                constraints_str += f"- {key}: {value}\n"

        use_case_str = f"Use case: {use_case}\n" if use_case else "General purpose evaluation\n"

        # Create tasks for the full crew workflow
        analysis_task = Task(
            description=f"""Analyze the leaderboard data with focus on the specified requirements:

            {data_summary}

            {use_case_str}
            {constraints_str}

            Identify models that best match these requirements based on performance data.""",
            agent=self.data_analyst,
            expected_output="Analysis of suitable models based on requirements"
        )

        comparison_task = Task(
            description="""Based on the data analyst's findings, compare the top candidate models
            in detail. Evaluate their relative strengths and weaknesses for the given use case.""",
            agent=self.model_comparator,
            expected_output="Detailed comparison of top candidate models"
        )

        recommendation_task = Task(
            description="""Synthesize the analysis and comparison into clear, actionable recommendations.
            Provide:
            1. Top 3 recommended models with rationale
            2. Specific use cases where each model excels
            3. Practical considerations (deployment, cost, licensing)
            4. Alternative options if constraints are relaxed

            Make recommendations specific and practical.""",
            agent=self.insights_generator,
            expected_output="Final recommendations with clear rationale"
        )

        crew = Crew(
            agents=[self.data_analyst, self.model_comparator, self.insights_generator],
            tasks=[analysis_task, comparison_task, recommendation_task],
            process=Process.sequential,
            verbose=True
        )

        result = crew.kickoff()
        return str(result)

    def quick_insights(self, df: pd.DataFrame) -> Dict[str, str]:
        """
        Generate quick insights across all three analysis types.

        Args:
            df: DataFrame containing leaderboard data

        Returns:
            Dictionary with keys: 'trends', 'top_models', 'recommendations'
        """
        # Get overall trends
        trends = self.analyze_trends(df)

        # Compare top 5 open models by MMLU (if available)
        open_models = df[df['Open?'] == True] if 'Open?' in df.columns else df

        # Find MMLU columns
        mmlu_cols = [c for c in open_models.columns if 'MMLU' in c]
        if mmlu_cols:
            # Use first MMLU column for sorting
            top_models = open_models.nlargest(5, mmlu_cols[0])
            model_comparison = self.compare_models(df, top_models.index.tolist())
        else:
            model_comparison = "Unable to compare models: MMLU benchmark data not available"

        # Generate general recommendations
        recommendations = self.generate_recommendations(
            df,
            use_case="General purpose language model selection",
            constraints={'open_only': True}
        )

        return {
            'trends': trends,
            'top_models': model_comparison,
            'recommendations': recommendations
        }


# Example usage function for integration with Streamlit
def setup_ai_insights(df: pd.DataFrame):
    """
    Streamlit UI component for AI Insights feature.
    This can be called from the main streamlit_app.py.

    Args:
        df: DataFrame containing leaderboard data
    """
    import streamlit as st

    st.markdown("## AI Insights (Beta)")
    st.markdown(
        "Get AI-powered analysis of the leaderboard data using CrewAI. "
        "This feature requires an OpenAI API key."
    )

    # API key input
    api_key = st.text_input(
        "OpenAI API Key",
        type="password",
        help="Your OpenAI API key. Not stored, only used for this session."
    )

    if not api_key:
        st.info("Enter your OpenAI API key to enable AI insights.")
        return

    try:
        insights_engine = LLMLeaderboardInsights(api_key=api_key)

        # Analysis type selector
        analysis_type = st.selectbox(
            "Select Analysis Type",
            [
                "Trend Analysis",
                "Model Comparison",
                "Recommendations",
                "Quick Insights (All)"
            ]
        )

        if analysis_type == "Trend Analysis":
            if st.button("Generate Trend Analysis"):
                with st.spinner("Analyzing trends..."):
                    result = insights_engine.analyze_trends(df)
                    st.markdown("### Analysis Results")
                    st.write(result)

        elif analysis_type == "Model Comparison":
            selected_models = st.multiselect(
                "Select models to compare (2-5 models)",
                df.index.tolist()
            )

            if st.button("Compare Models"):
                if len(selected_models) < 2:
                    st.warning("Please select at least 2 models to compare")
                else:
                    with st.spinner("Comparing models..."):
                        result = insights_engine.compare_models(df, selected_models)
                        st.markdown("### Comparison Results")
                        st.write(result)

        elif analysis_type == "Recommendations":
            use_case = st.text_area(
                "Describe your use case (optional)",
                placeholder="e.g., Code generation for Python applications"
            )

            open_only = st.checkbox("Open source models only", value=True)

            if st.button("Get Recommendations"):
                constraints = {'open_only': open_only} if open_only else None
                with st.spinner("Generating recommendations..."):
                    result = insights_engine.generate_recommendations(
                        df,
                        use_case=use_case if use_case else None,
                        constraints=constraints
                    )
                    st.markdown("### Recommendations")
                    st.write(result)

        elif analysis_type == "Quick Insights (All)":
            if st.button("Generate All Insights"):
                with st.spinner("Generating comprehensive insights... This may take a few minutes."):
                    results = insights_engine.quick_insights(df)

                    st.markdown("### Trend Analysis")
                    st.write(results['trends'])

                    st.markdown("### Top Models Comparison")
                    st.write(results['top_models'])

                    st.markdown("### Recommendations")
                    st.write(results['recommendations'])

    except Exception as e:
        st.error(f"Error initializing AI Insights: {str(e)}")


if __name__ == "__main__":
    # Example usage
    print("LLM Leaderboard Insights Module")
    print("This module should be imported and used with the main Streamlit app")
    print("\nTo use in streamlit_app.py, add:")
    print("  from streamlit_app_crewai import setup_ai_insights")
    print("  setup_ai_insights(df_leaderboard)")
