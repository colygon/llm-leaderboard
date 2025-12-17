# CrewAI Insights for LLM Leaderboard

This document describes the optional AI Insights feature added to the LLM Leaderboard application using CrewAI.

## Overview

The AI Insights feature enhances the LLM Leaderboard by providing intelligent analysis, comparisons, and recommendations using a multi-agent CrewAI system. This is an **optional, additive feature** that does not affect the core leaderboard display functionality.

## Architecture

### Three Specialized Agents

The system uses three CrewAI agents, each with a specific role:

#### 1. Data Analyst Agent
- **Role**: LLM Performance Data Analyst
- **Responsibilities**:
  - Analyze leaderboard trends and patterns
  - Identify performance patterns across model sizes
  - Compare open vs closed models
  - Detect outliers and surprising results
  - Assess the overall state of LLM capabilities

#### 2. Model Comparator Agent
- **Role**: LLM Model Comparison Specialist
- **Responsibilities**:
  - Compare specific models across different metrics
  - Identify strengths and weaknesses of individual models
  - Evaluate trade-offs between different models
  - Provide fair, balanced comparisons
  - Consider architecture, size, and training approaches

#### 3. Insights Generator Agent
- **Role**: AI Strategy Insights Generator
- **Responsibilities**:
  - Synthesize analysis and comparisons
  - Generate actionable recommendations
  - Consider practical factors (cost, deployment, licensing)
  - Provide clear guidance for model selection
  - Suggest alternatives based on different constraints

### Agent Collaboration

The agents work together in a sequential process:
1. **Data Analyst** identifies relevant models and patterns
2. **Model Comparator** evaluates candidates in detail
3. **Insights Generator** synthesizes findings into recommendations

## Features

### 1. Trend Analysis
Analyzes overall patterns in the leaderboard data:
- Performance trends across model sizes
- Open vs closed model comparisons
- Benchmark-specific insights
- Notable outliers
- State of the art assessment

### 2. Model Comparison
Compares 2-5 specific models in detail:
- Performance differences across benchmarks
- Strengths and weaknesses
- Trade-offs between models
- Best use cases for each model

### 3. Recommendations
Generates personalized model recommendations:
- Based on user-specified use cases
- Considers constraints (open source, minimum performance)
- Provides top 3 recommendations with rationale
- Includes practical considerations
- Suggests alternatives

### 4. Quick Insights
Runs all three analysis types automatically:
- Comprehensive overview of the leaderboard
- Top models comparison
- General recommendations
- Useful for getting a quick understanding

## Installation

### Option 1: Using pip with requirements.txt
```bash
pip install -r requirements.txt
```

### Option 2: Using Poetry with extras
```bash
# Install with AI insights feature
poetry install --extras ai-insights

# Or install only base dependencies
poetry install
```

## Usage

### Prerequisites
- OpenAI API key (required for AI analysis)
- Set environment variable: `export OPENAI_API_KEY=your-api-key`

### Integration with Streamlit App

The AI Insights feature can be integrated into the main Streamlit app:

```python
from streamlit_app_crewai import setup_ai_insights

# In your Streamlit app, after displaying the leaderboard:
setup_ai_insights(df_leaderboard)
```

### Standalone Usage

The module can also be used programmatically:

```python
from streamlit_app_crewai import LLMLeaderboardInsights
import pandas as pd

# Initialize with API key
insights = LLMLeaderboardInsights(api_key="your-api-key")

# Load your leaderboard data
df = pd.read_csv("leaderboard.csv")

# Get trend analysis
trends = insights.analyze_trends(df)
print(trends)

# Compare specific models
comparison = insights.compare_models(
    df,
    ["gpt-4", "llama-2-70b", "palm-2-l"]
)
print(comparison)

# Get recommendations
recommendations = insights.generate_recommendations(
    df,
    use_case="Code generation for Python applications",
    constraints={'open_only': True}
)
print(recommendations)

# Get all insights at once
all_insights = insights.quick_insights(df)
print(all_insights['trends'])
print(all_insights['top_models'])
print(all_insights['recommendations'])
```

## API Reference

### `LLMLeaderboardInsights`

Main class for generating AI insights.

#### Constructor
```python
LLMLeaderboardInsights(api_key: Optional[str] = None)
```
- `api_key`: OpenAI API key (optional if set in environment)

#### Methods

##### `analyze_trends(df: pd.DataFrame) -> str`
Analyzes overall trends in the leaderboard.
- **Parameters**:
  - `df`: DataFrame with leaderboard data
- **Returns**: Analysis report as string

##### `compare_models(df: pd.DataFrame, model_names: List[str]) -> str`
Compares specific models in detail.
- **Parameters**:
  - `df`: DataFrame with leaderboard data
  - `model_names`: List of model names to compare
- **Returns**: Comparison report as string

##### `generate_recommendations(df: pd.DataFrame, use_case: Optional[str] = None, constraints: Optional[Dict] = None) -> str`
Generates model recommendations.
- **Parameters**:
  - `df`: DataFrame with leaderboard data
  - `use_case`: Description of intended use case (optional)
  - `constraints`: Dictionary of constraints (optional)
    - Example: `{'open_only': True, 'min_mmlu': 0.5}`
- **Returns**: Recommendations report as string

##### `quick_insights(df: pd.DataFrame) -> Dict[str, str]`
Generates all insights at once.
- **Parameters**:
  - `df`: DataFrame with leaderboard data
- **Returns**: Dictionary with keys: 'trends', 'top_models', 'recommendations'

### `setup_ai_insights(df: pd.DataFrame)`

Streamlit UI component for AI Insights.
- **Parameters**:
  - `df`: DataFrame with leaderboard data
- Displays interactive UI for selecting and running analyses

## Example Workflows

### Workflow 1: Quick Analysis
1. Open the Streamlit app
2. Enter your OpenAI API key
3. Select "Quick Insights (All)"
4. Click "Generate All Insights"
5. Review comprehensive analysis

### Workflow 2: Specific Model Comparison
1. Open the Streamlit app
2. Enter your OpenAI API key
3. Select "Model Comparison"
4. Choose 2-5 models from the multiselect
5. Click "Compare Models"
6. Review detailed comparison

### Workflow 3: Custom Recommendations
1. Open the Streamlit app
2. Enter your OpenAI API key
3. Select "Recommendations"
4. Describe your use case
5. Set constraints (e.g., open source only)
6. Click "Get Recommendations"
7. Review personalized suggestions

## Design Decisions

### Why CrewAI?
- **Multi-agent architecture**: Different aspects of analysis benefit from specialized agents
- **Sequential processing**: Allows agents to build on each other's findings
- **Delegation support**: Insights Generator can delegate to other agents when needed
- **Structured workflow**: Clear separation of concerns

### Why Optional Feature?
- **No breaking changes**: Existing functionality remains unchanged
- **API key required**: Users opt-in by providing their OpenAI API key
- **Additional dependencies**: Only installed if needed
- **Performance**: Analysis can take time, not forced on all users

### Technology Choices
- **GPT-4**: More sophisticated analysis requires advanced reasoning
- **Temperature 0.7**: Balance between creativity and consistency
- **Sequential process**: Ensures logical flow from analysis to recommendations

## Limitations

1. **API Costs**: Using GPT-4 incurs OpenAI API costs
2. **Processing Time**: Analysis can take 1-3 minutes depending on complexity
3. **Data Dependency**: Quality of insights depends on leaderboard data completeness
4. **API Key Required**: Users must have and trust the app with their API key

## Future Enhancements

Potential improvements for future versions:

1. **Caching**: Cache analysis results to reduce API calls and costs
2. **Model Options**: Support for other LLMs (Claude, local models)
3. **Visualizations**: Add charts and graphs to complement text analysis
4. **Export**: Allow exporting insights as PDF or markdown
5. **Custom Benchmarks**: Let users define custom benchmark weights
6. **Historical Analysis**: Track leaderboard changes over time
7. **Batch Processing**: Analyze multiple scenarios at once

## Security Considerations

- **API Keys**: Never commit API keys to version control
- **Input Validation**: All user inputs are validated before processing
- **Error Handling**: Graceful degradation if API calls fail
- **Rate Limiting**: Consider implementing rate limiting for production use

## Contributing

To enhance the AI Insights feature:

1. **Add New Agent**: Create specialized agents for specific analysis tasks
2. **Improve Prompts**: Refine agent backstories and task descriptions
3. **Add Features**: Implement new analysis types (e.g., cost analysis)
4. **Optimize Performance**: Improve caching and reduce API calls
5. **Enhance UI**: Improve the Streamlit interface

## Support

For issues or questions:
- Check existing leaderboard data format requirements
- Ensure OpenAI API key is valid and has sufficient credits
- Review error messages for specific guidance
- Verify DataFrame contains expected columns

## License

This feature maintains the same license as the main LLM Leaderboard project.

---

**Note**: This is an experimental feature designed to demonstrate CrewAI integration. The quality of insights depends on the underlying LLM (GPT-4) and the completeness of leaderboard data.
