# AI Agent using LangChain, LangGraph & Ollama

## Project Overview

This project focuses on developing an intelligent AI Agent using **Python, LangChain, LangGraph, and Ollama**.

The AI Agent processes user queries, identifies the appropriate tools, executes tasks, and generates responses based on the results.

It demonstrates how AI agents can interact with custom tools to perform mathematical calculations and retrieve student information using a locally running Large Language Model (LLM).

## Technologies Used

- Python
- LangChain
- LangGraph
- Ollama
- Llama 3.2 (3B)
- Tool Calling
- Large Language Models (LLMs)

## Key Features

- AI Agent development using LangChain.
- Agent workflow orchestration using LangGraph.
- Local LLM integration with Ollama.
- Custom tool creation using the `@tool` decorator.
- Automatic tool selection based on user queries.
- Mathematical calculations using custom tools.
- Student information retrieval.
- Local AI execution without depending on paid cloud APIs.

## Available Tools

| Tool | Description |
|---|---|
| `add` | Performs addition of two numbers. |
| `multiply` | Performs multiplication of two numbers. |
| `get_student_marks` | Retrieves student marks based on the student's name. |

## How It Works

1. Initialize the local LLM using ChatOllama.
2. Define custom functions as tools using the `@tool` decorator.
3. Register the tools with the AI Agent.
4. Create the agent using LangChain's `create_agent()`.
5. Accept questions from the user.
6. Analyze the query and select the relevant tool.
7. Execute the selected tool and generate the final response.

## Installation and Setup

### Step 1: Install Required Libraries

```bash
pip install langchain langchain-ollama langgraph
```

### Step 2: Install Ollama

Download and install Ollama on your system.

### Step 3: Download the LLM Model

```bash
ollama pull llama3.2:3b
```

### Step 4: Run the Application

```bash
python Ai_Agent.py
```

## Sample Queries

### Addition

**Input:**
```text
What is 25 plus 15?
```

**Expected Output:**
```text
40
```

### Multiplication

**Input:**
```text
What is 25 multiplied by 4?
```

**Expected Output:**
```text
100
```

### Student Marks Retrieval

**Input:**
```text
What are Ram's marks?
```

**Expected Output:**
```text
Ram scored 85 marks.
```

## Learning Outcomes

- Understanding the fundamentals of AI Agent architecture.
- Exploring LangChain and LangGraph.
- Developing custom tools for AI agents.
- Understanding tool calling and execution.
- Integrating locally hosted LLMs using Ollama.
- Learning how agents process queries and perform tasks.

## Future Enhancements

- Integration of additional custom tools.
- Support for more complex user queries.
- Improved agent workflow management.
- Integration with external APIs.
- Enhanced error handling and response processing.

## GitHub Repository

(https://github.com/kavya123-arch/AI-agent)


*Developed as a hands-on project to explore AI Agents, tool integration, LangChain, LangGraph, and local LLM execution.*
