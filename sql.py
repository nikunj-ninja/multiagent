from typing import TypedDict, Optional, List
from langgraph.graph import StateGraph, END
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.messages import HumanMessage
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import os
import re
from dotenv import load_dotenv
import os
import uvicorn
load_dotenv()

import os
os.environ["GOOGLE_API_KEY"] = os.getenv("GOOGLE_API_KEY")

# FastAPI app
app = FastAPI(
    title="Natural Language to SQL API",
    description="Convert natural language queries to SQL using Gemini and LangGraph",
    version="1.0.0"
)

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Define the state
class GraphState(TypedDict):
    natural_language_query: str
    inferred_schema: str
    sql_query: str
    validation_result: str
    error_message: str
    iteration_count: int

# Initialize Gemini LLM
llm = ChatGoogleGenerativeAI(
    model="gemini-2.5-flash",
    temperature=0,
    convert_system_message_to_human=True
)

# LangGraph functions
def infer_schema(state: GraphState) -> GraphState:
    """Infer database schema from natural language query"""
    
    prompt = f"""Analyze this natural language query and extract the database information:

Query: "{state['natural_language_query']}"

Identify:
1. Table names mentioned (e.g., "user", "orders", "products")
2. Column names or fields mentioned (e.g., "id", "name", "email")
3. Any relationships or joins implied

Provide a simple schema in this format:
Tables:
- table_name (column1, column2, column3, ...)

If specific columns aren't mentioned, infer common columns for that table type.
Be concise and only include what's relevant to the query.

Schema:"""
    
    messages = [HumanMessage(content=prompt)]
    
    try:
        response = llm.invoke(messages)
        inferred_schema = response.content.strip()
        
        return {
            **state,
            "inferred_schema": inferred_schema,
            "iteration_count": state.get("iteration_count", 0)
        }
    except Exception as e:
        return {
            **state,
            "inferred_schema": "Could not infer schema",
            "error_message": str(e),
            "iteration_count": state.get("iteration_count", 0)
        }

def generate_sql(state: GraphState) -> GraphState:
    """Generate SQL query from natural language"""
    
    prompt = f"""You are an expert SQL query generator.

User Request: {state['natural_language_query']}

Inferred Schema: {state.get('inferred_schema', 'Not provided')}

Generate a valid SQL query based on the user's request.
Important:
- Use the exact table and column names mentioned by the user
- If user says "user table" or "user", use table name "user"
- If user mentions "user id 1", create condition WHERE id = 1
- Return ONLY the SQL query without any explanation or markdown formatting

SQL Query:"""
    
    messages = [HumanMessage(content=prompt)]
    
    try:
        response = llm.invoke(messages)
        sql_query = response.content.strip()
        
        # Clean up any markdown formatting
        if sql_query.startswith("```sql"):
            sql_query = sql_query.split("```sql")[1].split("```")[0].strip()
        elif sql_query.startswith("```"):
            sql_query = sql_query.split("```")[1].split("```")[0].strip()
        
        return {
            **state,
            "sql_query": sql_query,
            "iteration_count": state.get("iteration_count", 0) + 1
        }
    except Exception as e:
        return {
            **state,
            "error_message": str(e),
            "iteration_count": state.get("iteration_count", 0) + 1
        }

def validate_sql(state: GraphState) -> GraphState:
    """Validate the generated SQL query"""
    
    if state.get("error_message"):
        return state
    
    prompt = f"""You are a SQL validator. 

Original Request: {state['natural_language_query']}
Generated SQL Query: {state['sql_query']}

Check if:
1. The SQL syntax is correct
2. The table and column names match what the user mentioned
3. The query logic matches the user's intent

Respond with either:
- "VALID" if the query is correct
- "INVALID: [specific error message]" if there are issues

Your response:"""
    
    messages = [HumanMessage(content=prompt)]
    
    try:
        response = llm.invoke(messages)
        validation_result = response.content.strip()
        
        return {
            **state,
            "validation_result": validation_result
        }
    except Exception as e:
        return {
            **state,
            "validation_result": f"INVALID: Validation error - {str(e)}"
        }

def fix_sql(state: GraphState) -> GraphState:
    """Fix the SQL query based on validation errors"""
    
    prompt = f"""You are an expert SQL query fixer.

Original Request: {state['natural_language_query']}
Previous SQL Query: {state['sql_query']}
Validation Error: {state['validation_result']}

Generate a corrected SQL query that:
1. Addresses the validation error
2. Uses the exact table/column names the user mentioned
3. Matches the user's intent

Return ONLY the SQL query without explanation.

Corrected SQL Query:"""
    
    messages = [HumanMessage(content=prompt)]
    
    try:
        response = llm.invoke(messages)
        sql_query = response.content.strip()
        
        # Clean up markdown
        if sql_query.startswith("```sql"):
            sql_query = sql_query.split("```sql")[1].split("```")[0].strip()
        elif sql_query.startswith("```"):
            sql_query = sql_query.split("```")[1].split("```")[0].strip()
        
        return {
            **state,
            "sql_query": sql_query
        }
    except Exception as e:
        return {
            **state,
            "error_message": str(e)
        }

def should_continue(state: GraphState) -> str:
    """Determine whether to continue fixing or end"""
    
    if state.get("error_message"):
        return "end"
    
    if state.get('validation_result', '').startswith("VALID"):
        return "end"
    elif state['iteration_count'] >= 3:
        return "end"
    else:
        return "fix"

# Build the graph
workflow = StateGraph(GraphState)
workflow.add_node("infer_schema", infer_schema)
workflow.add_node("generate_sql", generate_sql)
workflow.add_node("validate_sql", validate_sql)
workflow.add_node("fix_sql", fix_sql)
workflow.set_entry_point("infer_schema")
workflow.add_edge("infer_schema", "generate_sql")
workflow.add_edge("generate_sql", "validate_sql")
workflow.add_conditional_edges(
    "validate_sql",
    should_continue,
    {
        "end": END,
        "fix": "fix_sql"
    }
)
workflow.add_edge("fix_sql", "validate_sql")
graph_app = workflow.compile()

# Pydantic models for API
class SQLQueryRequest(BaseModel):
    query: str
    
    class Config:
        json_schema_extra = {
            "example": {
                "query": "I want to find user id 1 and my db name is user"
            }
        }

class SQLQueryResponse(BaseModel):
    natural_language_query: str
    inferred_schema: str
    generated_sql: str
    validation_status: str
    is_valid: bool
    iterations: int
    error: Optional[str] = None

# API Endpoints
@app.get("/")
async def root():
    """Root endpoint with API information"""
    return {
        "message": "Natural Language to SQL API",
        "version": "1.0.0",
        "description": "Just describe what you want in natural language!",
        "examples": [
            "I want to find user id 1 and my db name is user",
            "Get all orders from orders table where status is pending",
            "Show me products with price greater than 100 from products table"
        ],
        "endpoints": {
            "POST /generate-sql": "Convert natural language to SQL",
            "GET /health": "Health check"
        }
    }

@app.post("/generate-sql", response_model=SQLQueryResponse)
async def generate_sql_query(request: SQLQueryRequest):
    """
    Generate SQL query from natural language
    
    Just describe what you want in plain English!
    
    Examples:
    - "I want to find user id 1 and my db name is user"
    - "Get all products where price is greater than 50 from products table"
    - "Show me orders from customer id 5 in orders table"
    """
    
    # Check if API key is set
    if not os.getenv("GOOGLE_API_KEY"):
        raise HTTPException(
            status_code=500,
            detail="GOOGLE_API_KEY environment variable not set"
        )
    
    try:
        # Prepare initial state
        initial_state = {
            "natural_language_query": request.query,
            "iteration_count": 0,
            "inferred_schema": "",
            "sql_query": "",
            "validation_result": "",
            "error_message": ""
        }
        
        # Run the graph
        result = graph_app.invoke(initial_state)
        
        # Prepare response
        is_valid = result.get('validation_result', '').startswith("VALID")
        
        return SQLQueryResponse(
            natural_language_query=result['natural_language_query'],
            inferred_schema=result.get('inferred_schema', ''),
            generated_sql=result.get('sql_query', ''),
            validation_status=result.get('validation_result', 'Unknown'),
            is_valid=is_valid,
            iterations=result['iteration_count'],
            error=result.get('error_message') if result.get('error_message') else None
        )
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error processing request: {str(e)}")

# Run with: uvicorn filename:app --reload
if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)