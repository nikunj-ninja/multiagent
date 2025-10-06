from typing import TypedDict, Literal, Optional
from pydantic import BaseModel, Field
from langchain_core.output_parsers import JsonOutputParser
from langgraph.graph import StateGraph, END
from langchain_core.prompts import PromptTemplate
from langchain_google_genai import ChatGoogleGenerativeAI
from dotenv import load_dotenv
import os
from fastapi import FastAPI, Body, status
from fastapi.responses import JSONResponse
import uvicorn
load_dotenv()

import os
os.environ["GOOGLE_API_KEY"] = os.getenv("GOOGLE_API_KEY")

app = FastAPI(title="QuantAI")

# Define the state schema
class GraphState(TypedDict):
    topic: str
    content: Optional[str]
    blog: Optional[str]
    blog_feedback: Optional[str]
    blog_is_valid: Optional[bool]


# Agent A: Research
def agent_research(state: GraphState):
    try:
        prompt = """
        You are a research assistant. Given the topic below, fetch useful details, structure, facts, key points, sources, background.
        Topic: {topic}
        Return as plain text (or structured paragraphs).
        """

        research_prompt = PromptTemplate(
            template = prompt,
            input_variables=["topic"]
        )
        llm = ChatGoogleGenerativeAI(model="gemini-2.5-flash", temperature=0.0)
        chain = llm | research_prompt

        topic = state["topic"]
        print(f"Topic: {topic}")

        prompt_text = research_prompt.format_prompt(topic=topic).to_string()
        result = llm.invoke(prompt_text)
        content = result.content.strip()
        print("content length: ", len(content))
        return {**state, "content": content}
    except Exception as e:
        print(e)
        return {**state, "content": f"Error: {e}"}

# Agent B: Write Blog
def agent_write(state: GraphState):
    try:
        print("Agent B: Write Blog")
        prompt = """
            You are an expert blog writer with years of experience in content creation, SEO optimization, and audience engagement. Your task is to create a high-quality, engaging blog post based on the topic and content provided.

            **INPUT FORMAT:**
            - Topic: {topic}
            - Content/Key Points: {content}
            - feedback: {feedback} : if feedback is not none than consider it

            **YOUR TASK:**
            Transform the provided topic and content into a polished, professional blog post following these guidelines:

            **STRUCTURE:**
            1. **Compelling Headline**: Create an attention-grabbing, SEO-friendly title (50-60 characters)
            2. **Engaging Introduction**: Hook readers in the first 2-3 sentences, clearly state what they'll learn
            3. **Well-Organized Body**: 
            - Use clear subheadings (H2, H3)
            - Break content into digestible sections
            - Include 4-7 main sections depending on depth
            4. **Strong Conclusion**: Summarize key takeaways and include a call-to-action

            **WRITING STYLE:**
            - Tone: Professional yet conversational and accessible
            - Use short paragraphs (2-4 sentences max)
            - Include transition words for smooth flow
            - Write in active voice
            - Address the reader directly ("you" language)
            - Aim for 1200-2000 words for comprehensive coverage

            **CONTENT ENHANCEMENT:**
            - Add relevant examples, statistics, or case studies where appropriate
            - Include actionable tips or steps readers can implement
            - Use analogies or metaphors to explain complex concepts
            - Anticipate and answer common reader questions

            **SEO OPTIMIZATION:**
            - Naturally incorporate the main keyword 5-7 times
            - Use semantic keywords and related terms
            - Create descriptive, keyword-rich subheadings
            - Write a meta description (150-160 characters)

            **ENGAGEMENT ELEMENTS:**
            - Add 2-3 thought-provoking questions throughout
            - Include bullet points or numbered lists for scannability
            - Suggest visual elements (images, infographics, charts) where helpful
            - Create pull quotes from key insights

            **OUTPUT FORMAT:**
            Present the blog post in clean markdown format with:
            - Clear heading hierarchy
            - Proper formatting (bold, italics, lists)
            - A suggested meta description at the end
            - 3-5 relevant tags/categories

            Now, please provide the topic and content you'd like me to transform into a blog post.
        
        """

        research_prompt = PromptTemplate(
            template = prompt,
            input_variables=["topic","content","feedback"]
        )
        llm = ChatGoogleGenerativeAI(model="gemini-2.5-flash", temperature=0.6)
        chain = llm | research_prompt

        topic = state["topic"]
        feedback = state["blog_feedback"]
        content = state["content"]

        prompt_text = research_prompt.format_prompt(topic=topic, content=content, feedback=feedback).to_string()
        result = llm.invoke(prompt_text)
        blog = result.content.strip()
        return {**state, "blog": blog}
    except Exception as e:
        print(e)
        return {**state, "blog": f"Error: {e}"}

# Agent C: Review Blog
class JudgeEvaluation(BaseModel):
    blog_is_valid: bool = Field(
        description="Whether the blog is valid")
    blog_feedback: str = Field(
        description="Detailed explanation of the evaluation")
    
def agent_review(state: GraphState):
    try:
        print("Agent C: Review Blog")
        prompt = """
            You are an expert blog evaluator. Analyze the provided blog post and determine if it meets professional publication standards.

            Blog Post : {blog}

            **EVALUATION CRITERIA:**
            1. **Content Quality**: Accurate, valuable, and comprehensive information.
            2. **Structure**: Clear introduction, body, and conclusion with properly formatted headings.
            3. **Writing Style**: Professional tone, correct grammar, active voice, and smooth flow.
            4. **Engagement**: Compelling headline, relevant examples, and a clear call-to-action.
            5. **SEO**: Natural keyword usage and optimized headings.
            6. **Formatting**: Proper Markdown formatting, readable paragraphs, and visual clarity.

            **VALIDATION STANDARDS:**
            - **VALID**: Meets all minimum requirements; ready for publication (minor edits may be applied).
            - **NOT_VALID**: Has critical issues requiring substantial revision.

            **OUTPUT FORMAT (JSON ONLY):**
            {{
                "blog_is_valid": "valid" or "not_valid",
                "blog_feedback": "Comprehensive feedback covering content, structure, style, engagement, SEO, formatting, and length, with actionable suggestions for improvement."
            }}
            {format_instructions}
        """

        parser = JsonOutputParser(pydantic_object=JudgeEvaluation)
        research_prompt = PromptTemplate(
            template = prompt,
            input_variables=["blog"],
            partial_variables={
            "format_instructions": parser.get_format_instructions()}
        )
        llm = ChatGoogleGenerativeAI(model="gemini-2.5-flash", temperature=0)

        blog = state["blog"]

        prompt_text = research_prompt.format_prompt(
            blog=blog,
        ).to_string()

        result = llm.invoke(prompt_text)
        
        # Parse the JSON content from the AIMessage
        parsed_result = parser.parse(result.content)
        
        blog_is_valid = parsed_result['blog_is_valid']
        content = parsed_result['blog_feedback']

        print("blog_is_valid: ", blog_is_valid)
        print("blog_feedback: ", content)

        return {**state, "blog_is_valid": blog_is_valid, "blog_feedback": content}
    except Exception as e:
        print(e)
        return {**state, "blog_is_valid": False, "blog_feedback": f"Error: {e}"}

# Finalize: Write to Markdown
def finalize(state: GraphState):
    blog = state["blog"] 
    with open("blog.md", "w", encoding="utf-8") as f:
        f.write(blog)
    print(f"Markdown file is written to 'blog.md'")

def Blog_should_continue(state: GraphState) -> str:
    if not state["blog_is_valid"]:
        return "continue"
    else:
        return "end"

# Build the workflow
def build_graph():
    workflow = StateGraph(GraphState)
    workflow.add_node("research", agent_research)
    workflow.add_node("write", agent_write)
    workflow.add_node("review", agent_review)
    workflow.add_node("finalize", finalize)
    
    workflow.add_edge("research", "write")
    workflow.add_edge("write", "review")
    workflow.add_conditional_edges(
        "review",
        Blog_should_continue,
        {
            "continue": "write",
            "end": "finalize",
        }
    )

    workflow.add_edge("finalize", END)

    workflow.set_entry_point("research")

    return workflow.compile()

# Run the workflow
def run(query):

    topic = query

    workflow = build_graph()
    initial_state: GraphState = {
        "topic": topic,
        "content": None,
        "blog": None,
        "blog_feedback": None,
        "blog_is_valid": False
    }
    final_state = workflow.invoke(initial_state)

    result = final_state["blog"]
    print(result)
    return result
    # finalize(result)

class Query(BaseModel):
    query: str


@app.post("/create-blog")
def search_events(data: Query):
    """
    Search events near a given place name within a radius using static clustering.
    """
    try:
        result = run(data.query)
        return JSONResponse(
            status_code=status.HTTP_200_OK,
            content={
                "message": "Success",
                "data": result
            }
        )
    except Exception as e:
        return JSONResponse(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            content={
                "message": "Internal server error: " + str(e)
            }
        )

if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="0.0.0.0", port=8000)
