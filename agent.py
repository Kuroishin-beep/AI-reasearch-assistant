import os
from typing import TypedDict
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langgraph.graph import StateGraph, END


#Load API keys
load_dotenv()

# STATE the shared memory of graph

class AgentState(TypedDict):
    question: str       # user question
    question_type: str  # either factual or opinion
    search_results: str #result from tavily
    answer: str         #final answer

# Create LLM 

llm = ChatOpenAI(
    model="openai/gpt-4o-mini",
    base_url="https://openrouter.ai/api/v1",
    api_key=os.environ.get("OPENROUTER_API_KEY"),
)

# NODE 1: Classify the question

def classify_node(state: AgentState) -> dict:
    """
    Reads the question and decides if it's factual or opinion.
    Returns only the fields we're updating.
    """
    prompt = (
        'Is the following question factual (requires real-world information) '
        'or opinion (can be answered with reasoning alone)?\n'
        'Reply with ONLY one word: factual or opinion.\n\n'
        f'Question: {state["question"]}'
    )

    result = llm.invoke(prompt)
    question_type = result.content.strip().lower()

    print(f' [classify] Type detected: {question_type}')
    return {"question_type": question_type}

# NODE 2: Search the web

def search_node(state: AgentState) -> dict:
    """
    Searches the web using Tavily and returns the top 3 results.
    Only runs for factual questions.
    """
    from tavily import TavilyClient

    client = TavilyClient(api_key=os.getenv('TAVILY_API_KEY'))
    response = client.search(state['question'], max_results=3)

    # Pull out the content from each result and join them
    results_text = '\n\n'.join([
        f'Source: {r["url"]}\n{r["content"]}'
        for r in response['results']
    ])

    print(f'  [search] Found {len(response["results"])} results')
    return {'search_results': results_text}

# NODE 3: Summarize the search results

def summarize_node(state: AgentState) -> dict:
    """
    Takes the raw search results and condenses them.
    This makes the final answer cleaner and more focused.
    """
    prompt = (
        f'Summarize the following search results in 3-5 sentences '
        f'that are relevant to answering this question: {state["question"]}\n\n'
        f'Search Results:\n{state["search_results"]}'
    )

    result = llm.invoke(prompt)
    print('  [summarize] Results condensed')
    return {'search_results': result.content}

# NODE 4: Generate the final answer

def answer_node(state: AgentState) -> dict:
    """
    Generates the final answer for the user.
    Uses search context if available, otherwise answers directly.
    """
    context = state.get('search_results', '')

    if context:
        prompt = (
            f'Answer the following question clearly and concisely.\n'
            f'Use the provided context to support your answer.\n\n'
            f'Question: {state["question"]}\n\n'
            f'Context:\n{context}'
        )
    else:
        # Opinion question — no search was done
        prompt = (
            f'Answer the following question with your best reasoning:\n'
            f'{state["question"]}'
        )

    result = llm.invoke(prompt)
    print('  [answer] Answer generated')
    return {'answer': result.content}

# ROUTER — conditional edge logic

def route_question(state: AgentState) -> str:
    """
    This function is called by LangGraph after the classify node.
    It returns a string that tells the graph which node to visit next.

    'search'  → go to search_node
    'answer'  → skip search, go directly to answer_node
    """
    if state['question_type'] == 'factual':
        return 'search'
    else:
        return 'answer'


# BUILD THE GRAPH

def build_graph():
    # Create the graph with your state class
    graph = StateGraph(AgentState)

    # ── Add Nodes ──
    # Each node is a name + the function that runs for it
    graph.add_node('classify', classify_node)
    graph.add_node('search', search_node)
    graph.add_node('summarize', summarize_node)
    graph.add_node('answer', answer_node)

    # ── Set Entry Point ──
    # This is the first node that runs
    graph.set_entry_point('classify')

    # ── Add Conditional Edge ──
    # After 'classify', call route_question() to decide what's next
    # The dict maps return values to node names
    graph.add_conditional_edges('classify', route_question, {
        'search': 'search',
        'answer': 'answer'
    })

    # ── Add Regular Edges ──
    # After search, always go to summarize
    graph.add_edge('search', 'summarize')
    # After summarize, always go to answer
    graph.add_edge('summarize', 'answer')
    # After answer, we are done
    graph.add_edge('answer', END)

    # Compile turns the graph definition into a runnable app
    return graph.compile()

app = build_graph()

def ask(question: str):
    print(f'\n Question: {question}')
    print('─' * 50)

    # Create initial state — empty fields get filled by nodes
    initial_state = {
        'question': question,
        'question_type': '',
        'search_results': '',
        'answer': ''
    }

    # Run the graph — it handles the rest
    result = app.invoke(initial_state)

    print('─' * 50)
    print(f'\n Answer:\n{result["answer"]}')
    return result

# Test it with both question types
if __name__ == '__main__':
    # Factual — will trigger web search
    ask('What is the current population of Tokyo?')

    # Opinion — will skip search
    ask('What is the best approach to learning programming?')
