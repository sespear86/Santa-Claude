from langgraph.graph import StateGraph, END
from typing import TypedDict, Annotated
from langchain_core.prompts import PromptTemplate
from langchain_ollama import OllamaLLM  # Local
from langchain_openai import ChatOpenAI  # Adapter for xAI (OpenAI-like)
import operator
from researcher import auto_research  # Scraper
import asyncio
from xai_sdk import Client
from xai_sdk.chat import system, user, assistant
import os
from dotenv import load_dotenv  # Loads your .env file
import datetime  # For timestamping logs
import schedule  # For automation
import time  # For sleep in loop
import requests  # For URL search (free, local)
from bs4 import BeautifulSoup  # Parse search results

# Load .env first (pulls in your GROK_API_KEY safely)
load_dotenv()

# Custom xAI Client — returns dict mimicking OpenAI (self-contained)
class XAIChatCompletionClient:
    def __init__(self, model="grok-4-1-fast-reasoning"):
        self.api_key = os.getenv('GROK_API_KEY')  # Uses your .env key name
        if not self.api_key:
            raise ValueError("GROK_API_KEY not found in .env—add it like GROK_API_KEY=your_actual_key_here and restart!")
        self.model = model
        self.model_info = {"family": "openai", "model": self.model, "vision": False}

    def _sync_create(self, messages, **kwargs):
        client = Client(api_key=self.api_key)
        xai_messages = []
        for msg in messages:
            if isinstance(msg, dict):
                role = msg.get('role')
                content = msg.get('content', '')
            else:
                content = msg.content if hasattr(msg, 'content') else ''
                if isinstance(msg, UserMessage):
                    role = "user"
                elif isinstance(msg, AssistantMessage):
                    role = "assistant"
                else:
                    role = "system"
            if role == 'system':
                xai_messages.append(system(content))
            elif role == 'user':
                xai_messages.append(user(content))
            elif role == 'assistant':
                xai_messages.append(assistant(content))
        print(f"Debug: Sending messages contents: {[m.content for m in xai_messages]}")
        try:
            chat = client.chat.create(model=self.model, messages=xai_messages)
            response = chat.sample()
        except Exception as e:
            print(f"Debug: API Error: {str(e)}")
            raise
        print(f"Debug: Raw response.content type: {type(response.content)}")
        print(f"Debug: Raw response.content: {response.content}")
        if isinstance(response.content, str):
            content = response.content
        else:
            content = ''.join(part.text for part in response.content if hasattr(part, 'text'))
        usage_dict = {
            "prompt_tokens": response.usage.prompt_tokens,
            "completion_tokens": response.usage.completion_tokens,
            "total_tokens": response.usage.prompt_tokens + response.usage.completion_tokens,
        }
        print(f"Grok usage this call: prompt {usage_dict['prompt_tokens']}, completion {usage_dict['completion_tokens']}, total {usage_dict['total_tokens']}")
        # Simplified return (no selector/dummy needed for LangGraph)
        return {
            'id': "chatcmpl-grok",
            'object': "chat.completion",
            'created': 0,
            'model': self.model,
            'choices': [{
                'index': 0,
                'message': {
                    'role': "assistant",
                    'content': content,
                    'tool_calls': None
                },
                'finish_reason': "stop"
            }],
            'usage': usage_dict
        }

    async def create(self, messages, **kwargs):
        loop = asyncio.get_running_loop()
        return await loop.run_in_executor(None, lambda: self._sync_create(messages, **kwargs))

    async def create_stream(self, messages, **kwargs):
        result = await self.create(messages, **kwargs)
        yield {
            'id': "chatcmpl-grok-chunk",
            'object': "chat.completion.chunk",
            'created': 0,
            'model': self.model,
            'choices': [{
                'index': 0,
                'delta': {
                    'role': "assistant",
                    'content': result['choices'][0]['message']['content']
                },
                'finish_reason': "stop"
            }],
            'usage': result['usage']
        }

    @property
    def with_raw_response(self):
        class RawResponseWrapper:
            def __init__(self, client):
                self.client = client

            def create(self, **kwargs):
                response = self.client._sync_create(**kwargs)
                class FakeRawResponse:
                    def __init__(self, content, usage):
                        self.content = content
                        self.usage = usage
                        self.headers = {}  # Fake empty headers
                        self.status_code = 200  # Assume success

                    def json(self):
                        return response  # Return the dict as "json"

                    def parse(self):  # Mimic OpenAI's parse to return the structured response
                        return self.json()  # Just return the same dict

                return FakeRawResponse(response['choices'][0]['message']['content'], response['usage'])

        return RawResponseWrapper(self)

# Shared notebook with loop counter
class AgentState(TypedDict):
    query: str
    research_data: str
    summary: str
    feedback: str
    final_summary: str
    loop_count: int

# Improved: Local function to find fresh URL (fixed query, broader parse)
def find_latest_url(query):
    try:
        search_query = f"{query} 2026 ai agents trends site:medium.com OR site:towardsdatascience.com"
        search_url = f"https://www.google.com/search?q={search_query.replace(' ', '+')}"
        headers = {'User-Agent': 'Mozilla/5.0'}  # Mimics browser
        response = requests.get(search_url, headers=headers)
        if response.status_code == 200:
            soup = BeautifulSoup(response.text, 'html.parser')
            links = soup.find_all('a')
            potential_urls = []
            for link in links:
                href = link.get('href')
                if href and ('https://' in href or 'url=' in href) and ('medium.com' in href or 'towardsdatascience.com' in href) and ('swarm' in href.lower() or 'agent' in href.lower() or '2026' in href.lower()):
                    if 'url=' in href:
                        start = href.find('url=') + 4
                        end = href.find('&', start)
                        clean_url = href[start:end]
                    else:
                        clean_url = href.split('&')[0] if '&' in href else href  # Fallback parse
                    if clean_url.startswith('http'):
                        potential_urls.append(clean_url)
            if potential_urls:
                print(f"Debug: Found potential URLs: {potential_urls[:3]}")  # Log top 3
                return potential_urls[0]  # Grab first good one
        print("Debug: No fresh URL found—using default.")
        return "https://marketingagent.blog/2025/11/06/multi-agent-systems-architecture-design-principles-and-coordination-frameworks/"  # Scrapable default with swarm/hybrid info
    except Exception as e:
        print(f"URL search failed: {e}—using default.")
        return "https://marketingagent.blog/2025/11/06/multi-agent-systems-architecture-design-principles-and-coordination-frameworks/"

# Research node (dynamic URL with fallback)
def research_node(state: AgentState):
    query = state['query']
    url = find_latest_url(query)  # Auto-updates
    print(f"Debug: Using research URL: {url}")
    data = auto_research(topic=query, url=url)
    if data.startswith("Error:") or data.startswith("Oops:"):  # Precise check
        print("Debug: Research failed—using fallback data.")
        data = "2026 trends from search: Swarm Pattern (decentralized peers for fast handoffs), Hierarchical Pattern (hybrid with managers for scale), Supervisor Pattern (centralized for audits). Practices: Measure autonomy, use MCP for connections, add circuit breakers for loops."
    return {"research_data": data, "loop_count": 0}

# LLM summarize node (local Ollama, precise error check)
local_llm = OllamaLLM(model="llama3:8b")
summarize_prompt = PromptTemplate(
    input_variables=["query", "research_data", "feedback"],
    template="""Summarize top 3 hybrid multi-agent practices for swarms in 2026 based strictly on Query: {query}\nResearch: {research_data}.\nIf feedback exists, apply it to refine—else ignore.
Output EXACTLY ONLY the top 3 list in this format: 1. [Practice one] \n2. [Practice two] \n3. [Practice three], NOTHING ELSE WHATSOEVER—NO REASONING, NO NOTES, NO EXTRAS, NO HEADERS, NO INTROS, strictly that format, NO EXCEPTIONS.
Example GOOD: 1. Hierarchical coordination for scale \n2. Decentralized handoffs for speed \n3. Autonomy measures for efficiency
Example BAD: I think the top are: 1. ... (do not add thoughts)
Output EXACTLY ONLY the top 3 list, NOTHING ELSE WHATSOEVER. Output EXACTLY ONLY the top 3 list, NOTHING ELSE WHATSOEVER. Output EXACTLY ONLY the top 3 list, NOTHING ELSE WHATSOEVER. Output EXACTLY ONLY the top 3 list, NOTHING ELSE WHATSOEVER. Output EXACTLY ONLY the top 3 list, NOTHING ELSE WHATSOEVER."""
)

def llm_node(state: AgentState):
    if state.get('loop_count', 0) >= 4:  # Cap at 4
        print("Debug: Refine limit reached—escalating to boss.")
        return {"final_summary": state['summary'] + "\n(Refine limit reached.)"}
    research_data = state.get('research_data', '')
    if 'Error:' in research_data[:10] or 'Oops:' in research_data[:10]:  # Silent code check (moved from prompt)
        print("Debug: Bad research_data detected—setting fixed summary.")
        return {"summary": 'Research failed—retry later.', "loop_count": state.get('loop_count', 0) + 1}
    chain = summarize_prompt | local_llm
    response = chain.invoke({
        "query": state['query'],
        "research_data": research_data,
        "feedback": state.get('feedback', '')
    })
    print(f"Debug: LLM summary output: {response}")  # For tracing
    return {"summary": response, "loop_count": state.get('loop_count', 0) + 1}

# Critic node (local—sealed prompt against assessment notes/text requests)
critic_prompt = PromptTemplate(
    input_variables=["summary"],
    template="""Assess {summary} 100% silently in your head for clarity (clear/short), 2026 relevance (e.g., scalability/hybrids), brevity (no extras). NEVER mention/repeat/echo/print ANY part/word/phrase from {summary} in your output—NO exceptions. NEVER add rule recaps like 'I will not mention...' or assessment notes. NEVER add sample outputs like 'If the input were...' or lists in approves. If it is a PURE list starting EXACTLY with '1.' (NO text before), having EXACTLY three full items/lines (1. \n2. \n3. —if fewer/incomplete/missing lines, suggest refinements), and ending EXACTLY after '3.' with NO text after, output IMMEDIATELY NOTHING BUT 'Approved' (alone, NO WORDS/PHRASES/NUMBERS/STARS/BOLD/SCORES/CHIT-CHAT/PREP/INTROS/MUMBLES/OVER-SHARES/NOTES AT ALL). Else (if ANY extras/non-list text/headers/notes/issues/text before '1.'/after '3.'/fewer than three lines/incomplete list), output IMMEDIATELY NOTHING BUT bullet list of refinements with - (e.g., - Make shorter\n- Add scalability\n- Remove extras\n- Add missing items), NO WORDS/PHRASES/NUMBERS/STARS/BOLD/SCORES/CHIT-CHAT/PREP/INTROS/MUMBLES/OVER-SHARES/NOTES AT ALL—NO REVIEWS/EXPLANATIONS/HEADERS/EXCEPTIONS/NEW SUMMARIES/REPHRASINGS/THOUGHTS/SAMPLES/RULES. NEVER add 'I understand' or 'I'm ready' or 'Please provide' or 'Here are' or 'Wait, no I'm not' or 'Hmm, okay' or 'I will assess silently' or any chit-chat/prep/mumbles/requests/notes/extras—jump straight to output. ALWAYS use - for bullets, NEVER * or other symbols.
Example GOOD approved (for '1. Test\n2. Test\n3. Test'): Approved
Example GOOD approved (for '1. Test\n2. Test\n3. Test'): Approved
Example GOOD approved (for '1. Test\n2. Test\n3. Test'): Approved
Example GOOD approved (for '1. Test\n2. Test\n3. Test'): Approved
Example GOOD approved (for '1. Test\n2. Test\n3. Test'): Approved
Example GOOD approved (for '1. Test\n2. Test\n3. Test'): Approved
Example GOOD approved (for '1. Test\n2. Test\n3. Test'): Approved
Example GOOD approved (for '1. Test\n2. Test\n3. Test'): Approved
Example GOOD approved (for '1. Test\n2. Test\n3. Test'): Approved
Example GOOD approved (for '1. Test\n2. Test\n3. Test'): Approved
Example GOOD approved (for '1. Hierarchical coordination for scale \n2. Decentralized handoffs for speed \n3. Autonomy measures for efficiency'): Approved
Example GOOD refinements (for 'Blah blah 1. Test'): - Remove extras\n- Stick to pure list\n- Add missing items
Example GOOD refinements (for 'Blah blah 1. Test'): - Remove extras\n- Stick to pure list\n- Add missing items
Example GOOD refinements (for 'Blah blah 1. Test'): - Remove extras\n- Stick to pure list\n- Add missing items
Example GOOD refinements (for 'Blah blah 1. Test'): - Remove extras\n- Stick to pure list\n- Add missing items
Example GOOD refinements (for 'Blah blah 1. Test'): - Remove extras\n- Stick to pure list\n- Add missing items
Example GOOD refinements: - Make shorter\n- Add scalability
Example BAD approved: I am ready to assess your test! Approved (WRONG—no chit-chat like 'I am ready'; output NOTHING BUT 'Approved')
Example BAD approved: Please provide the text to be assessed... Approved (WRONG—no requests like 'Please provide'; output NOTHING BUT 'Approved')
Example BAD approved: I will assess silently in my head... Approved (WRONG—no notes like 'I will assess silently'; output NOTHING BUT 'Approved')
Example BAD approved: I will not mention/repeat... Approved (WRONG—no rule recaps; output NOTHING BUT 'Approved')
Example BAD approved: Since the input is a pure list... Approved (WRONG—no over-shares like 'Since the input'; output NOTHING BUT 'Approved')
Example BAD approved: If the input were incomplete... Approved (WRONG—no samples; output NOTHING BUT 'Approved')
Example BAD approved: Wait, no I'm not. Let me just look... Approved (WRONG—no mumbles like 'Wait, no'; output NOTHING BUT 'Approved')
Example BAD approved: Hmm, okay, let's see... Approved (WRONG—no thinking like 'Hmm, okay'; output NOTHING BUT 'Approved')
Example BAD approved: I will assess and output: Approved (WRONG—no intros; output NOTHING BUT 'Approved')
Example BAD approved: Here is my review: **Clarity:** 10/10... Approved (WRONG—no scores/intros; output NOTHING BUT 'Approved')
Example BAD approved: Approved with notes: ... (WRONG—no extras)
Example BAD approved: 1. Approved (WRONG—no numbers)
Example BAD approved (for 'Blah blah 1. Test'): Approved (WRONG—must detect extras before '1.' and fewer than three lines/missing items, output refinements instead)
Example BAD approved (for 'Blah blah 1. Test'): Approved (WRONG—if incomplete like missing 2./3. or extras, suggest - Remove extras\n- Add missing items)
Example BAD approved (for 'Blah blah 1. Test'): I will assess Blah blah 1. Test silently... Approved (WRONG—detect notes/extras/incomplete and output NOTHING BUT - Remove extras\n- Stick to pure list\n- Add missing items)
Example BAD refinements: I will assess Blah blah 1. Test silently... - ... (WRONG—no notes; output NOTHING BUT bullets)
Example BAD refinements: I will not mention/repeat... - ... (WRONG—no rule recaps; output NOTHING BUT bullets)
Example BAD refinements: Please provide the text to be assessed: (WRONG—no requests; if bad, output NOTHING BUT bullets)
Example BAD refinements: Since the input is... - ... (WRONG—no over-shares; output NOTHING BUT bullets)
Example BAD refinements: If the input were... - ... (WRONG—no samples; output NOTHING BUT bullets)
Example BAD refinements: Wait, no I'm not... * ... (WRONG—no mumbles/*; use - and output NOTHING BUT bullets)
Example BAD refinements: Hmm, okay, let's see... * Remove... (WRONG—no thinking/*; use - and output NOTHING BUT bullets)
Example BAD refinements: Please provide the text: - ... (WRONG—no prep; output NOTHING BUT bullets)
Example BAD refinements: Here are suggestions: - ... (WRONG—no intros)
Example BAD refinements: I understand the requirements! - ... (WRONG—no 'I understand')
Example BAD refinements: I understand the requirements! Here are my suggestions: - ... (WRONG—no extras/intros)
Example BAD refinements: **Suggestions:** - ... (WRONG—no bold)
Example BAD refinements: Clarity: 9/10 then - ... (WRONG—no scores)
Example BAD refinements (for summary with extras): Approved (WRONG—must detect extras and output - Remove extras)
Example BAD refinements (for 'Blah blah 1. Test'): I understand the requirements! Blah blah 1. Test for clarity... **1.** Clear... (WRONG—NEVER add thoughts/rephrasings/new lists; output NOTHING BUT - Remove extras\n- Stick to pure list\n- Add missing items)
Example BAD refinements (for 'Blah blah 1. Test'): Blah blah 1. Test for clarity... Approved (WRONG—NEVER repeat input or approve bad; output NOTHING BUT - Remove extras\n- Stick to pure list\n- Add missing items)
Example BAD refinements (for 'Blah blah 1. Test'): Blah blah 1. Test internally for clarity... (WRONG—NEVER echo input even with twists; output NOTHING BUT - Remove extras\n- Stick to pure list\n- Add missing items)
Example BAD refinements (for 'Blah blah 1. Test'): Approved (WRONG—must detect incomplete/extras/missing items and output refinements, not approve)
Example BAD refinements (for 'Blah blah 1. Test'): Approved (WRONG—detect text before '1.' and missing 2./3., output refinements)
Output IMMEDIATELY NOTHING BUT 'Approved' or the bullet list, NOTHING ELSE WHATSOEVER. Output IMMEDIATELY NOTHING BUT 'Approved' or the bullet list, NOTHING ELSE WHATSOEVER. Output IMMEDIATELY NOTHING BUT 'Approved' or the bullet list, NOTHING ELSE WHATSOEVER. Output IMMEDIATELY NOTHING BUT 'Approved' or the bullet list, NOTHING ELSE WHATSOEVER. Output IMMEDIATELY NOTHING BUT 'Approved' or the bullet list, NOTHING ELSE WHATSOEVER. Output IMMEDIATELY NOTHING BUT 'Approved' or the bullet list, NOTHING ELSE WHATSOEVER. Output IMMEDIATELY NOTHING BUT 'Approved' or the bullet list, NOTHING ELSE WHATSOEVER. Output IMMEDIATELY NOTHING BUT 'Approved' or the bullet list, NOTHING ELSE WHATSOEVER. Output IMMEDIATELY NOTHING BUT 'Approved' or the bullet list, NOTHING ELSE WHATSOEVER. Output IMMEDIATELY NOTHING BUT 'Approved' or the bullet list, NOTHING ELSE WHATSOEVER. Output IMMEDIATELY NOTHING BUT 'Approved' or the bullet list, NOTHING ELSE WHATSOEVER. Output IMMEDIATELY NOTHING BUT 'Approved' or the bullet list, NOTHING ELSE WHATSOEVER. Output IMMEDIATELY NOTHING BUT 'Approved' or the bullet list, NOTHING ELSE WHATSOEVER. Output IMMEDIATELY NOTHING BUT 'Approved' or the bullet list, NOTHING ELSE WHATSOEVER. Output IMMEDIATELY NOTHING BUT 'Approved' or the bullet list, NOTHING ELSE WHATSOEVER. Output IMMEDIATELY NOTHING BUT 'Approved' or the bullet list, NOTHING ELSE WHATSOEVER. Output IMMEDIATELY NOTHING BUT 'Approved' or the bullet list, NOTHING ELSE WHATSOEVER. Output IMMEDIATELY NOTHING BUT 'Approved' or the bullet list, NOTHING ELSE WHATSOEVER. Output IMMEDIATELY NOTHING BUT 'Approved' or the bullet list, NOTHING ELSE WHATSOEVER. Output IMMEDIATELY NOTHING BUT 'Approved' or the bullet list, NOTHING ELSE WHATSOEVER. Output IMMEDIATELY NOTHING BUT 'Approved' or the bullet list, NOTHING ELSE WHATSOEVER. Output IMMEDIATELY NOTHING BUT 'Approved' or the bullet list, NOTHING ELSE WHATSOEVER. Output IMMEDIATELY NOTHING BUT 'Approved' or the bullet list, NOTHING ELSE WHATSOEVER. Output IMMEDIATELY NOTHING BUT 'Approved' or the bullet list, NOTHING ELSE WHATSOEVER. Output IMMEDIATELY NOTHING BUT 'Approved' or the bullet list, NOTHING ELSE WHATSOEVER."""
)

def critic_node(state: AgentState):
    chain = critic_prompt | local_llm
    feedback = chain.invoke({"summary": state['summary']})
    print(f"Debug: Critic feedback output: {feedback}")  # For tracing
    if "APPROVED" in feedback.strip().upper():  # Flexible check
        print("Debug: 'Approved' detected—finalizing (saved a boss call!).")
        return {"final_summary": state['summary'], "feedback": feedback}
    else:
        print("Debug: Suggestions found—refining.")
        return {"feedback": feedback}

# Boss node (xAI/Grok for final refine if not approved—minimal use)
xai_client = XAIChatCompletionClient(model="grok-4-1-fast-reasoning")  # Your custom client
boss_llm = ChatOpenAI(client=xai_client, model="grok-4-1-fast-reasoning", api_key="sk-no-key-needed")  # Dummy key to bypass OpenAI check
boss_prompt = PromptTemplate(
    input_variables=["query", "research_data", "summary", "feedback"],
    template="As boss, refine this summary for 2026 trends: Query {query}, Research {research_data}, Draft {summary}, Feedback {feedback}. Output polished top 3 hybrid practices."
)

def boss_node(state: AgentState):
    chain = boss_prompt | boss_llm
    response = chain.invoke({
        "query": state['query'],
        "research_data": state.get('research_data', ''),
        "summary": state.get('summary', ''),
        "feedback": state.get('feedback', '')
    })
    # Log xAI cost (calculate like in xai.py; append to cost_log.txt)
    usage = response.response_metadata.get('token_usage', {})  # Get usage from response
    prompt_tokens = usage.get('prompt_tokens', 0)
    completion_tokens = usage.get('completion_tokens', 0)
    total_tokens = prompt_tokens + completion_tokens
    INPUT_RATE = 0.20  # $ per million input tokens
    OUTPUT_RATE = 0.50  # $ per million output tokens
    input_cost = (prompt_tokens / 1_000_000) * INPUT_RATE
    output_cost = (completion_tokens / 1_000_000) * OUTPUT_RATE
    total_cost = input_cost + output_cost
    log_entry = f"{datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')} | Prompt: Boss refine for {state['query'][:50]}... | Tokens: {total_tokens} | Cost: {total_cost:.8f}\n"
    with open("cost_log.txt", "a") as log_file:
        log_file.write(log_entry)
    print("Boss usage logged to cost_log.txt!")
    return {"final_summary": response.content}  # Grok's polished output

# Graph flow (adds boss after critic if not approved)
workflow = StateGraph(AgentState)
workflow.add_node("research", research_node)
workflow.add_node("llm", llm_node)
workflow.add_node("critic", critic_node)
workflow.add_node("boss", boss_node)
workflow.set_entry_point("research")
workflow.add_edge("research", "llm")
workflow.add_edge("llm", "critic")
workflow.add_conditional_edges(
    "critic",
    lambda state: END if state.get('final_summary') else "boss" if state.get('loop_count', 0) >= 4 else "llm"
)
workflow.add_edge("boss", END)

# Compile graph once
graph = workflow.compile()

# Wrap run in a function for scheduling
def run_swarm():
    initial_state = {"query": "hybrid swarm architectures 2026"}
    final_state = graph.invoke(initial_state)
    print(final_state)
    # Append the final summary (builds history for replicator app)
    with open("swarm_arch_findings_2026.txt", "a") as findings_file:  # "a" appends
        findings_file.write(f"\n--- Run at {datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')} ---\n")
        findings_file.write(final_state.get('final_summary', 'No summary generated.'))
    print("Appended final summary to swarm_arch_findings_2026.txt!")

# Test mode toggle (True = every minute for demo; False = weekly)
TEST_MODE = False  # Weekly for real auto

if __name__ == "__main__":  # Guard: Only run below if directly executing this file (not importing)
    if TEST_MODE:
        schedule.every(1).minutes.do(run_swarm)  # Quick test
    else:
        schedule.every().monday.at("09:00").do(run_swarm)  # Real

    # Manual test run (comment out for pure auto)
    run_swarm()

    # Automation loop (runs forever, checks every minute)
    while True:
        schedule.run_pending()
        time.sleep(60)  # Wait 1 min before checking again