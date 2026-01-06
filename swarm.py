import asyncio  
from autogen_agentchat.agents import AssistantAgent  
from autogen_agentchat.teams import SelectorGroupChat  
from autogen_agentchat.conditions import MaxMessageTermination, TextMentionTermination  
from autogen_ext.models.ollama import OllamaChatCompletionClient  
from xai_sdk import Client  
from xai_sdk.chat import system, user, assistant  
import os  
from researcher import auto_research  # Your web scraper tool  
from autogen_core.models import AssistantMessage, UserMessage  

# Dummy response class to mimic object with .content for selectors  
class DummyResponse:  
    def __init__(self, content: str):  
        self.content = content  

# Custom selector to handle dict or object responses  
class CustomSelectorGroupChat(SelectorGroupChat):  
    async def _select_speaker(self, roles, participants, max_attempts):  
        # Modified to handle dict or object for content  
        messages = self._build_selection_messages(roles)  
        for attempt in range(max_attempts):  
            response = await self.model_client.create(messages=messages)  
            # Handle dict or object for content  
            if isinstance(response, dict):  
                content = response.get('content', '')  
            else:  
                content = getattr(response, 'content', '')  
            if isinstance(content, str):  
                agent_name = content.strip()  
                if agent_name in [p.name for p in participants]:  
                    return agent_name  
            print(f"Debug: Invalid selector response (attempt {attempt+1}): {content}")  
            messages.append({"role": "assistant", "content": str(content)})  
            messages.append({"role": "user", "content": "Invalid role. Try again."})  
        raise RuntimeError(f"Failed to select speaker after {max_attempts} attempts.")  

# Custom xAI Client — returns dict mimicking OpenAI  
class XAIChatCompletionClient:  
    def __init__(self, model="grok-4-1-fast-reasoning"):  
        self.api_key = os.getenv('XAI_API_KEY')  
        if not self.api_key:  
            raise ValueError("XAI_API_KEY not set!")  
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
        full_prompt = ''.join(''.join(part.text for part in m.content if hasattr(part, 'text')) for m in xai_messages)  
        if "select the next role" in full_prompt.lower():  
            print(f"Debug: Selector detected - returning DummyResponse with content: {content}")  
            return DummyResponse(content.strip())  
        # For agents, return OpenAI-like dict with 'choices' for parsing  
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
                    'tool_calls': None  # Changed to None for content-only responses  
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

# Setup clients  
boss_client = XAIChatCompletionClient()  # Grok for boss + selector  
worker_client = OllamaChatCompletionClient(model="llama3.1:8b")  # Local free  

# Agents  
boss = AssistantAgent(  
    name="Boss",  
    model_client=boss_client,  
    system_message="You are the boss and selector: Plan, coordinate, refine outputs, and decide who speaks next (e.g., 'NEXT: Worker' or 'NEXT: Boss'). Always end your messages with NEXT: [agent] unless terminating. Terminate with FINAL SUMMARY when done.",  
    model_client_stream=False  # Disable streaming  
)  

worker = AssistantAgent(  
    name="Worker",  
    model_client=worker_client,  
    system_message="You are the researcher: Use the research_tool when needed to fetch info (it takes 'topic': str and 'url': str, returns str), report back clearly, and end your messages with NEXT: Boss to hand back control.",  
    tools=[auto_research]  
)  

# Termination  
text_termination = TextMentionTermination("FINAL SUMMARY")  
max_termination = MaxMessageTermination(max_messages=10)  
termination = text_termination | max_termination  

# Team  
team = CustomSelectorGroupChat(  
    participants=[boss, worker],  
    model_client=boss_client,  
    termination_condition=termination,  
    allow_repeated_speaker=True  
)  

# Run  
async def main():  
    task = "Research and summarize top 3 gratitude practices for 2025 mental health. Use research_tool with topic='gratitude practices 2025' and url='https://positivepsychology.com/gratitude-exercises/'"  
    result = await team.run(task=task)  
    print("\n=== FINAL RESULT ===")  
    print(result)  

if __name__ == "__main__":  
    asyncio.run(main())  