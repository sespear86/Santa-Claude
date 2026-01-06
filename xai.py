import os
import ollama  # New: For local fallback—install if needed (pip install ollama)
from xai_sdk import Client
from xai_sdk.chat import system, user
import datetime  # New: For timestamping logs
from dotenv import load_dotenv  # New: Loads your .env file

# Load .env first
load_dotenv()

# Grab your key from the environment (secure way)
api_key = os.getenv('GROK_API_KEY')  # Updated: Uses your .env key name
if not api_key:
    print("Error: GROK_API_KEY not found in .env. Add it and restart!")
    exit()

# Set up the xAI client (like opening a direct line to Grok)
client = Client(api_key=api_key)

# New: Smart function with local fallback (tries Ollama first, xAI if fails)
def smart_chat(prompt, model="grok-4-1-fast-reasoning"):
    try:
        # Try local Ollama first (free and offline—like checking your own bookshelf)
        response = ollama.chat(
            model='llama3:8b',  # Your local model from Phase 2
            messages=[{'role': 'system', 'content': 'You are a helpful assistant.'},
                      {'role': 'user', 'content': prompt}]
        )
        content = response['message']['content']
        print("Used local Ollama successfully!")
        # Fake usage for consistency (Ollama doesn't track tokens/cost natively)
        usage = {"prompt_tokens": len(prompt.split()) * 2,  # Rough estimate
                 "completion_tokens": len(content.split()),
                 "total_tokens": len(prompt.split()) * 2 + len(content.split())}
        is_local = True
        return content, usage, is_local
    except Exception as e:
        print(f"Local Ollama failed ({e})—falling back to xAI.")
        # Fallback to xAI (paid but powerful—like calling an expert)
        chat = client.chat.create(
            model=model,
            messages=[system("You are a helpful assistant.")]
        )
        chat.append(user(prompt))
        response = chat.sample()
        is_local = False
        return response.content, response.usage, is_local

# Test the smart function (send a prompt)
prompt = "Hello, world! What's 2+2?"
content, usage, is_local = smart_chat(prompt)

# Print results
print("Response:", content)
print("Usage:", usage)

# Cost tracker (skip/zero for local; calculate for xAI)
if is_local:
    total_cost = 0.0  # New: Set for logging
    print("Estimated Cost: $0.00000000 (Used local Ollama—free!)")
else:
    INPUT_RATE = 0.20  # $ per million input tokens
    OUTPUT_RATE = 0.50  # $ per million output tokens
    input_cost = (usage['prompt_tokens'] / 1_000_000) * INPUT_RATE
    output_cost = (usage['completion_tokens'] / 1_000_000) * OUTPUT_RATE
    total_cost = input_cost + output_cost
    print(f"Estimated Cost: ${total_cost:.8f} (Input: ${input_cost:.8f}, Output: ${output_cost:.8f})")

# New: Log to file (append timestamp, prompt, tokens, cost—like a receipt)
log_entry = f"{datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')} | Prompt: {prompt[:50]}... | Tokens: {usage['total_tokens']} | Cost: {total_cost:.8f}\n"
with open("cost_log.txt", "a") as log_file:  # "a" appends; creates if new
    log_file.write(log_entry)
print("Logged to cost_log.txt successfully!")  # Confirms