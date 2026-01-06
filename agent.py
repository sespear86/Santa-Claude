import requests
import ollama

def research_weather(city):
    api_key = "69d43fa58c284c99bbb35841252912"  # Keep your real key here—don't share it!
    url = f"http://api.weatherapi.com/v1/current.json?key={api_key}&q={city}"
    response = requests.get(url)
    if response.status_code == 200:  # Checks for success (200 means "all good")
        data = response.json()
        temp_f = data['current']['temp_f']
        condition = data['current']['condition']['text']
        return f"Weather in {city}: {temp_f}°F, {condition}."
    else:
        return f"Error fetching weather: {response.status_code}"  # Fallback if API grumpy

def summarize_with_llm(text):
    response = ollama.chat(
        model='llama3:8b',
        messages=[{'role': 'user', 'content': f"Summarize this and add a fun tip: {text}"}]
    )
    return response['message']['content']

# New: Simple agent loop with decision
while True:  # Keeps running until you stop (Ctrl+C in Terminal)
    task = input("Enter a task (e.g., 'weather in Paris' or 'tell a joke'): ")
    if "weather" in task.lower():  # Easy task? Use script (checks for keyword)
        city = task.split("in")[-1].strip()  # Grabs city from input, like "Paris"
        weather = research_weather(city)
        summary = summarize_with_llm(weather)
        print(weather)
        print(summary)
    else:  # Hard/open task? Send straight to LLM
        response = ollama.chat(
            model='llama3:8b',
            messages=[{'role': 'user', 'content': task}]
        )
        print(response['message']['content'])
    print("\nReady for next task!")  # Separator for clarity