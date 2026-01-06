import requests
from bs4 import BeautifulSoup  # Your Phase 3 install—parses web pages like a smart reader

def auto_research(topic: str, url: str) -> str:
    try:
        headers = {
            'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36',
            'Accept': 'text/html,application/xhtml+xml,application/xml;q=0.9,image/avif,image/webp,image/apng,*/*;q=0.8,application/signed-exchange;v=b3;q=0.7',
            'Accept-Language': 'en-US,en;q=0.9',
            'Referer': 'https://www.google.com/',
            'Upgrade-Insecure-Requests': '1',
            'Sec-Fetch-Dest': 'document',
            'Sec-Fetch-Mode': 'navigate',
            'Sec-Fetch-Site': 'cross-site',
            'Sec-Fetch-User': '?1'
        }  # Beefier browser mimic to avoid 403 blocks on tough sites like Medium
        response = requests.get(url, headers=headers)
        if response.status_code == 200:  # Success check
            soup = BeautifulSoup(response.text, 'html.parser')  # Turns HTML into searchable "soup"
            # Grab real title (cleaned up)
            title = soup.title.string.strip() if soup.title else "No title found"
            # Extract body text: Find paragraphs, join first 500 chars (skip junk like scripts)
            body_text = ' '.join([p.get_text().strip() for p in soup.find_all('p') if p.get_text().strip()])
            summary = body_text[:500] + "..." if body_text else "No body text found"
            return f"Topic: {topic}\nTitle: {title}\nSummary Snippet: {summary}"
        else:
            return f"Error: Could not fetch info (code {response.status_code})"
    except Exception as e:
        return f"Oops: {str(e)}"  # Catches any glitches

if __name__ == "__main__":
    # Quick test—run this to check a Medium URL works now
    url = "https://medium.com/@udithbabuvarrier10/the-architects-manifesto-2026-stop-coding-start-orchestrating-08e73229a438"
    result = auto_research("hybrid swarm architectures 2026", url)
    print(result)  # Should show title/snippet if 403 fixed—else error