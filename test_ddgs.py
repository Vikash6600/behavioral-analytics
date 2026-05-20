from duckduckgo_search import DDGS

try:
    results = DDGS().chat("Explain quantum computing in one sentence", model="claude-3-haiku")
    print(results)
except Exception as e:
    print(e)
