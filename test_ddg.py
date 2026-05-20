from duckduckgo_search import DDGS

try:
    with DDGS() as ddgs:
        response = ddgs.chat("Hello!", model="gpt-4o-mini")
        print(f"SUCCESS: {response}")
except Exception as e:
    print(f"ERROR: {e}")
