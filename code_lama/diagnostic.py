import requests, json, traceback
url = "http://localhost:11434/api/generate"
payload = {"model":"CodeTaran","prompt":"ping","stream":False}
try:
    r = requests.post(url, json=payload, timeout=15)
    print("HTTP", r.status_code)
    print("HEADERS:", r.headers)
    print("BODY (first 2000 chars):")
    print(r.text[:2000])
except Exception as e:
    print("EXCEPTION:", type(e).__name__, str(e))
    traceback.print_exc()
