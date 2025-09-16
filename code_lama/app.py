import time
import json
import requests
import gradio as gr

url = "http://localhost:11434/api/generate"

history = []


MAX_HISTORY_ITEMS = 12  
REQUEST_TIMEOUT = 120  

def build_prompt_from_history(max_items=MAX_HISTORY_ITEMS):
    relevant = history[-max_items:]
    lines = []
    for item in relevant:
        role = item.get("role", "user")
        text = item.get("text", "")
        if role == "user":
            lines.append(f"User: {text}")
        else:
            lines.append(f"Assistant: {text}")
    return "\n".join(lines)

def generate_response(prompt):

    history.append({"role": "user", "text": prompt})


    final_prompt = build_prompt_from_history()

    data = {
        "model": "CodeTaran",
        "prompt": final_prompt,
        "stream": False,
    }

    payload_text = json.dumps(data)
    print(f"[DEBUG] Sending payload size: {len(payload_text)} bytes | prompt length: {len(final_prompt)} chars")

    start = time.perf_counter()
    try:

        resp = requests.post(url, json=data, timeout=REQUEST_TIMEOUT)
        duration = time.perf_counter() - start
        print(f"[DEBUG] Request completed in {duration:.2f}s, HTTP {resp.status_code}")
    except requests.exceptions.ReadTimeout:
        return f"Request error: read timed out after {REQUEST_TIMEOUT}s"
    except requests.exceptions.ConnectTimeout:
        return "Request error: connection timed out"
    except requests.exceptions.ConnectionError as e:
        return f"Request error: connection error: {e}"
    except Exception as e:
        return f"Request error: {type(e).__name__}: {e}"

    if resp.status_code == 200:
        try:
            payload = resp.json()
        except ValueError:
            try:
                payload = json.loads(resp.text)
            except Exception:
                payload = {"response": resp.text}

        actual_response = payload.get("response") or payload.get("text") or str(payload)

        history.append({"role": "assistant", "text": actual_response})

        return actual_response
    else:
        return f"API error {resp.status_code}: {resp.text}"


with gr.Blocks() as demo:
    gr.Markdown("## CodeTaran Chat (local model)\nMake sure the model server is running at `http://localhost:11434/api/generate`.")
    with gr.Row():
        check_btn = gr.Button("Check server (quick ping)")
        clear_btn = gr.Button("Clear history")
        status_out = gr.Textbox(value="Server status: unknown", interactive=False)

    chat = gr.Chatbot()
    user_in = gr.Textbox(placeholder="Type your prompt here...", lines=3)
    send_btn = gr.Button("Send")

    def do_check():
        try:
            r = requests.post(url, json={"model":"CodeTaran","prompt":"ping","stream":False}, timeout=10)
            return f"Server status: HTTP {r.status_code} — {r.text[:200]}"
        except Exception as e:
            return f"Server status: ERROR: {type(e).__name__}: {e}"

    def do_clear():
        history.clear()
        return [], "History cleared."

    def on_send(message):
        if not message or not message.strip():
            return gr.update(), "Please enter a prompt."
        reply = generate_response(message)

        conv = []

        i = 0
        while i < len(history):
            if history[i]["role"] == "user":
                user_text = history[i]["text"]
                assistant_text = ""
                if i + 1 < len(history) and history[i+1]["role"] == "assistant":
                    assistant_text = history[i+1]["text"]
                    i += 2
                else:
                    i += 1
                conv.append([user_text, assistant_text])
            else:
                i += 1
        return conv, f"Last response size: {len(str(reply))} chars"

    check_btn.click(fn=do_check, outputs=status_out)
    clear_btn.click(fn=do_clear, outputs=[chat, status_out])
    send_btn.click(fn=on_send, inputs=user_in, outputs=[chat, status_out])
    user_in.submit(fn=on_send, inputs=user_in, outputs=[chat, status_out])

if __name__ == "__main__":
    demo.launch(server_port=7860)
