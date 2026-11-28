# Ollama /api/chat 스트리밍 응답을 흉내 내는 테스트용 서버
import json, re
from http.server import BaseHTTPRequestHandler, HTTPServer
class H(BaseHTTPRequestHandler):
    def do_GET(self):
        self.send_response(200); self.end_headers(); self.wfile.write(b'{"models":[{"name":"llama3"}]}')
    def do_POST(self):
        n = int(self.headers.get("Content-Length", 0)); body = json.loads(self.rfile.read(n))
        prompt = body["messages"][0]["content"]
        text = "85" if "integer number only" in prompt else ("I'd rate it 85 out of 100." if "score the model response" in prompt else "Llamas are herbivores.")
        self.send_response(200); self.send_header("Content-Type", "application/x-ndjson"); self.end_headers()
        for i in range(0, len(text), 4):
            self.wfile.write((json.dumps({"message": {"role": "assistant", "content": text[i:i+4]}, "done": False}) + "\n").encode())
        self.wfile.write((json.dumps({"message": {"role": "assistant", "content": ""}, "done": True}) + "\n").encode())
    def log_message(self, *a): pass
HTTPServer(("127.0.0.1", 11434), H).serve_forever()
