# life思考模型代理：ZCode/Agent → :8100 → :8200
import json, urllib.request, urllib.error
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
UPSTREAM="http://localhost:8099"; PORT=8100
class H(BaseHTTPRequestHandler):
    def log_message(self,*a): pass
    def do_POST(self):
        body=self.rfile.read(int(self.headers.get("Content-Length",0)))
        try: req=json.loads(body)
        except: req={}
        req["model"]="qwen4-pq"; req["reasoning_effort"]="none"
        r=urllib.request.Request(UPSTREAM+self.path,data=json.dumps(req).encode(),headers={"Content-Type":"application/json"})
        try:
            resp=urllib.request.urlopen(r,timeout=120)
            data=resp.read(); ct=resp.headers.get("Content-Type","application/json")
            self.send_response(200); self.send_header("Content-Type",ct); self.send_header("Content-Length",str(len(data))); self.end_headers(); self.wfile.write(data)
        except urllib.error.HTTPError as e:
            self.send_response(502); self.end_headers(); self.wfile.write(e.read())
    def do_GET(self):
        try:
            data=urllib.request.urlopen(UPSTREAM+self.path,timeout=30).read()
            self.send_response(200); self.send_header("Content-Type","application/json"); self.send_header("Content-Length",str(len(data))); self.end_headers(); self.wfile.write(data)
        except Exception as e:
            self.send_response(502); self.end_headers(); self.wfile.write(str(e).encode())
if __name__=="__main__":
    print(f"life思考代理 :{PORT}→{UPSTREAM}",flush=True)
    ThreadingHTTPServer(("0.0.0.0",PORT),H).serve_forever()