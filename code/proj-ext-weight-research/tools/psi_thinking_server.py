# life思考模型server：真实词表+分层路由知识召回，OpenAI兼容 :8200
import sys, json, numpy as np, torch
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
sys.path.insert(0, r"D:\研究\life")
from life.model.vocab import BPEVocab
lv=BPEVocab.from_file(r"D:\研究\life\vocab\bpe_32k\vocab.json")
emb=np.load(r"C:\权重研究\transfer_35b_9b\life_emb_transferred.npy").astype(np.float64)
embn=emb[:lv.size]/np.linalg.norm(emb[:lv.size],axis=1,keepdims=True)
R=np.load(r"C:\权重研究\transfer_35b_9b\life_thinking_router.npz")
cent=R["centroids"]; G=len(cent); Ws=[R[f"W{g}"] for g in range(G)]
print(f"life思考server: 词表{lv.size} 分层路由{G}组",flush=True)
def generate(text, n=1):
    ids=lv.encode(text)
    if not ids: return "(空)"
    q=emb[ids].mean(0); qn=q/(np.linalg.norm(q)+1e-9)
    g=int((cent@qn).argmax())
    v=Ws[g]@q; v=v/(np.linalg.norm(v)+1e-9)
    logits=embn@v
    top=torch.topk(torch.tensor(logits),n).indices.tolist()
    return lv.decode(top)
def extract_text(c):
    if isinstance(c,str): return c
    if isinstance(c,list): return " ".join(x.get("text","") for x in c if isinstance(x,dict) and x.get("type")=="text")
    return str(c)
class H(BaseHTTPRequestHandler):
    def log_message(self,*a): pass
    def do_POST(self):
        body=json.loads(self.rfile.read(int(self.headers.get("Content-Length",0))))
        msgs=body.get("messages",[])
        user=extract_text(msgs[-1]["content"]) if msgs else ""
        ans=generate(user)
        if body.get("stream",False):
            self.send_response(200); self.send_header("Content-Type","text/event-stream"); self.send_header("Cache-Control","no-cache"); self.end_headers()
            ch={"id":"life-1","object":"chat.completion.chunk","model":"psi-small","choices":[{"index":0,"delta":{"role":"assistant","content":ans},"finish_reason":None}]}
            self.wfile.write(f"data: {json.dumps(ch,ensure_ascii=False)}\n\n".encode())
            dn={"id":"life-1","object":"chat.completion.chunk","model":"psi-small","choices":[{"index":0,"delta":{},"finish_reason":"stop"}]}
            self.wfile.write(f"data: {json.dumps(dn)}\n\n".encode()); self.wfile.write(b"data: [DONE]\n\n"); return
        resp={"id":"life-1","object":"chat.completion","model":"psi-small","choices":[{"index":0,"message":{"role":"assistant","content":ans},"finish_reason":"stop"}],"usage":{"prompt_tokens":0,"completion_tokens":0,"total_tokens":0}}
        data=json.dumps(resp,ensure_ascii=False).encode()
        self.send_response(200); self.send_header("Content-Type","application/json"); self.send_header("Content-Length",str(len(data))); self.end_headers(); self.wfile.write(data)
    def do_GET(self):
        data=json.dumps({"data":[{"id":"psi-small","object":"model"}]}).encode()
        self.send_response(200); self.send_header("Content-Type","application/json"); self.send_header("Content-Length",str(len(data))); self.end_headers(); self.wfile.write(data)
if __name__=="__main__":
    print("测试 中国→",generate("中国",1),flush=True)
    ThreadingHTTPServer(("0.0.0.0",8200),H).serve_forever()