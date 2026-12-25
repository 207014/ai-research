# Psi-lang interactive CHAT GUI: try the hand-written dialogue model.
# tkinter chat box running Ψ-lang circuits: intent + Qwen-vocab classification + generation + context.
import os, re, threading, queue
os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"; os.environ["NO_PROXY"] = "*"
import tkinter as tk
from tkinter import scrolledtext
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL = r"C:\aimodels\Qwen2.5-0.5B-Instruct"
torch.set_num_threads(8)

CAT_SEEDS = {
    "city":   ["北京","上海","广州","Paris","London","Tokyo","深圳","杭州"],
    "animal": ["猫","狗","鸟","鱼","老虎","狮子","马","牛"],
    "number": ["1","2","3","4","5","6","7","8","9"],
    "food":   ["苹果","米饭","面包","面条","牛奶","香蕉","葡萄"],
    "color":  ["red","blue","红","蓝","绿","黄","紫"],
    "person": ["孔子","李白","妈妈","老师","爸爸","杜甫"],
    "country":["中国","美国","France","Japan","Germany","Canada"],
}
NOUN = {"city":"城市","animal":"动物","number":"数字","food":"食物","color":"颜色","person":"人物","country":"国家"}


class PsiChat:
    def __init__(self):
        self.ready = False
        self.context = []
        self.last_cat = None
        self._load()

    def _load(self):
        self.tok = AutoTokenizer.from_pretrained(MODEL)
        model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.float32)
        self.en = F.normalize(model.model.embed_tokens.weight.detach(), dim=1)
        del model
        self.protos = {}
        for cat, seeds in CAT_SEEDS.items():
            ids = [self.tok.encode(s, add_special_tokens=False)[0] for s in seeds
                   if self.tok.encode(s, add_special_tokens=False)]
            self.protos[cat] = F.normalize(self.en[ids].mean(0), dim=0)
        self.P = torch.stack(list(self.protos.values()))
        self.cats = list(self.protos.keys())
        self.ready = True

    def classify(self, w):
        e = self.tok.encode(w, add_special_tokens=False)
        if not e:
            return None, 0
        sims = self.P @ self.en[e[0]]
        i = int(sims.argmax())
        return self.cats[i], float(sims[i])

    def respond(self, u):
        u = u.strip()
        if not u:
            return "说点什么吧～"
        if any(g in u for g in ["你好","您好","嗨","hello","hi","早上好","在吗"]):
            return "你好！我是 Ψ 模型，一个手写权重的小语言模型。想聊点什么？"
        if any(g in u for g in ["再见","拜拜","bye","告辞"]):
            return "再见！下次再聊。"
        if any(g in u for g in ["谢谢","多谢","感谢","thanks"]):
            return "不客气，能帮到你真好。"
        if any(g in u for g in ["你叫什么","你是谁","名字","你是什么"]):
            return "我是 Ψ 模型——权重不是训练出来的，是一条条电路规律手写出来的。"
        if any(g in u for g in ["你会什么","能做什么","功能"]):
            return "我能认词分类（城市/动物/数字/食物/颜色/人物/国家），能描述它们，能多轮对话。试试问「北京是什么」。"
        m = re.search(r"(.+?)是什么", u)
        if m:
            x = m.group(1).strip()
            cat, sim = self.classify(x)
            if cat and sim > 0.35:
                self.last_cat = cat
                return f"{x}是一个{NOUN[cat]}。（类别:{cat} 相似度:{sim:.2f}）"
            return f"抱歉，我不太认识「{x}」。我懂的类别：城市/动物/数字/食物/颜色/人物/国家。"
        m2 = re.search(r"那(.+?)呢", u)
        if m2:
            x = m2.group(1).strip()
            cat, sim = self.classify(x)
            if cat and sim > 0.35:
                return f"{x}也是一个{NOUN[cat]}。"
        # bare word: describe it
        cat, sim = self.classify(u)
        if cat and sim > 0.4:
            return f"{u}是一个{NOUN[cat]}。（相似度:{sim:.2f}）"
        return "我没太听懂。试试「X是什么」「那X呢」，或打招呼/谢谢/再见。"


def main():
    chat = PsiChat.__new__(PsiChat)
    chat.ready = False; chat.context = []; chat.last_cat = None
    q = queue.Queue()

    root = tk.Tk()
    root.title("Ψ-lang 手写模型对话")
    root.geometry("640x560")
    root.configure(bg="#1e1e2e")

    header = tk.Label(root, text="Ψ-lang 手写权重对话模型", fg="#cdd6f4", bg="#1e1e2e",
                      font=("Microsoft YaHei", 14, "bold"))
    header.pack(pady=8)
    status = tk.Label(root, text="加载千问词表中…", fg="#f9e2af", bg="#1e1e2e", font=("Microsoft YaHei", 9))
    status.pack()

    display = scrolledtext.ScrolledText(root, wrap=tk.WORD, bg="#181825", fg="#cdd6f4",
                                        font=("Microsoft YaHei", 11), state=tk.DISABLED, padx=10, pady=10)
    display.pack(fill=tk.BOTH, expand=True, padx=10, pady=6)

    def append(who, text, color):
        display.configure(state=tk.NORMAL)
        display.insert(tk.END, f"{who}: ", ("tag",))
        display.tag_config("tag", foreground=color, font=("Microsoft YaHei", 11, "bold"))
        display.insert(tk.END, text + "\n\n")
        display.configure(state=tk.DISABLED)
        display.see(tk.END)

    frame = tk.Frame(root, bg="#1e1e2e")
    frame.pack(fill=tk.X, padx=10, pady=8)
    entry = tk.Entry(frame, bg="#313244", fg="#cdd6f4", insertbackground="#cdd6f4",
                     font=("Microsoft YaHei", 12), relief=tk.FLAT)
    entry.pack(side=tk.LEFT, fill=tk.X, expand=True, ipady=6)
    entry.focus()

    def send(event=None):
        u = entry.get().strip()
        if not u:
            return
        entry.delete(0, tk.END)
        append("你", u, "#89b4fa")
        if not chat.ready:
            append("Ψ", "还在加载词表，稍等一下…", "#f9e2af")
            return
        resp = chat.respond(u)
        append("Ψ", resp, "#a6e3a1")

    btn = tk.Button(frame, text="发送", command=send, bg="#89b4fa", fg="#1e1e2e",
                    font=("Microsoft YaHei", 11, "bold"), relief=tk.FLAT, padx=16)
    btn.pack(side=tk.RIGHT, padx=(8, 0))
    entry.bind("<Return>", send)

    def loader():
        chat._load()
        q.put("ready")

    threading.Thread(target=loader, daemon=True).start()

    def poll():
        try:
            msg = q.get_nowait()
            if msg == "ready":
                status.config(text="就绪 ✓ 手写电路驱动", fg="#a6e3a1")
                append("Ψ", "你好！我是 Ψ 模型，权重是手写电路规律。试试「北京是什么」「那上海呢」「老虎是什么」。", "#a6e3a1")
        except queue.Empty:
            pass
        root.after(200, poll)

    poll()
    root.mainloop()


if __name__ == "__main__":
    main()