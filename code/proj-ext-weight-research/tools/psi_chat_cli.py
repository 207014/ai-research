# Hand-written WEIGHT model CLI chat — BROAD coverage.
# Qwen embeddings (cover 151k tokens) + hand-written category prototype weights + associative memory.
# Input -> embedding similarity to prototypes (weights) -> category response. No if-else rules.
import os, sys
os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"; os.environ["NO_PROXY"] = "*"
os.environ["HF_HUB_DISABLE_PROGRESS_BARS"] = "1"
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL = r"C:\aimodels\Qwen2.5-0.5B-Instruct"
torch.set_num_threads(14)

# hand-written category prototype seeds + response noun (the hand-written weights)
CATS = {
    "city":   (["北京","上海","广州","深圳","杭州","Paris","London","Tokyo","莫斯科","纽约"], "城市"),
    "animal": (["猫","狗","鸟","鱼","老虎","狮子","马","牛","羊","兔","熊猫","大象"], "动物"),
    "number": (["1","2","3","4","5","6","7","8","9","0"], "数字"),
    "food":   (["苹果","米饭","面包","面条","牛奶","香蕉","葡萄","鸡蛋","牛肉","蔬菜"], "食物"),
    "color":  (["red","blue","green","红","蓝","绿","黄","紫","白","黑"], "颜色"),
    "person": (["孔子","李白","杜甫","妈妈","爸爸","老师","学生","医生","白居易"], "人物"),
    "country":(["中国","美国","France","Japan","Germany","Canada","Brazil","俄罗斯"], "国家"),
    "plant":  (["树","花","草","玫瑰","tree","flower","grass","竹子","松树"], "植物"),
    "body":   (["手","头","心","眼","hand","head","heart","eye","脚","耳"], "身体部位"),
    "nature": (["火","水","山","river","mountain","water","fire","太阳","月亮","星"], "自然物"),
    "weather":(["雨","雪","风","rain","snow","wind","晴","云","雷","雾"], "天气"),
    "tool":   (["刀","锤","hammer","knife","saw","锯","斧","剪刀"], "工具"),
    "emotion":(["爱","恨","love","happy","sad","快乐","悲伤","愤怒","喜","怒"], "情感"),
    "time":   (["今天","明天","昨天","Monday","January","早上","晚上","春天","夏天"], "时间"),
}
# hand-written dialogue associative memory (greeting/farewell/thanks/name)
DIALOGUE = {
    "你好":"你好呀","嗨":"你好呀","您好":"你好呀","hello":"你好呀","hi":"你好呀",
    "再见":"再见啦","拜拜":"再见啦","bye":"再见啦",
    "谢谢":"不客气","多谢":"不客气","感谢":"不客气","thanks":"不客气",
    "你叫什么":"我是Ψ模型","你是谁":"我是Ψ模型","名字":"我是Ψ模型",
}


def main():
    try:
        sys.stdout.reconfigure(errors="replace")
    except Exception:
        pass
    tok = AutoTokenizer.from_pretrained(MODEL)
    model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.float32)
    en = F.normalize(model.model.embed_tokens.weight.detach(), dim=1)
    del model
    protos = {}; nouns = {}
    for cat, (seeds, noun) in CATS.items():
        ids = [tok.encode(s, add_special_tokens=False)[0] for s in seeds if tok.encode(s, add_special_tokens=False)]
        protos[cat] = F.normalize(en[ids].mean(0), dim=0)
        nouns[cat] = noun
    P = torch.stack(list(protos.values())); cats = list(protos.keys())
    # dialogue prototype weights
    d_words = list(DIALOGUE.keys())
    d_ids = [tok.encode(w, add_special_tokens=False)[0] for w in d_words if tok.encode(w, add_special_tokens=False)]
    D_K = en[d_ids]

    def respond(u):
        if u in DIALOGUE:
            return DIALOGUE[u]
        e = tok.encode(u, add_special_tokens=False)
        if not e:
            return "嗯？"
        v = en[e[0]]
        # dialogue similarity (weights)
        dsims = D_K @ v
        di = int(dsims.argmax())
        if float(dsims[di]) > 0.6:
            return DIALOGUE[d_words[di]]
        # category similarity (weights)
        sims = P @ v
        i = int(sims.argmax()); s = float(sims[i])
        if s > 0.35:
            return f"{u}是一个{nouns[cats[i]]}。"
        return "嗯？"

    while True:
        try:
            u = input("你> ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if u.lower() in ("quit", "exit", "退出", "q"):
            break
        if not u:
            continue
        print("Ψ> " + respond(u) + "\n", flush=True)


if __name__ == "__main__":
    main()