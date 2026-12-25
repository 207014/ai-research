# 完整通用能力广度验证：多语言/思考/干活/对话（成熟引擎效率拉满）
import urllib.request, json, time
URL="http://localhost:8099/v1/chat/completions"
def ask(prompt, max_tokens=120):
    body=json.dumps({"messages":[{"role":"user","content":prompt}],"max_tokens":max_tokens,"temperature":0}).encode()
    req=urllib.request.Request(URL,data=body,headers={"Content-Type":"application/json"})
    t0=time.time()
    r=json.loads(urllib.request.urlopen(req,timeout=120).read())
    return r["choices"][0]["message"]["content"], round(time.time()-t0,1)

tests=[
    ("多语言-翻译","把'人工智能改变世界'翻译成英语、法语、日语，只给译文"),
    ("多语言-理解","用法语回答：Quelle est la capitale du Japon?（只答城市名）"),
    ("思考-数学推理","一个房间有3只猫，每只猫看到2只猫，房间共几只猫？简要推理"),
    ("思考-逻辑","所有鸟会飞，企鹅是鸟，企鹅会飞吗？指出推理问题"),
    ("干活-代码","写Python函数判断素数，只给代码"),
    ("干活-数学计算","计算 17 × 23 + 19 = ? 只给数字"),
    ("对话","你好，我今天心情不好，安慰我一句"),
    ("通用知识","水的化学式是什么？光合作用的主要产物？"),
]
print("=== 完整通用能力广度验证 ===")
for name,p in tests:
    try:
        ans,dt=ask(p)
        print(f"\n[{name}] ({dt}s)\n  {ans[:200]}")
    except Exception as e:
        print(f"\n[{name}] 失败:{e}")