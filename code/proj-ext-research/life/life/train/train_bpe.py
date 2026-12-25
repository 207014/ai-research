"""训 BPE 分词器（中文）。产出 <out_dir>/bpe.json + <out_dir>/vocab.json（BPEVocab.from_file 读这两个）。
预切分：句末符号永远单独成 token（_scan 靠它切句）；连续汉字交给 BPE 自己学合并（今天/天气）；英文/数字整体。
字母表强制含 GB2312 全部 6763 字（常用字永不 unk）；表外字由 BPEVocab 按原文字节回退。
实测（32k，24 源抽样 11M 字）：1.58 字/token；单字 token 8182 个。
用法：python -m life.train.train_bpe <out_dir> [vocab_size=32000]"""
import json, random, sys
from pathlib import Path
sys.stdout.reconfigure(encoding="utf-8")
from tokenizers import Tokenizer, models, trainers, pre_tokenizers, Regex

out = Path(sys.argv[1]); size = int(sys.argv[2]) if len(sys.argv) > 2 else 32000
root = Path("D:/语料/四类预训练语料_最终整理/01_中文语料")
w = json.loads((root / "训练白名单.json").read_text(encoding="utf-8"))
srcs = w.get("approved_main_sources") or w.get("approved_main")

# 预切分：句末符号单独（永远不与汉字合并，_scan 靠它切句）；连续 CJK 段整体交给 BPE（它自己学"今天/天气"这类合并）；
# 拉丁/数字串整体；**任何其他单个字符兜底**（表外字以原字进 token 流，vocab 层走字节回退，不被吞成 <unk>）；空白丢弃
SPLIT = Regex(r"[。！？；\n]|[\u4e00-\u9fff]+|[A-Za-z]+|[0-9]+|[^\sA-Za-z0-9\u4e00-\u9fff。！？；\n]|\s+")
tk = Tokenizer(models.BPE(unk_token="<unk>"))
tk.pre_tokenizer = pre_tokenizers.Split(SPLIT, behavior="isolated")
# 字母表：GB2312 全部 6763 个汉字 + 拉丁 + 数字 + 常用标点，强制全部进词表（每个常用字都必须是 token，不能 unk）
ALPHABET = []
for hi in range(0xB0, 0xF8):
    for lo in range(0xA1, 0xFF):
        try:
            ALPHABET.append(bytes([hi, lo]).decode("gb2312"))
        except Exception:
            pass
ALPHABET += [chr(c) for c in range(0x20, 0x7F)] + list("，。！？；：、“”‘’（）【】《》—…·\n\t")
trainer = trainers.BpeTrainer(vocab_size=size, special_tokens=["<pad>", "<unk>"], initial_alphabet=ALPHABET, show_progress=True)
print("forced alphabet:", len(ALPHABET))

def batch_iter(n_files_per_src=1, max_lines_per_file=8000, max_chars=120_000_000):
    """抽样训分词器够用：每源 1 个文件、每文件最多 8000 行、总字数封顶（32GB 机器不能把语料吃进内存）。"""
    rnd = random.Random(0)
    total = 0
    for s in srcs:
        files = sorted((root / s).rglob("*.jsonl"))
        if not files:
            continue
        for f in rnd.sample(files, min(n_files_per_src, len(files))):
            k = 0
            with open(f, encoding="utf-8") as fh:
                for line in fh:
                    try:
                        d = json.loads(line)
                    except Exception:
                        continue
                    t = d.get("text") or (" ".join(d["dialogue"]) if d.get("dialogue") else None)
                    if t and len(t) < 4000:
                        yield t
                        k += 1
                        total += len(t)
                        if k >= max_lines_per_file or total >= max_chars:
                            return

tk.train_from_iterator(batch_iter(), trainer=trainer, length=None)
out.mkdir(parents=True, exist_ok=True)
tk.save(str(out / "bpe.json"))
tokens = [t for t, _ in sorted(tk.get_vocab().items(), key=lambda kv: kv[1]) if t not in ("<pad>", "<unk>")]
json.dump({"tokens": tokens}, open(out / "vocab.json", "w", encoding="utf-8"), ensure_ascii=False)
print("vocab size:", tk.get_vocab_size(), "-> BPEVocab tokens", len(tokens))
s = "今天天气真好，我们去公园吧。Hello world 2026！"
print("sample:", tk.encode(s).tokens)
