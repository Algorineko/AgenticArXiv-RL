"""Create a versioned training pool while preserving frozen evaluation inputs."""
import hashlib
import json
import random
import shutil
from collections import Counter
from expansion.generate import root, examples, save
from rl.paper_tasks import CACHE, DOWNLOAD, READ, SUMMARY, TRANSLATE, EXTRACT, tool, expert, load, encode

LABELS = {READ: "读取摘要", SUMMARY: "生成 TLDR 总结", TRANSLATE: "翻译全文", EXTRACT: "提取图表"}
REQUESTS = [
    "先确认{ref}的 PDF 在不在缓存里。要是没有，再下载。最后{goal}。",
    "{ref}我想用来做文献整理。请先查看缓存，已有文件就跳过下载，否则先下载，再{goal}。",
    "帮我处理{ref}，查过缓存后只在缺文件时下载，接着{goal}。",
    "请先查一下{ref}是否下载过，有的话直接{goal}，没有就下载后再做。",
]
PAIRS = [(READ, SUMMARY), (READ, EXTRACT)]

def vary(t, i):
    old = t["task"]
    rng = random.Random(t["id"])
    if t["initial"] and len(t["papers"])==3 and t["category"] in ("chain","condition","basic"):
        old_ref = t["steps"][0]["args"]["ref"]
        new_ref = rng.randint(1,3)
        papers = t["papers"]
        papers[old_ref-1], papers[new_ref-1] = papers[new_ref-1], papers[old_ref-1]
        for step in t["steps"]:
            step["args"]["ref"] = new_ref
        prefix = t["prompt_text"].split("当前列表：")[0]
        listing = encode([(j,p["id"],p["title"][:45]) for j,p in enumerate(papers,1)])
        t["prompt_text"] = prefix+"当前列表："+listing+"\n用户要求："+old
        t["task"] = old.replace(f"第{old_ref}篇",f"第{new_ref}篇")
    steps = t["steps"]
    if t["category"] == "condition":
        ref = steps[0]["args"]["ref"]
        pid = t["papers"][ref-1]["id"]
        ops = [READ, SUMMARY, TRANSLATE, EXTRACT]
        if not t["papers"][ref-1].get("figures"):
            ops.remove(EXTRACT)
        op = ops[(i // 2) % len(ops)]
        t["steps"] = [tool(CACHE, ref)]
        if pid not in t["cached"]:
            t["steps"].append(tool(DOWNLOAD, ref))
        t["steps"].append(tool(op,ref))
        request = REQUESTS[(i // 8) % len(REQUESTS)].format(ref=f"第{ref}篇", goal=LABELS[op])
    elif t["category"] == "chain" and i % 5 == 1:
        ref = steps[0]["args"]["ref"]
        second = ref % 3 + 1
        a,b = rng.sample([READ, SUMMARY],2)
        t["steps"] = [tool(DOWNLOAD,ref),tool(a,ref),tool(DOWNLOAD,second),tool(b,second)]
        request = f"请依次处理两篇论文。先下载第{ref}篇并{LABELS[a]}，再下载第{second}篇并{LABELS[b]}。"
    elif t["category"] == "chain" and i % 5 == 0:
        ref = steps[0]["args"]["ref"]
        a,b = PAIRS[(i//10)%2] if t["papers"][ref-1].get("figures") else PAIRS[0]
        if i % 2:
            a,b = b,a
        t["steps"] = [tool(x,ref) for x in (DOWNLOAD,a,b)]
        t["unordered_tail"] = True
        request = f"下载第{ref}篇后，请完成两件事，{LABELS[a]}和{LABELS[b]}，这两项顺序不限。"
    else:
        request = t["task"].removeprefix("请帮我").removeprefix("请").removesuffix("，谢谢")
        if t["initial"] and not t.get("fault"):
            request = request.replace("下载并读取摘要", "下载后把摘要读给我").replace("下载并翻译", "下载后翻译全文").replace("下载并提取图表","下载并取出里面的图表")
        for j in range(1,4) if t["initial"] else ():
            request = request.replace(f"第{j}篇", (f"第{j}篇",f"第{'一二三'[j-1]}篇",f"列表中排在第{j}位的论文")[i%3])
        request = ("请帮我","麻烦","请","帮忙","")[i//3%5]+request+("。","，谢谢","，辛苦了","可以吗？")[i//15%4]
    assert t["prompt_text"].endswith(old)
    t["task"] = request
    t["prompt_text"] = t["prompt_text"][:-len(old)] + request
    t["expected_tools"] = [a["name"] for a in t["steps"]]
    t["expected_tool_args"] = [a["args"] for a in t["steps"]]
    t["observations"] = [step["observation"] for step in expert(t)[:-1]]

def main():
    source = root / "release"
    out = root / "release_v2"
    out.mkdir(exist_ok=True)
    for name in ("dev","iid","new","new_combo","state","test"):
        shutil.copyfile(source/(name+".jsonl"),out/(name+".jsonl"))
    rng = random.Random(443)
    for split in ["candidate","sft"]:
        tasks = load(source/(split+".jsonl"))
        counters = Counter()
        for t in tasks:
            k = t["category"]
            vary(t,counters[k])
            counters[k]+=1
        save(out/(split+".jsonl"),tasks)
        print(split, len(set(t["task"] for t in tasks)),len(set(tuple(t["expected_tools"]) for t in tasks)))
    # Select whole demonstrations so each included task has a terminal label.
    rng.shuffle(tasks)
    # Reserve capacity for short tasks, keeping all decisions for each trace.
    tasks.sort(key=lambda item: len(item["steps"]) > 2 and rng.random() < 0.34)
    samples = []
    seen = set()
    for t in tasks:
        trace = list(examples(t))
        keys = {encode(r["messages"]) for r in trace}
        if keys & seen or len(samples)+len(trace)>5000:
            continue
        seen.update(keys)
        samples.extend(trace)
        if len(samples)==5000:
            break
    if len(samples)!=5000:
        raise ValueError(len(samples))
    rng.shuffle(samples)
    path=out/"expert.jsonl"
    save(path,samples)
    manifest = json.loads((source/"expert.jsonl.manifest.json").read_text(encoding="utf8"))
    manifest.update(output_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
        semantic_task_instances=len({s["source_task_id"] for s in samples}),
        variant="v2",api_rewrite=False)
    (out/"expert.jsonl.manifest.json").write_text(encode(manifest),encoding="utf8")
    print(manifest)

if __name__ == "__main__":
    main()
