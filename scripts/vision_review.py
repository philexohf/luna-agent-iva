"""Read-only ZIP audit and local double annotation review."""
import argparse
from collections import defaultdict, Counter
import hashlib
from io import BytesIO
import json
from pathlib import Path
import zipfile
from datetime import datetime
import numpy as np
from PIL import Image, ImageDraw

from dataset_profile import archives, load_profile, pairs


def polygons(doc):
    result = defaultdict(list)
    for obj in doc["step_1"]["result"]:
        if obj.get("valid") is True and len(obj.get("pointList", [])) >= 3:
            name = obj["attribute"]
            result[name].append([(float(p["x"]), float(p["y"])) for p in obj["pointList"]])
    return result


def overlap(size, left, right):
    masks = []
    for shapes in (left, right):
        mask = Image.new("1", size)
        for shape in shapes:
            ImageDraw.Draw(mask).polygon(shape, fill=1)
        masks.append(np.asarray(mask))
    a, b = masks
    return float(2*(a & b).sum() / max(1, a.sum()+b.sum()))


def summary(rows):
    c = Counter(r["state"] for r in rows)
    both, a, b, neither = (c[k] for k in ("both", "A", "B", "neither"))
    n = len(rows)
    dice = [r["dice"] for r in rows if r["dice"] is not None]
    expected = (both+a)*(both+b) + (neither+a)*(neither+b)
    return dict(n=n, both=both, only_A=a, only_B=b, neither=neither,
                agreement=(both+neither)/n if n else None,
                kappa=((both+neither)*n-expected)/(n*n-expected) if n*n != expected else None,
                median_dice=float(np.median(dice)) if dice else None,
                review=sum(r["review"] for r in rows))


def audit(root, out):
    cfg = load_profile(root)
    tasks = cfg["review_tasks"]
    cross_pair = cfg.get("cross_pair") or []
    files = archives(root, cfg)
    groups = defaultdict(list)
    for batch, path in enumerate(files, 1):
        for name, _, sha, _, size, docs in pairs(path, cfg):
            groups[sha].append((batch, path, name, size, [polygons(d) for d in docs]))
    if not groups:
        raise ValueError("No usable image and annotation pairs. Check the dataset profile.")
    records, sources = [], {}
    for sha, versions in groups.items():
        if len(versions) != 1:
            continue
        batch, path, name, size, ann = versions[0]
        cross = None
        if cross_pair:
            left, right = cross_pair
            if left in ann[0] and left not in ann[1] and right in ann[1] and right not in ann[0]:
                cross = overlap(size, ann[0][left], ann[1][right])
        for task in tasks:
            a, b = [d.get(task, []) for d in ann]
            state = "both" if a and b else "A" if a else "B" if b else "neither"
            dice = overlap(size, a, b) if a and b else None
            needs_review = state in ("A", "B") or (dice is not None and dice < .5)
            key = hashlib.sha256(json.dumps([sha, task, a, b]).encode()).hexdigest()
            records.append(dict(id=key, sha256=sha, batch=batch, task=task, state=state, dice=dice,
                                regions_a=len(a), regions_b=len(b), review=needs_review,
                                cross_dice=cross if task in cross_pair else None))
            if needs_review:
                sources[key] = (path, name, a, b, ann, cross_pair)
    result = dict(unique=len(groups), excluded_duplicate_groups=sum(len(v)>1 for v in groups.values()),
                  tasks={}, batches={})
    for task in tasks:
        rows = [r for r in records if r["task"] == task]
        result["tasks"][task] = summary(rows)
        result["batches"][task] = [summary([r for r in rows if r["batch"] == i]) for i in range(1, len(files)+1)]
    queue = sorted([r for r in records if r["review"]],
                   key=lambda r: (-(r["cross_dice"] or 0), r["sha256"] if r["cross_dice"] else "",
                                  tasks.index(r["task"]), r["state"] == "both", r["dice"] or 0, r["id"]))
    cross_scores = [r["cross_dice"] for r in queue if cross_pair and r["task"] == cross_pair[0] and r["cross_dice"] is not None]
    result["cross_pair"] = dict(labels=cross_pair, images=len(cross_scores), dice_ge_half=sum(x >= .5 for x in cross_scores),
                                             median=float(np.median(cross_scores)) if cross_scores else None)
    result["queue_size"] = len(queue)
    result["review_images"] = len({r["sha256"] for r in queue})
    out.mkdir(parents=True, exist_ok=True)
    for key, data in [("summary", result), ("queue", queue)]:
        (out / f"{key}.json").write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf8")
    print(json.dumps(result["tasks"], ensure_ascii=False, indent=2))
    print(len(queue), "review items on", result["review_images"], "images")
    return queue, sources


def review(queue, sources, out):
    import tkinter as tk
    from PIL import ImageTk
    log = out / "decisions.jsonl"
    latest = {}
    if log.exists():
        for line in log.read_text("utf8").splitlines():
            item = json.loads(line)
            latest[item["id"]] = item["decision"]
    pending = [r for r in queue if latest.get(r["id"]) not in ("A", "B", "absent")]
    if not pending:
        return
    win = tk.Tk()
    win.title("双人标注复核 · 仅本地")
    status = tk.Label(win)
    status.pack()
    panel = tk.Label(win)
    panel.pack()
    controls = tk.Frame(win)
    controls.pack()
    index = 0
    buttons = {}

    def show():
        r = pending[index]
        path, name, a, b, ann, cross_pair = sources[r["id"]]
        for key, shapes in (("A", a), ("B", b)):
            buttons[key].configure(state="normal" if shapes else "disabled")
        with zipfile.ZipFile(path) as z:
            raw = z.read(name)
        if hashlib.sha256(raw).hexdigest() != r["sha256"]:
            raise ValueError("Source image changed")
        image = Image.open(BytesIO(raw)).convert("RGB")
        w, h = image.size
        pair = Image.new("RGB", (2*w, h))
        for i, shapes in enumerate((a, b)):
            copy = image.copy()
            for shape in shapes:
                ImageDraw.Draw(copy).line(shape + shape[:1], fill=("cyan", "orange")[i], width=4)
            if r["cross_dice"] is not None and not shapes:
                other = cross_pair[i]
                for shape in ann[i][other]:
                    ImageDraw.Draw(copy).line(shape + shape[:1], fill="magenta", width=4)
            pair.paste(copy, (i*w, 0))
        pair.thumbnail((int(win.winfo_screenwidth()*.94), int(win.winfo_screenheight()*.75)))
        panel.img = ImageTk.PhotoImage(pair)
        panel.configure(image=panel.img)
        hint = f" 紫色为另一类别（左 {cross_pair[0]} / 右 {cross_pair[1]}）" if r["cross_dice"] is not None else ""
        status.configure(text=f"{index+1}/{len(pending)}  第{r['batch']}批  {r['task']}  左 A 右 B  {r['id'][:12]}{hint}")

    def decide(choice):
        nonlocal index
        r = pending[index]
        if choice != "skip":
            record = dict(id=r["id"], task=r["task"], sha256=r["sha256"], decision=choice,
                          time=datetime.now().astimezone().isoformat())
            with log.open("a", encoding="utf8") as stream:
                stream.write(json.dumps(record, ensure_ascii=False) + "\n")
        index += 1
        if index == len(pending):
            win.destroy()
        else:
            show()

    for label, value in [("采用 A", "A"), ("采用 B", "B"), ("确认无该目标", "absent"),
                         ("需重新标注", "redraw"), ("暂跳过", "skip")]:
        buttons[value] = tk.Button(controls, text=label, command=lambda x=value: decide(x))
        buttons[value].pack(side="left", padx=8)
    show()
    win.mainloop()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--review", action="store_true")
    args = parser.parse_args()
    items, sources = audit(args.root, args.out)
    if args.review:
        review(items, sources, args.out)
