# Calls one function and writes what it returned. Knows no expected value.
import importlib, json, os, sys

task = json.loads(sys.stdin.readline())
sys.path.insert(0, "/work")


def plain(v, depth=0):
    if depth > 200:
        return {"$odd": "too deep"}
    if v is None or type(v) in (bool, int, float, str):
        return v
    if type(v) is list:
        return [plain(x, depth + 1) for x in v]
    if type(v) is dict and all(type(k) is str for k in v):
        return {k: plain(x, depth + 1) for k, x in v.items()}
    return {"$odd": type(v).__name__}


args = task["args"]
try:
    module = importlib.import_module(task["module"].removesuffix(".py"))
    out = {"value": plain(getattr(module, task["fn"])(*args))}
except BaseException as e:
    out = {"error": [c.__name__ for c in type(e).__mro__], "text": str(e)[:300]}
out["args"] = plain(args)
text = "\n" + task["mark"] + json.dumps(out) + "\n"
sys.stdout.flush()
data = text.encode()
while data:
    data = data[os.write(1, data) :]
