"""Tiny stdio MCP client for `rerun mcp`: python scripts/rerun_mcp.py list | call NAME '{json args}' [more calls...]"""
import json, subprocess, sys, base64, pathlib
p = subprocess.Popen(["rerun", "mcp", "--endpoint", "http://127.0.0.1:9876", "--toolsets", "viewer,egui"],
                     stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True)
n = 0
def rpc(method, params=None, notify=False):
    global n
    msg = {"jsonrpc": "2.0", "method": method, "params": params or {}}
    if not notify:
        n += 1; msg["id"] = n
    p.stdin.write(json.dumps(msg) + "\n"); p.stdin.flush()
    if notify: return
    while True:
        r = json.loads(p.stdout.readline())
        if r.get("id") == n: return r
rpc("initialize", {"protocolVersion": "2025-03-26", "capabilities": {}, "clientInfo": {"name": "mcpc", "version": "0"}})
rpc("notifications/initialized", notify=True)
a = sys.argv[1:]
if a[0] == "list":
    for t in rpc("tools/list")["result"]["tools"]:
        props = t.get("inputSchema", {}).get("properties", {})
        print(f"- {t['name']}({', '.join(props)}): {t.get('description','')[:230]}".replace("\n", " "))
else:
    k = 0
    for name, args in zip(a[1::2], a[2::2]):
        r = rpc("tools/call", {"name": name, "arguments": json.loads(args)})
        for c in r.get("result", {}).get("content", [r]):
            if isinstance(c, dict) and c.get("type") == "image":
                k += 1; f = pathlib.Path(f"shot_{name}_{k}.png"); f.write_bytes(base64.b64decode(c["data"])); print("image ->", f.resolve())
            else:
                print(str(c.get("text", c) if isinstance(c, dict) else c)[:600000])
p.terminate()
