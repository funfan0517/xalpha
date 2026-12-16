import io
import json

p = "pipeline/strategies.json"
s = io.open(p, encoding="utf-8").read()
old = "\u56de\u6d4b\u5148\u5728\u5168\u6837\u672c\u7b97\u4fe1\u53f7\u518d\u622a\u9884\u70ed\u7a97"
add = ("**2026-12-14 V10 \u6863\u4f4d\u964d\u5230 ER5/15 \u540e\u672c\u817f\u5df2\u91cd\u8dd1\uff1a"
       "\u590f\u666e 0.53\u21920.52\uff08\u6301\u5e73\uff09\u3001\u56de\u6d4b \u221219.77%\u2192\u221215.54%\u3001"
       "\u5e74\u5316 +6.24%\u2192+5.28%\uff08`backtest/_v17_bt.md`\uff09**\u3002")
c = s.count(old)
print("hit", c)
assert c == 1, c
io.open(p, "w", encoding="utf-8").write(s.replace(old, add + old))
d = json.load(io.open(p, encoding="utf-8"))
print("JSON OK")
print(d["strategies"]["v17_spx_eq_v12v10"]["note"][-250:])
