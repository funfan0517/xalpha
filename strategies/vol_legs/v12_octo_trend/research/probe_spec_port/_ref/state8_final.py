# -*- coding: utf-8 -*-
"""八态趋势判定器（参数定稿 v1.0，沪深300 标定）

八态：急涨 / 慢涨 / 弱回调 / 强回调 ｜ 急跌 / 慢跌 / 弱反弹 / 强反弹

用法：
    from state8_final import classify
    df = classify(px, vol)        # px: 收盘价 Series（DatetimeIndex），vol: 成交量 Series
    df["state"].iloc[-1]          # 当日状态

参数（全部经 2010-2026 / 2006-2026 双样本分离度扫描确定）：
    长中期分层   MA20（短期）/ MA60（中期，兼关键位）/ MA250（长期）
    结构判定     三票多数决：S = (MA20>MA60) + (MA60斜率20>0) + (close>MA250)，S∈{0..3}
                 S≥2 连续 vote_confirm(5) 日 → regime 向上；S≤1 连续 vote_confirm 日 → regime 向下
                 （v1.1 改：原「三票全 AND + 粘滞」有 ~35% 日期落入两都不满足的空窗，
                   且粘滞继承日在过渡段方向常错：向上粘滞日 fwd20 −0.62/−0.84%，向下粘滞日 +0.13/+1.47%；
                   多数决+5日确认双样本回测 Sharpe 0.31→0.42(2006)、覆盖 100%，四组分离度全部保留）
    速度 z20     20日收益 / (20日日收益标准差 × √20)；|z|≥1.2 为急，1.5 以上可标"爆发"
    放量/缩量    rvol = 当日量/20日均量；≥1.2 放量，≤0.85 缩量
    前高         close ≥ 120日最高 × 0.97（仅作标注，不参与判定）
    状态切换     强回调连续2日 → regime 翻向下；强反弹连续2日 → regime 翻向上（快速通道）；多数票确认是慢通道
"""
import sys, warnings
warnings.filterwarnings("ignore")
# 2026-12-09 起本文件是仓库内快照：所在目录由调用方（探针）插入 sys.path，这里不再写死外部路径
import numpy as np, pandas as pd

PARAMS = dict(
    ma_short=20, ma_mid=60, ma_long=250,
    regime_mode="vote",   # "vote"=三票多数决+确认（v1.1 默认）；"sticky"=三票全AND+粘滞（v1.0）
    vote_confirm=5,       # 多数决确认日数（5~10 是平台）
    z_th=1.2,             # 急/慢 速度阈值
    z_burst=1.5,          # "爆发"标注阈值（不影响状态）
    rvol_hi=1.2, rvol_lo=0.85,
    ph_n=120, ph_mult=0.97,
    flip_confirm=2,       # 强回调/强反弹 翻转 regime 所需连续日数
)

def classify(px, vol, **kw):
    p = dict(PARAMS); p.update(kw)
    ma_s = px.rolling(p["ma_short"]).mean()
    ma_m = px.rolling(p["ma_mid"]).mean()
    ma_l = px.rolling(p["ma_long"]).mean()
    r = px.pct_change()
    sd = r.rolling(20).std()
    z20 = (px / px.shift(20) - 1) / (sd * np.sqrt(20))
    dd20 = px / px.rolling(20).max() - 1
    rvol = vol / vol.rolling(20).mean() if vol is not None else pd.Series(np.nan, index=px.index)
    ph = px.rolling(p["ph_n"]).max()

    up_st = (ma_s > ma_m) & (ma_m > ma_m.shift(20)) & (px > ma_l)
    dn_st = (ma_s < ma_m) & (ma_m < ma_m.shift(20)) & (px < ma_l)
    vote = (ma_s > ma_m).astype(int) + (ma_m > ma_m.shift(20)).astype(int) + (px > ma_l).astype(int)
    above = px > ma_s
    vhi, vlo = rvol >= p["rvol_hi"], rvol <= p["rvol_lo"]
    near_ph = px >= ph * p["ph_mult"]

    st = pd.Series(None, index=px.index, dtype=object)
    reg = pd.Series(None, index=px.index, dtype=object)
    regime, upn, dnn, vup, vdn = None, 0, 0, 0, 0
    for i in range(len(px)):
        if p["regime_mode"] == "sticky":
            if regime is None:
                regime = "向上" if bool(up_st.iloc[i]) else ("向下" if bool(dn_st.iloc[i]) else None)
            # 结构翻转（立即）
            if regime == "向上" and bool(dn_st.iloc[i]):
                regime, upn, dnn = "向下", 0, 0
            elif regime == "向下" and bool(up_st.iloc[i]):
                regime, upn, dnn = "向上", 0, 0
        else:  # vote：三票多数决 + N 日确认，覆盖 100% 无空窗
            if int(vote.iloc[i]) >= 2:
                vup += 1; vdn = 0
                if vup >= p["vote_confirm"]:
                    regime, upn, dnn = "向上", 0, 0
            elif int(vote.iloc[i]) <= 1:
                vdn += 1; vup = 0
                if vdn >= p["vote_confirm"]:
                    regime, upn, dnn = "向下", 0, 0
            else:
                vup = vdn = 0
        if regime is None:
            reg.iloc[i] = None
            continue
        if regime == "向上":
            if bool(above.iloc[i]):
                st.iloc[i] = "急涨" if (pd.notna(z20.iloc[i]) and z20.iloc[i] >= p["z_th"]) else "慢涨"
                upn = dnn = 0
            else:
                weak = (px.iloc[i] > ma_m.iloc[i]) and bool(vlo.iloc[i])   # 未破MA60 且 缩量
                st.iloc[i] = "弱回调" if weak else "强回调"
                if not weak:
                    dnn += 1
                    if dnn >= p["flip_confirm"]:
                        regime, dnn, upn = "向下", 0, 0
                else:
                    dnn = 0
        else:
            if bool(above.iloc[i]):
                strong = bool(vhi.iloc[i])
                st.iloc[i] = "强反弹" if strong else "弱反弹"
                if strong:
                    upn += 1
                    if upn >= p["flip_confirm"]:
                        regime, upn, dnn = "向上", 0, 0
                else:
                    upn = 0
            else:
                st.iloc[i] = "急跌" if (pd.notna(z20.iloc[i]) and z20.iloc[i] <= -p["z_th"]) else "慢跌"
                upn = dnn = 0
        reg.iloc[i] = regime
    out = pd.DataFrame({"state": st, "regime": reg, "z20": z20.round(2), "rvol": rvol.round(2),
                        "dd20": (dd20 * 100).round(1), "vs_ma20": ((px / ma_s - 1) * 100).round(1),
                        "vs_ma60": ((px / ma_m - 1) * 100).round(1),
                        "vs_ma250": ((px / ma_l - 1) * 100).round(1),
                        "near_ph": near_ph, "burst": z20.abs() >= p["z_burst"]})
    return out

ORDER = ["急涨", "慢涨", "弱回调", "强回调", "急跌", "慢跌", "弱反弹", "强反弹"]

if __name__ == "__main__":
    from trend_research import load
    from state4_audit import VOL
    for start, tag in [("2010-01-01", "主样本 2010-2026"), ("2006-01-01", "长样本 2006-2026")]:
        px = load("hs300"); px = px[px.index >= start]
        vol = VOL.reindex(px.index)
        df = classify(px, vol)
        fwd = px.shift(-20) / px - 1
        arr = px.values
        fDD = pd.Series(np.nan, index=px.index)
        for i in range(len(px) - 60):
            w = arr[i:i + 61]; fDD.iloc[i] = w.min() / w[0] - 1
        m = df["state"].notna()
        print("\n" + "=" * 100)
        print(f"[{tag}] {px.index[0].date()}~{px.index[-1].date()}  有效 {m.sum()} 天  基准 fwd20 {fwd[m].mean()*100:+.2f}%")
        rows = []
        for s in ORDER:
            k = m & (df["state"] == s) & fwd.notna()
            if k.sum() == 0: continue
            rows.append(dict(状态=s, n=int(k.sum()), 占比=round(k.sum()/m.sum()*100, 1),
                             fwd20=round(fwd[k].mean()*100, 2), 中位=round(fwd[k].median()*100, 2),
                             胜率=round((fwd[k] > 0).mean()*100, 1),
                             p10=round(fwd[k].quantile(.1)*100, 2),
                             DD60=round(fDD[k].mean()*100, 1),
                             DD60p10=round(fDD[k].quantile(.1)*100, 1)))
        print(pd.DataFrame(rows).to_string(index=False))
        # 配对分离度
        print("\n配对分离度（fwd20 差 / 胜率差）：")
        for a, b in [("急涨", "慢涨"), ("弱回调", "强回调"), ("强反弹", "弱反弹"), ("急跌", "慢跌")]:
            ka = m & (df["state"] == a) & fwd.notna(); kb = m & (df["state"] == b) & fwd.notna()
            print(f"  {a} - {b}: {fwd[ka].mean()*100 - fwd[kb].mean()*100:+.2f}pp / "
                  f"{(fwd[ka]>0).mean()*100 - (fwd[kb]>0).mean()*100:+.1f}pp   n={ka.sum()}/{kb.sum()}")
        if start == "2010-01-01":
            last = df.iloc[-1]
            print(f"\n最新一日 {px.index[-1].date()}: 状态={last['state']}  regime={last['regime']}  "
                  f"z20={last['z20']} rvol={last['rvol']} 距MA20={last['vs_ma20']}% 距MA60={last['vs_ma60']}% 距MA250={last['vs_ma250']}%")
            print("\n最近 12 日状态：")
            print(df.tail(12)[["state", "regime", "z20", "rvol", "vs_ma20", "vs_ma60"]].to_string())
