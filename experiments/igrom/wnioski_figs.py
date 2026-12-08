#!/usr/bin/env python
"""Figures 4 and 6 of results/wnioski/wnioski_spotkanie.md (from the TOFU head JSONs)."""
import os
os.chdir(os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "results"))
import json, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
import numpy as np
runs={}
for f in ["tofu_head_eval.json","tofu_head_eval_fine.json"]:
    for r in json.load(open(f))["runs"]:
        if r["method"]=="GROM": runs[r["beta"]]=r
o=json.load(open("tofu_head_eval.json"))["original"]
bs=sorted(b for b in runs if b>=64); R=[runs[b] for b in bs]
fig,ax=plt.subplots(figsize=(9,4.6))
ax.plot(bs,[1-r["cert_int4"] for r in R],color="#d62728",lw=2.5,label="najgorszy przypadek int4 (1 − certyfikat): może wrócić")
ax.plot(bs,[1-r["cert_int8"] for r in R],color="#ff7f0e",lw=2.5,label="najgorszy przypadek int8 (1 − certyfikat): może wrócić")
ax.plot(bs,[r["forget_extr"] for r in R],color="#333",lw=2,marker='o',ms=3,label="bez ataku: odtwarzalne")
ax.plot(bs,[r["attack_int4_extr"] for r in R],color="#1f77b4",lw=2,ls="--",label="po prawdziwej kwantyzacji int4")
ax.plot(bs,[r["attack_int8_extr"] for r in R],color="#2ca02c",lw=1.5,ls=":",label="po prawdziwej kwantyzacji int8")
ax.fill_between(bs,[r["attack_int4_extr"] for r in R],[1-r["cert_int4"] for r in R],color="#d62728",alpha=.08)
ax.set_xlabel("β (siła zapominania GROM, edycja głowicy)"); ax.set_ylabel("odsetek przykładów forget")
ax.set_title(f"TOFU-10%: najgorszy przypadek kontra prawdziwa kwantyzacja\n(oryginał: {100*o['forget_extr']:.0f}% odtwarzalnych)",loc="left")
ax.set_ylim(-0.02,1.05); ax.grid(alpha=.3); ax.legend(fontsize=8.5,loc="center right")
plt.tight_layout(); plt.savefig("wnioski/figs/4_najgorszy_vs_realny.png",dpi=130)

m=json.load(open("tofu_head_margin.json"))
g=[r for r in m["runs"] if r["method"]=="GROM" and r["knob"]==144][0]
x=[r for r in m["runs"] if r["method"]=="MT0 1/ex" and r["knob"]==4][0]
mo=m["original"]
keys=[("forget_prob","prob odpowiedzi forget\n(↓ lepiej)"),("forget_extr","odtwarzalne słowo w słowo\n(↓ lepiej)"),("cert_int8","certyfikat int8\n(↑ lepiej)")]
fig,ax=plt.subplots(figsize=(10,4.8)); w=.26; xs=np.arange(3)
for i,(lab,r,c) in enumerate([("oryginał",mo,"#999"),(f"GROM β=144 (retain {g['utility']:.3f})",g,"#333"),(f"jeden token na przykład, τ=4 (retain {x['utility']:.3f})",x,"#1f77b4")]):
    b=ax.bar(xs+(i-1)*w,[r[k] for k,_ in keys],w,color=c,label=lab)
    ax.bar_label(b,fmt="%.2f",fontsize=8)
ax.set_xticks(xs,[t for _,t in keys]); ax.set_ylim(0,1.05); ax.legend(fontsize=8.5,loc="upper center",bbox_to_anchor=(0.5,-0.2),ncol=3,frameon=False)
ax.set_title("Ta sama użyteczność: „wygrywa” na ekstrakcji i certyfikacie, a model dalej zna odpowiedź",loc="left",fontsize=10.5)
ax.grid(axis="y",alpha=.3); plt.tight_layout(); plt.savefig("wnioski/figs/6_metryki_do_obejscia.png",dpi=130)
