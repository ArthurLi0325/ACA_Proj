# Figures for the report (static PDF). Numbers from EXPERIMENTS.md and the CV-Wally runs.
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

plt.rcParams.update({"font.family": "serif", "font.size": 7.5, "axes.linewidth": 0.5,
                     "xtick.major.width": 0.5, "ytick.major.width": 0.5})
BLUE, ORANGE, GRAY, INK, INK2 = "#257de0", "#f47230", "#b4b4b4", "#191919", "#666666"

def clean(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.spines["left"].set_color(INK2); ax.spines["bottom"].set_color(INK2)
    ax.tick_params(colors=INK2)

# Fig. 2: whole-model dynamic instructions (Spike)
v = [("Scalar (B1 kernels)", 4321.715305, 1), ("X1: dot8 + rq", 706.892752, 1),
     ("X1: qmac8 + rq", 575.100016, 1), ("X1 + 4x4 software tiles", 469.972566, 0),
     ("X2: qop4", 311.983134, 0), ("X3: vqdot4.vx", 232.143212, 0), ("X2: qop8", 221.898131, 0),
     ("X3: vqdot8.vx", 185.962191, 1)]
fig, ax = plt.subplots(figsize=(3.45, 2.05))
y = range(len(v))[::-1]
for yi, (n, m, rtl) in zip(y, v):
    ax.barh(yi, m, height=0.62, color=BLUE if rtl else GRAY, edgecolor="white", linewidth=1)
    if m > 3000:
        ax.text(m - 60, yi, f"{m:,.0f}M  (1.00x)", va="center", ha="right", color="white", fontsize=6.8)
    else:
        ax.text(m + 40, yi, f"{m:,.0f}M  ({4321.715305 / m:.2f}x)", va="center", color=INK, fontsize=6.8)
ax.set_yticks(list(y)); ax.set_yticklabels([n for n, _, _ in v], color=INK)
ax.set_xlim(0, 4500); ax.set_xlabel("Retired instructions per inference (M)", color=INK)
ax.legend(handles=[Patch(color=BLUE, label="also in CV-Wally RTL"), Patch(color=GRAY, label="Spike only")],
          frameon=False, loc="lower center", bbox_to_anchor=(0.35, 1.0), ncol=2, fontsize=6.8, handlelength=1)
clean(ax); fig.tight_layout(pad=0.3); fig.savefig("fig_model.pdf")

# Fig. 3: QKV FC cycles per MAC on CV-Wally: one issue cycle per instruction, D-cache miss
# stalls, and the other stalls (load use, MDU result use, branch mispredictions)
AQUA = "#00b894"
r = [("B0", 158694250, 184654972, 3605303), ("B1", 71395982, 74470943, 1832168),
     ("dot8", 15358961, 18206594, 1832126), ("dot8 + rq", 10578792, 13388300, 1858306),
     ("qmac8", 12706193, 15275705, 1831401), ("qmac8 + rq", 7926024, 10268540, 1857591),
     ("X3 vqdot8.vx", 1028946, 1951109, 500743)]
MACS = 21786624
fig, ax = plt.subplots(figsize=(3.45, 2.1))
y = range(len(r))[::-1]
for yi, (n, i, c, d) in zip(y, r):
    segs = [(100 * i / c, BLUE), (100 * d / c, ORANGE), (100 * (c - i - d) / c, AQUA)]
    left = 0
    for w, col in segs:
        ax.barh(yi, w, left=left, height=0.62, color=col, edgecolor="white", linewidth=0.8)
        left += w
    ax.text(101.5, yi, f"CPI {c / i:.2f}", va="center", color=INK, fontsize=6.8)
ax.set_yticks(list(y)); ax.set_yticklabels([n for n, *_ in r], color=INK)
ax.set_xlim(0, 100); ax.set_xlabel("Share of cycles (%), block-0 QKV FC", color=INK)
ax.legend(handles=[Patch(color=BLUE, label="instructions (1 cycle each)"),
                   Patch(color=ORANGE, label="D-cache miss stalls"), Patch(color=AQUA, label="other stalls")],
          frameon=False, loc="lower center", bbox_to_anchor=(0.45, 1.0), ncol=3, fontsize=6.5,
          handlelength=1, columnspacing=0.8)
clean(ax); fig.tight_layout(pad=0.3); fig.savefig("fig_qkv.pdf")

# Fig. vector unit: block diagram of xvec.sv in the five-stage pipeline
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
NAVY,BLUE,ORANGE,GRAY,LIGHT,TXT='#14213D','#2B6CB0','#D9621F','#9AA3AE','#E3E8EF','#4A5568'
fig,ax=plt.subplots(figsize=(6.0,5.3)); ax.set_xlim(0,100); ax.set_ylim(0,66); ax.axis('off')
cols=[('Decode',2),('Execute',27),('Memory',58),('Writeback',79)]
for name,x in cols:
    ax.text(x+9 if name!='Execute' else x+14,64,name,ha='center',va='center',fontsize=13.5,color=TXT,fontweight='bold')
for x in (25,56,77):
    ax.plot([x,x],[2,61],color='#C9C5BA',lw=1,ls=(0,(4,3)))
def box(x,y,w,h,t,fc=LIGHT,ec=GRAY,tc=NAVY,fs=12.5,bold=False):
    ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle='round,pad=0.4,rounding_size=1.2',fc=fc,ec=ec,lw=1))
    ax.text(x+w/2,y+h/2,t,ha='center',va='center',fontsize=fs,color=tc,fontweight='bold' if bold else 'normal',linespacing=1.25)
def arr(x1,y1,x2,y2,c=NAVY):
    ax.add_patch(FancyArrowPatch((x1,y1),(x2,y2),arrowstyle='-|>',mutation_scale=9,color=c,lw=1.1))
# Decode
box(2,44,20,13,'vector decode\n+ micro-op\ncounter')
box(2,26,20,12,'vector\nhazard\ncheck')
# Execute
box(27,44,26,13,'vector reg. file\n32 × 256 bits',fc=NAVY,ec=NAVY,tc='white',bold=True)
box(27,22,26,17,'8 lanes × 32 bits\nvqdot8: 64 mult.\n+ 8 adder trees\nvsmul · vnclip',fc=BLUE,ec=BLUE,tc='white')
box(27,5,26,11,'address\nrs1 + 8 × index',fc='white')
# Memory
box(58,26,17,13,'result\nregister')
box(58,5,17,11,'D-cache\n64 bits',fc='white')
# Writeback
box(79,26,19,13,'result\nregister')
box(79,5,19,11,'merge\ninto vd',fc='white')
box(79,44,19,13,'write\nvector\nregister',fc=ORANGE,ec=ORANGE,tc='white',bold=True)
# arrows
arr(22,50.5,27,50.5); arr(40,44,40,39); arr(53,30.5,58,30.5); arr(75,32.5,79,32.5)
arr(53,10.5,58,10.5); arr(75,10.5,79,10.5); arr(88.5,39,88.5,44); arr(88.5,16,88.5,26,c=GRAY)
arr(12,44,12,38,c=GRAY)
ax.plot([12,12],[26,10.5],color=GRAY,lw=1.1); arr(12,10.5,27,10.5,c=GRAY)
ax.text(13,18,'load /\nstore\nmicro-\nops',fontsize=11.5,color=TXT,ha='left',va='center')
ax.text(41.5,41.5,'+ rs1 (8 bytes)',fontsize=11.5,color=TXT,ha='left',va='center')
arr(79,50.5,53.8,50.5,c=ORANGE)
ax.text(66.5,52.3,'write port',fontsize=11.5,color=TXT,ha='center')
fig.tight_layout(pad=0.2); fig.savefig("fig_vu.pdf"); plt.close(fig)

# Fig. 1: where the instructions go, before and after the extensions (Spike)
s = [("Block 0, scalar (B1)", 94.2, 1.1, 3.1, 1.6), ("Block 0, X1", 79.3, 8.0, 6.0, 6.7),
     ("Whole model, X3 vqdot8.vx", 32.1, 28.6, 17.3, 22.0)]
cols = [(BLUE, "FC + BMM (MAC layers)"), (ORANGE, "softmax"), ("#00b894", "LayerNorm"), (GRAY, "other")]
fig, ax = plt.subplots(figsize=(3.45, 1.35))
y = range(len(s))[::-1]
for yi, (n, *p) in zip(y, s):
    left = 0
    for w, (c, _) in zip(p, cols):
        ax.barh(yi, w, left=left, height=0.62, color=c, edgecolor="white", linewidth=0.8)
        if w >= 10:
            ax.text(left + w / 2, yi, f"{w:.0f}%", va="center", ha="center", color="white", fontsize=6.5)
        left += w
ax.set_yticks(list(y)); ax.set_yticklabels([n for n, *_ in s], color=INK)
ax.set_xlim(0, 100); ax.set_xlabel("Share of retired instructions (%)", color=INK)
ax.legend(handles=[Patch(color=c, label=l) for c, l in cols], frameon=False, loc="lower center",
          bbox_to_anchor=(0.35, 1.0), ncol=4, fontsize=6.3, handlelength=1, columnspacing=0.7)
clean(ax); fig.tight_layout(pad=0.3); fig.savefig("fig_ops.pdf"); plt.close(fig)
