"""
Quantum ADC — Clean Single-Window Simulation
8 panels, no tabs, no pages, all visible at once.
Sliders at bottom. Run button animates shots.

pip install numpy matplotlib
python quantum_adc_clean.py
"""
import warnings; warnings.filterwarnings("ignore")
import numpy as np, matplotlib
matplotlib.use("TkAgg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import matplotlib.patches as mpatches
from matplotlib.patches import FancyBboxPatch, Circle
from matplotlib.widgets import Slider, Button
from matplotlib.animation import FuncAnimation
from matplotlib.lines import Line2D

# ── palette ────────────────────────────────────────────────
BG="#050d18";SURF="#0c1a2e";SURF2="#0f2238";SURF3="#152c48"
BORD="#1b3458";BLUE="#3d9bff";PURP="#b07ef8";GREE="#22d38a"
AMBR="#f5a623";RED="#f06b6b";TEAL="#1dd4c0"
TEXT="#cde0f5";TX2="#6a9cc0";TX3="#2d4f72";WHT="#ffffff"

matplotlib.rcParams.update({
    "figure.facecolor":BG,"axes.facecolor":SURF,"axes.edgecolor":BORD,
    "axes.labelcolor":TX2,"axes.titlecolor":TEXT,"axes.titlesize":9.5,
    "axes.labelsize":8,"axes.linewidth":0.6,"axes.grid":True,
    "grid.color":BORD,"grid.linewidth":0.35,
    "xtick.color":TX3,"ytick.color":TX3,
    "xtick.labelsize":7,"ytick.labelsize":7,
    "text.color":TEXT,"font.family":"monospace","lines.linewidth":1.8,
    "legend.fontsize":7,"legend.facecolor":SURF2,
    "legend.edgecolor":BORD,"legend.labelcolor":TX2,"figure.dpi":96,
})

H_MAT = np.array([[1,1],[1,-1]])/np.sqrt(2)

def norm(a,b):
    n=np.hypot(a,b); return (a/n,b/n) if n>1e-9 else (1.0,0.0)

def compute(ar,br,nb,ns,rng):
    a,b=norm(ar,br); p0,p1=a*a,b*b
    th=np.arctan2(abs(b),abs(a)); lv=2**nb
    dig=int(np.clip(round(p1*(lv-1)),0,lv-1))
    hs=H_MAT@np.array([a,b])
    shots=rng.choice([0,1],size=ns,p=[p0,p1])
    return dict(a=a,b=b,p0=p0,p1=p1,theta=th,lv=lv,dig=dig,
                bin=format(dig,f"0{nb}b"),hs=hs,shots=shots,nb=nb,ns=ns)

def prep(ax,title=""):
    ax.cla(); ax.set_facecolor(SURF)
    for s in ax.spines.values(): s.set_edgecolor(BORD); s.set_linewidth(0.6)
    ax.tick_params(colors=TX3,labelsize=7,length=2,pad=2)
    if title: ax.set_title(title,fontsize=9.5,color=TEXT,pad=5,
                           fontweight="bold",fontfamily="monospace")

def tpanel(ax,t=""):
    prep(ax,t); ax.set_xticks([]); ax.set_yticks([]); ax.grid(False)

def glow(ax,x,y,c,lw=2):
    for a_,w_ in [(0.07,lw+7),(0.04,lw+3)]: ax.plot(x,y,color=c,lw=w_,alpha=a_)
    ax.plot(x,y,color=c,lw=lw)

# ══════════════════════════════════════════════════════════
class App:
    def __init__(self):
        self.rng=np.random.default_rng(42)
        self.ar,self.br,self.nb,self.ns=0.707,0.707,3,100
        self.si=0; self.running=False; self.anim=None
        self.d=compute(self.ar,self.br,self.nb,self.ns,self.rng)
        self._build()
        self._draw()

    def _build(self):
        self.fig=plt.figure(figsize=(16,9.2))
        self.fig.canvas.manager.set_window_title("Quantum ADC Simulation")

        # title
        self.fig.text(0.5,0.975,"⚛  Quantum ADC — Interactive Simulation",
            ha="center",fontsize=13,color=BLUE,fontweight="bold",fontfamily="monospace")

        # 8-panel grid: 2 rows × 4 cols
        G=gridspec.GridSpec(2,4,figure=self.fig,
            top=0.945,bottom=0.115,left=0.025,right=0.978,
            hspace=0.52,wspace=0.38)

        self.ax=dict(
            bloch    = self.fig.add_subplot(G[0,0]),
            state    = self.fig.add_subplot(G[0,1]),
            hadamard = self.fig.add_subplot(G[0,2]),
            conclude = self.fig.add_subplot(G[0,3]),
            live     = self.fig.add_subplot(G[1,0]),
            conv     = self.fig.add_subplot(G[1,1]),
            shots    = self.fig.add_subplot(G[1,2]),
            deduct   = self.fig.add_subplot(G[1,3]),
        )

        # ── control strip ──────────────────────────────────
        def msl(rect,lbl,vmin,vmax,v0,c):
            ax_=self.fig.add_axes(rect)
            ax_.set_facecolor(SURF2)
            for s in ax_.spines.values(): s.set_edgecolor(BORD)
            sl=Slider(ax_,lbl,vmin,vmax,valinit=v0,color=c,track_color=SURF3,
                      handle_style={"facecolor":c,"edgecolor":BG,"size":11})
            sl.label.set_color(TX2); sl.label.set_fontsize(8)
            sl.label.set_fontfamily("monospace")
            sl.valtext.set_color(c); sl.valtext.set_fontsize(8)
            return sl

        self.sl_a  = msl([0.030,0.065,0.17,0.024],"α  (|0⟩)",-1,1,0.707,BLUE)
        self.sl_b  = msl([0.030,0.036,0.17,0.024],"β  (|1⟩)",-1,1,0.707,PURP)
        self.sl_bt = msl([0.230,0.065,0.14,0.024],"bits",1,6,3,AMBR)
        self.sl_n  = msl([0.230,0.036,0.14,0.024],"shots",10,500,100,TEAL)

        for sl in (self.sl_a,self.sl_b,self.sl_bt,self.sl_n):
            sl.on_changed(self._on_sl)

        ax_run=self.fig.add_axes([0.400,0.036,0.14,0.048])
        ax_rst=self.fig.add_axes([0.555,0.036,0.09,0.048])

        self.btn_run=Button(ax_run,"▶  Run",color=SURF3,hovercolor="#0a2f5a")
        self.btn_rst=Button(ax_rst,"↺ Reset",color=SURF3,hovercolor="#2a0a0a")
        self.btn_run.label.set_color(BLUE); self.btn_run.label.set_fontsize(9)
        self.btn_run.label.set_fontfamily("monospace")
        self.btn_rst.label.set_color(RED);  self.btn_rst.label.set_fontsize(9)
        self.btn_rst.label.set_fontfamily("monospace")
        self.btn_run.on_clicked(self._on_run)
        self.btn_rst.on_clicked(self._on_rst)

        # status bar
        ax_st=self.fig.add_axes([0.66,0.020,0.33,0.068])
        ax_st.set_facecolor(SURF2); ax_st.set_xticks([]); ax_st.set_yticks([])
        for s in ax_st.spines.values(): s.set_edgecolor(BORD)
        self._status=ax_st.text(0.5,0.5,"",transform=ax_st.transAxes,
            ha="center",va="center",fontsize=8,color=TX2,fontfamily="monospace")

    # ── handlers ───────────────────────────────────────────
    def _on_sl(self,_):
        self._stop()
        self.ar=self.sl_a.val; self.br=self.sl_b.val
        self.nb=max(1,int(round(self.sl_bt.val)))
        self.ns=int(round(self.sl_n.val))
        self.d=compute(self.ar,self.br,self.nb,self.ns,self.rng)
        self.si=0; self._draw()

    def _on_rst(self,_):
        self._stop()
        self.d=compute(self.ar,self.br,self.nb,self.ns,self.rng)
        self.si=0; self._draw()

    def _on_run(self,_):
        if self.running: self._stop(); return
        self.d=compute(self.ar,self.br,self.nb,self.ns,self.rng)
        self.si=0; self.running=True
        self.btn_run.label.set_text("■  Stop")
        self.btn_run.label.set_color(RED)
        def _f(_):
            self.si=min(self.si+max(1,self.ns//80),self.ns)
            self._draw()
            if self.si>=self.ns: self._stop()
        self.anim=FuncAnimation(self.fig,_f,interval=40,cache_frame_data=False)
        self.fig.canvas.draw_idle()

    def _stop(self):
        if self.anim: self.anim.event_source.stop(); self.anim=None
        self.running=False
        self.btn_run.label.set_text("▶  Run")
        self.btn_run.label.set_color(BLUE)

    # ── master draw ────────────────────────────────────────
    def _draw(self):
        d=self.d; si=self.si
        sf=d["shots"][:si]; emp=sf.mean() if si>0 else d["p1"]
        self._bloch(d)
        self._state(d)
        self._hadamard(d)
        self._conclude(d,si,emp)
        self._live(d,si,sf,emp)
        self._conv(d,si,sf)
        self._shots(d,si,sf)
        self._deduct(d,si,emp)
        self._status.set_text(
            f"α={d['a']:+.3f}  β={d['b']:+.3f}  θ={np.degrees(d['theta']):.1f}°"
            f"  P₁={d['p1']:.4f}  →  digit {d['dig']}  binary {d['bin']}"
            f"  ({d['nb']}-bit, {d['lv']} levels)   shots: {si}/{d['ns']}")
        self.fig.canvas.draw_idle()

    # ══════════════════════════════════════════════════════
    #  PANEL 1 — Bloch Sphere
    # ══════════════════════════════════════════════════════
    def _bloch(self,d):
        ax=self.ax["bloch"]
        prep(ax,"① Bloch Sphere  |ψ⟩=α|0⟩+β|1⟩")
        ax.set_aspect("equal"); ax.axis("off"); ax.grid(False)
        ax.set_xlim(-1.5,1.5); ax.set_ylim(-1.62,1.62)

        ax.add_patch(Circle((0,0),1,color=BORD,fill=False,lw=1.0))
        ax.add_patch(mpatches.Ellipse((0,0),2,0.44,color=BORD,fill=False,lw=0.5,ls="--"))
        ax.plot([0,0],[-1.1,1.1],color=TX3,lw=0.5)
        ax.plot([-1.1,1.1],[0,0],color=TX3,lw=0.5)
        ax.text(0,1.20,"|0⟩",ha="center",fontsize=10,color=BLUE,fontweight="bold",fontfamily="monospace")
        ax.text(0,-1.20,"|1⟩",ha="center",va="top",fontsize=10,color=PURP,fontweight="bold",fontfamily="monospace")

        th=d["theta"]; vx,vy=np.sin(th),np.cos(th)
        for al,lw in [(0.08,10),(0.04,5),(0.02,3)]:
            ax.annotate("",xy=(vx,vy),xytext=(0,0),
                arrowprops=dict(arrowstyle="-|>",color=PURP,lw=lw,mutation_scale=18,alpha=al))
        ax.annotate("",xy=(vx,vy),xytext=(0,0),
            arrowprops=dict(arrowstyle="-|>",color=PURP,lw=2.2,mutation_scale=18))

        ax.plot([vx,vx],[0,vy],color=BLUE,lw=0.8,ls="--",alpha=0.5)
        ax.plot([0,vx],[vy,vy],color=PURP,lw=0.8,ls="--",alpha=0.5)

        angs=np.linspace(np.pi/2,np.pi/2-th,80); r=0.28
        ax.plot(r*np.cos(angs),r*np.sin(angs),color=AMBR,lw=1.5)
        mid=np.pi/2-th/2
        ax.text(0.40*np.cos(mid),0.40*np.sin(mid)+0.02,
                f"θ={np.degrees(th):.1f}°",fontsize=7.5,color=AMBR,ha="center",fontfamily="monospace")

        ax.plot(vx,vy,"o",color=PURP,ms=8,zorder=7)
        ox=0.10 if vx>=0 else -0.10; ha="left" if vx>=0 else "right"
        ax.text(vx+ox,vy+0.08,f"({d['a']:.3f}, {d['b']:.3f})",
                fontsize=7,color=TX2,ha=ha,fontfamily="monospace")

        nv=d["p0"]+d["p1"]; ok=abs(nv-1)<0.01
        ax.text(0,-1.52,f"α²+β²={nv:.5f}  {'✓' if ok else '⚠'}",
                ha="center",fontsize=7.5,color=GREE if ok else RED,fontfamily="monospace")

    # ══════════════════════════════════════════════════════
    #  PANEL 2 — State Vector
    # ══════════════════════════════════════════════════════
    def _state(self,d):
        ax=self.ax["state"]
        prep(ax,"② State Vector  &  Born Rule")
        ax.set_xlabel("Component",labelpad=2)
        ax.set_ylabel("Value",labelpad=2)

        cats=["α\namplitude","β\namplitude","P₀=α²\nprob |0⟩","P₁=β²\nprob |1⟩"]
        vals=[d["a"],d["b"],d["p0"],d["p1"]]
        colors=[BLUE,PURP,BLUE,PURP]
        alphas=[0.85,0.85,0.5,0.5]
        hatches=["","","///","///"]

        x=np.arange(4)
        for xi,v,c,al,h in zip(x,vals,colors,alphas,hatches):
            ax.bar(xi,v,color=c,alpha=al,width=0.6,hatch=h,edgecolor=c,zorder=3)
            yp=v+(0.05 if v>=0 else -0.12)
            ax.text(xi,yp,f"{v:+.4f}",ha="center",fontsize=8,
                    color=c,fontweight="bold",fontfamily="monospace")

        ax.set_xticks(x); ax.set_xticklabels(cats,fontsize=7.5,color=TEXT)
        ax.axhline(0,color=BORD,lw=0.8)
        ax.axhline(1,color=GREE,lw=0.5,ls="--",alpha=0.4)
        ax.set_ylim(-1.22,1.38); ax.set_xlim(-0.6,3.6)

        ax.axvline(1.5,color=TX3,lw=0.7,ls="--",alpha=0.5)
        ax.text(0.23,1.28,"amplitudes",ha="center",fontsize=7.5,
                color=TX2,transform=ax.transAxes,fontfamily="monospace")
        ax.text(0.73,1.28,"probabilities",ha="center",fontsize=7.5,
                color=AMBR,transform=ax.transAxes,fontfamily="monospace")
        ax.text(0.5,-0.17,f"Born rule:  P₀={d['p0']:.4f}   P₁={d['p1']:.4f}",
                transform=ax.transAxes,ha="center",fontsize=8,
                color=TX2,fontfamily="monospace")

    # ══════════════════════════════════════════════════════
    #  PANEL 3 — Hadamard derivation graph
    # ══════════════════════════════════════════════════════
    def _hadamard(self,d):
        ax=self.ax["hadamard"]
        prep(ax,"③ Hadamard Gate  —  H|ψ⟩ Transformation")
        ax.set_xlabel("Amplitude input  α",labelpad=2)
        ax.set_ylabel("Output amplitude  α'  or  β'",labelpad=2)

        alphas=np.linspace(-1,1,400)
        # for each α, β = √(1-α²)  (positive branch)
        betas=np.sqrt(np.clip(1-alphas**2,0,1))
        alpha_out=(alphas+betas)/np.sqrt(2)   # α' = (α+β)/√2
        beta_out =(alphas-betas)/np.sqrt(2)   # β' = (α-β)/√2

        glow(ax,alphas,alpha_out,GREE,lw=1.8)
        glow(ax,alphas,beta_out, AMBR,lw=1.8)

        ax.axhline(0,color=BORD,lw=0.6)
        ax.axvline(0,color=BORD,lw=0.6)

        # mark current point
        a,b=d["a"],d["b"]; hs=d["hs"]
        ax.plot(a,hs[0],"o",color=GREE,ms=8,zorder=7)
        ax.plot(a,hs[1],"o",color=AMBR,ms=8,zorder=7)
        ax.text(a+0.04,hs[0]+0.04,f"α'={hs[0]:+.3f}",
                fontsize=7,color=GREE,fontfamily="monospace")
        ax.text(a+0.04,hs[1]-0.10,f"β'={hs[1]:+.3f}",
                fontsize=7,color=AMBR,fontfamily="monospace")

        # diagonal identity reference
        ax.plot([-1,1],[-1,1],color=TX3,lw=0.5,ls=":",alpha=0.5)

        ax.legend(handles=[
            Line2D([0],[0],color=GREE,lw=2,label="α'=(α+β)/√2"),
            Line2D([0],[0],color=AMBR,lw=2,label="β'=(α−β)/√2"),
        ],fontsize=7,loc="upper left")
        ax.set_xlim(-1.05,1.05); ax.set_ylim(-1.15,1.15)

        sq2=np.sqrt(2)
        ax.text(0.5,0.96,
            f"H=[[1,1],[1,−1]]/√2   α={a:.3f},β={b:.3f}  →  α'={hs[0]:+.4f}, β'={hs[1]:+.4f}",
            transform=ax.transAxes,ha="center",fontsize=7,color=TX2,fontfamily="monospace")

    # ══════════════════════════════════════════════════════
    #  PANEL 4 — Hadamard initialisation & conclusion
    # ══════════════════════════════════════════════════════
    def _conclude(self,d,si,emp):
        ax=self.ax["conclude"]
        tpanel(ax,"④ Hadamard  Init & Conclusion")
        sq2=np.sqrt(2); a,b=d["a"],d["b"]; hs=d["hs"]

        lines=[
            ("Initialisation:",               TX2,  True),
            (f"  α = {a:+.5f}",              BLUE, False),
            (f"  β = {b:+.5f}",              PURP, False),
            (f"  |ψ⟩ = α|0⟩ + β|1⟩",         TX2,  False),
            ("",                              TX3,  False),
            ("H Matrix:",                     TX2,  True),
            ("  H = (1/√2)[[1, 1],",          BLUE, False),
            ("             [1,−1]]",           BLUE, False),
            ("",                              TX3,  False),
            ("Calculation:",                  TX2,  True),
            (f"  α'=(α+β)/√2={hs[0]:+.5f}",  GREE, False),
            (f"  β'=(α−β)/√2={hs[1]:+.5f}",  AMBR, False),
            (f"  ‖H|ψ⟩‖²={hs[0]**2+hs[1]**2:.5f} ✓", GREE, True),
            ("",                              TX3,  False),
            ("Conclusion / ADC output:",      TX2,  True),
            (f"  P₁=sin²θ={d['p1']:.5f}",    PURP, False),
            (f"  digit=round(P₁×{d['lv']-1})", TX3, False),
            (f"       = {d['dig']}",          GREE, False),
            (f"  binary = \"{d['bin']}\"",    AMBR, True),
        ]
        y=0.96; dy=0.050
        for row in lines:
            txt,clr=row[0],row[1]; bold=row[2] if len(row)>2 else False
            if txt=="": y-=dy*0.4; continue
            ax.text(0.04,y,txt,transform=ax.transAxes,fontsize=8.2,
                    color=clr,va="top",fontfamily="monospace",
                    fontweight="bold" if bold else "normal")
            y-=dy

    # ══════════════════════════════════════════════════════
    #  PANEL 5 — Live Measurement histogram
    # ══════════════════════════════════════════════════════
    def _live(self,d,si,sf,emp):
        ax=self.ax["live"]
        prep(ax,f"⑤ Live Measurement  ({si}/{d['ns']} shots)")
        ax.set_xlabel("Outcome",labelpad=2); ax.set_ylabel("Count",labelpad=2)
        c0=int(np.sum(sf==0)); c1=int(np.sum(sf==1))
        bars=ax.bar([0,1],[c0,c1],color=[BLUE,PURP],alpha=0.78,width=0.5,edgecolor=SURF)
        ax.axhline(d["p0"]*d["ns"],color=BLUE, lw=1.2,ls="--",alpha=0.65,
                   label=f"Theo |0⟩={d['p0']*d['ns']:.0f}")
        ax.axhline(d["p1"]*d["ns"],color=PURP,lw=1.2,ls="--",alpha=0.65,
                   label=f"Theo |1⟩={d['p1']*d['ns']:.0f}")
        for bar,cnt in zip(bars,[c0,c1]):
            if cnt>0:
                ax.text(bar.get_x()+bar.get_width()/2,cnt+d["ns"]*0.016,
                        str(cnt),ha="center",va="bottom",fontsize=10,
                        color=TEXT,fontweight="bold",fontfamily="monospace")
        ax.set_xticks([0,1]); ax.set_xticklabels(["|0⟩","|1⟩"],fontsize=10,color=TEXT)
        ax.set_ylim(0,d["ns"]*1.22); ax.legend(loc="upper center",fontsize=7)
        if si>0:
            ax.text(0.5,0.94,f"emp P₁={emp:.4f}   theo={d['p1']:.4f}   Δ={abs(emp-d['p1']):.4f}",
                    transform=ax.transAxes,ha="center",fontsize=7.5,
                    color=GREE,fontfamily="monospace")

    # ══════════════════════════════════════════════════════
    #  PANEL 6 — Convergence
    # ══════════════════════════════════════════════════════
    def _conv(self,d,si,sf):
        ax=self.ax["conv"]
        prep(ax,"⑥ Convergence  —  Running P̂₁(N)")
        ax.set_xlabel("Shots  N",labelpad=2); ax.set_ylabel("Running P̂₁(N)",labelpad=2)
        ax.axhline(d["p1"],color=PURP,lw=1.4,ls="--",alpha=0.85,
                   label=f"Theoretical P₁={d['p1']:.4f}",zorder=2)
        if si>1:
            ns=np.arange(1,si+1); rp=np.cumsum(sf)/ns; env=1/np.sqrt(ns)
            ax.fill_between(ns,np.clip(d["p1"]-env,0,1),np.clip(d["p1"]+env,0,1),
                            color=PURP,alpha=0.10,label="±1/√N band")
            glow(ax,ns,rp,GREE,lw=1.8)
            ax.plot(si,rp[-1],"o",color=RED,ms=7,zorder=7)
            ax.text(si+d["ns"]*0.01,rp[-1],f" {rp[-1]:.4f}",
                    fontsize=7.5,color=RED,va="center",fontfamily="monospace")
        ax.set_xlim(-2,d["ns"]*1.06); ax.set_ylim(-0.06,1.14)
        ax.legend(loc="upper right",fontsize=7)
        ax.text(0.5,0.96,
                "Law of Large Numbers: P̂₁(N) → P₁  as N → ∞   |   σ ≈ 1/√N",
                transform=ax.transAxes,ha="center",fontsize=7.5,
                color=TX2,fontfamily="monospace")

    # ══════════════════════════════════════════════════════
    #  PANEL 7 — Shot-by-Shot dots
    # ══════════════════════════════════════════════════════
    def _shots(self,d,si,sf):
        ax=self.ax["shots"]
        prep(ax,"⑦ Shot-by-Shot Results  (each dot = 1 shot)")
        ax.grid(False); n=d["ns"]
        ncols=50; nrows=max(1,int(np.ceil(n/ncols)))
        ax.set_xlim(-1,ncols); ax.set_ylim(-1,nrows)
        ax.set_xticks([]); ax.set_yticks([])
        for i,s in enumerate(sf):
            ax.plot(i%ncols,nrows-1-(i//ncols),"o",
                    color=BLUE if s==0 else PURP,ms=6,alpha=0.88,
                    markeredgewidth=0.25,markeredgecolor=BG,zorder=3)
        for i in range(len(sf),n):
            ax.plot(i%ncols,nrows-1-(i//ncols),"o",
                    color=TX3,ms=3.5,alpha=0.18,zorder=2)
        c0=int(np.sum(sf==0)); c1=int(np.sum(sf==1))
        ax.legend(handles=[
            Line2D([0],[0],marker="o",color="w",markerfacecolor=BLUE,ms=8,
                   label=f"|0⟩ = {c0}"),
            Line2D([0],[0],marker="o",color="w",markerfacecolor=PURP,ms=8,
                   label=f"|1⟩ = {c1}"),
        ],loc="upper right",fontsize=8,facecolor=SURF2,edgecolor=BORD)

    # ══════════════════════════════════════════════════════
    #  PANEL 8 — Final Deduction
    # ══════════════════════════════════════════════════════
    def _deduct(self,d,si,emp):
        ax=self.ax["deduct"]
        tpanel(ax,"⑧ Final Deduction")
        emp_d=int(np.clip(round(emp*(d["lv"]-1)),0,d["lv"]-1))
        emp_b=format(emp_d,f"0{d['nb']}b")
        err_abs=abs(emp-d["p1"]); err_pct=err_abs/max(d["p1"],1e-6)*100
        quant_ok=abs(d["dig"]-d["p1"]*(d["lv"]-1))<=0.5
        conv_ok=err_abs<2/np.sqrt(max(si,1))
        v="✓ ACCURATE" if (quant_ok and conv_ok) else "⚠ MORE SHOTS NEEDED"
        vc=GREE if (quant_ok and conv_ok) else AMBR
        max_err=0.5/max(d["lv"]-1,1)

        lines=[
            ("ADC Formula:",            TX2,  True),
            (f"  d=round(P₁×(2ⁿ−1))",  TX3,  False),
            (f"  =round({d['p1']:.4f}×{d['lv']-1})", TX3, False),
            (f"  = {d['dig']}  →  \"{d['bin']}\"", GREE, True),
            ("",                        TX3,  False),
            ("Theoretical:",            TX2,  True),
            (f"  P₁={d['p1']:.5f}",     PURP, False),
            (f"  digit={d['dig']}",     GREE, False),
            (f"  binary={d['bin']}",    AMBR, False),
            ("",                        TX3,  False),
            (f"Empirical ({si} shots):", TX2, True),
            (f"  emp P₁={emp:.5f}",     GREE, False),
            (f"  emp dig={emp_d}",      GREE, False),
            (f"  |Δ|={err_abs:.5f} ({err_pct:.1f}%)",
             RED if err_pct>5 else GREE, False),
            ("",                        TX3,  False),
            ("ADC performance:",        TX2,  True),
            (f"  {d['nb']}-bit, max err ±{max_err:.4f}", TX3, False),
            (f"  quant OK? {'YES ✓' if quant_ok else 'NO ✗'}",
             GREE if quant_ok else RED, False),
            ("",                        TX3,  False),
            ("Verdict:",                TX2,  True),
            (f"  {v}",                  vc,   True),
        ]
        y=0.96; dy=0.045
        for row in lines:
            txt,clr=row[0],row[1]; bold=row[2] if len(row)>2 else False
            if txt=="": y-=dy*0.4; continue
            ax.text(0.04,y,txt,transform=ax.transAxes,fontsize=8.2,
                    color=clr,va="top",fontfamily="monospace",
                    fontweight="bold" if bold else "normal")
            y-=dy

def main():
    app=App()
    plt.tight_layout(rect=[0,0.10,1,0.97])
    plt.show()

if __name__=="__main__":
    main()
