"""Create 300-DPI PNG and vector PDF research figures from saved V1/V2/V3/V4/V5 results."""
from __future__ import annotations
import json, math, os
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont

OUT = Path("runs/nscrpo_finalization/figures")
DATA = Path("runs/nscrpo_finalization/matched_validation_comparison.json")
W, H, SCALE = 1200, 700, 3
COLORS = ["#2878b5", "#59a14f", "#e15759", "#f28e2b", "#8064a2", "#76b7b2", "#9c755f", "#bab0ab", "#edc948", "#4e79a7", "#ff9da7"]
POLICY_COLORS = {
    "propagation":"#2878b5", "congestion":"#59a14f", "qos_current":"#e15759", "lifetime":"#f28e2b",
    "queue_forecast":"#8064a2", "predictive":"#76b7b2", "linear_q":"#9c755f", "ns_crpo":"#d62728",
    "Ground-access symbolic V2":"#edc948", "NS-CRPO V3 continuous pilot":"#4e79a7",
    "NS-CRPO V4 categorical pilot":"#ff9da7", "NS-CRPO V5 tuned categorical pilot":"#9467bd"}
LABELS = {"propagation":"Propagation", "congestion":"Congestion", "qos_current":"QoS Current", "lifetime":"Lifetime",
          "queue_forecast":"Queue Forecast", "predictive":"Predictive", "linear_q":"Linear Q", "ns_crpo":"Compact NS-CRPO V1",
          "Ground-access symbolic V2":"Ground-access symbolic V2", "NS-CRPO V3 continuous pilot":"Compact selector V3",
          "NS-CRPO V4 categorical pilot":"Categorical V4", "NS-CRPO V5 tuned categorical pilot":"Tuned categorical V5"}


def rgb(h):
    h=h.lstrip("#"); return tuple(int(h[i:i+2],16) for i in (0,2,4))


class Figure:
    def __init__(self, title, subtitle=""):
        self.image=Image.new("RGB",(W*SCALE,H*SCALE),(255,255,255)); self.d=ImageDraw.Draw(self.image)
        self.ops=[]
        self.text(title, 42, 25, 23, "#1c2833", True)
        if subtitle: self.text(subtitle,42,61,11,"#5b6570")
    def line(self,x1,y1,x2,y2,color="#cbd2d8",width=1):
        self.d.line((x1*SCALE,y1*SCALE,x2*SCALE,y2*SCALE),fill=rgb(color),width=max(1,int(width*SCALE)))
        self.ops.append(("line",x1,y1,x2,y2,color,width))
    def rect(self,x,y,w,h,color,outline=None,width=1):
        self.d.rectangle((x*SCALE,y*SCALE,(x+w)*SCALE,(y+h)*SCALE),fill=rgb(color) if color else None,
                         outline=rgb(outline) if outline else None,width=max(1,int(width*SCALE)))
        self.ops.append(("rect",x,y,w,h,color,outline,width))
    def text(self,text,x,y,size=11,color="#25313a",bold=False,anchor=None):
        text=str(text).encode("ascii","replace").decode("ascii")
        fontpath=os.path.join(os.environ.get("WINDIR",r"C:\Windows"),"Fonts","arialbd.ttf" if bold else "arial.ttf")
        try: font=ImageFont.truetype(fontpath,size*SCALE)
        except OSError: font=ImageFont.load_default()
        self.d.text((x*SCALE,y*SCALE),text,font=font,fill=rgb(color),anchor=anchor)
        self.ops.append(("text",text,x,y,size,color,bold))
    def save(self,name):
        OUT.mkdir(parents=True,exist_ok=True)
        self.image.save(OUT/f"{name}.png",dpi=(300,300),optimize=True)
        self._pdf(OUT/f"{name}.pdf")
    def _pdf(self,path):
        scale=.72; parts=[f"q {scale} 0 0 {scale} 0 0 cm\n"]
        for op in self.ops:
            if op[0]=="line":
                _,x1,y1,x2,y2,c,w=op; r,g,b=rgb(c); parts.append(f"{r/255:.4f} {g/255:.4f} {b/255:.4f} RG {w:g} w {x1:g} {H-y1:g} m {x2:g} {H-y2:g} l S\n")
            elif op[0]=="rect":
                _,x,y,w,h,fill,stroke,lw=op
                if fill:
                    r,g,b=rgb(fill); parts.append(f"{r/255:.4f} {g/255:.4f} {b/255:.4f} rg ")
                if stroke:
                    r,g,b=rgb(stroke); parts.append(f"{r/255:.4f} {g/255:.4f} {b/255:.4f} RG {lw:g} w ")
                parts.append(f"{x:g} {H-y-h:g} {w:g} {h:g} re {'B' if fill and stroke else 'f' if fill else 'S'}\n")
            else:
                _,txt,x,y,size,c,bold=op; r,g,b=rgb(c); clean=txt.replace("\\","\\\\").replace("(","\\(").replace(")","\\)")
                parts.append(f"BT /F1 {size:g} Tf {r/255:.4f} {g/255:.4f} {b/255:.4f} rg 1 0 0 1 {x:g} {H-y-size:g} Tm ({clean}) Tj ET\n")
        parts.append("Q\n"); stream="".join(parts).encode("latin-1","replace")
        objs=[b"<< /Type /Catalog /Pages 2 0 R >>",b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
              f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 {W*.72:g} {H*.72:g}] /Resources << /Font << /F1 5 0 R >> >> /Contents 4 0 R >>".encode(),
              f"<< /Length {len(stream)} >>\nstream\n".encode()+stream+b"endstream",b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>"]
        out=bytearray(b"%PDF-1.4\n%\xe2\xe3\xcf\xd3\n"); offsets=[0]
        for i,obj in enumerate(objs,1): offsets.append(len(out)); out+=f"{i} 0 obj\n".encode()+obj+b"\nendobj\n"
        xref=len(out); out+=f"xref\n0 {len(objs)+1}\n0000000000 65535 f \n".encode()
        for off in offsets[1:]: out+=f"{off:010d} 00000 n \n".encode()
        out+=f"trailer\n<< /Size {len(objs)+1} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n".encode(); path.write_bytes(out)


def axes(fig,x,y,w,h,ymax,yticks,ylabel):
    fig.line(x,y,x,y+h,"#697781",1.2); fig.line(x,y+h,x+w,y+h,"#697781",1.2)
    for t in yticks:
        yy=y+h-(t/ymax)*h; fig.line(x,yy,x+w,yy,"#e6eaed",.8); fig.text(str(t),x-31,yy-7,9,"#56636d",anchor="rm")
    fig.text(ylabel,x-54,y+h/2-4,10,"#3e4b55")
    return lambda v:y+h-(v/ymax)*h


def main():
    data=json.loads(DATA.read_text()); scenarios=data["scenarios"]
    names=["propagation","congestion","qos_current","lifetime","queue_forecast","predictive","linear_q","ns_crpo","Ground-access symbolic V2","NS-CRPO V5 tuned categorical pilot"]
    # 1: Compliance small multiples, fixed validation seeds.
    f=Figure("Validation deadline compliance by scenario and policy","Exact fixed-seed validation results; separate Control and Realtime panels; untrained initialization omitted")
    panel_w=520; forx=[75,650]
    for pi,(metric,title) in enumerate((("ctrl_on_time_generated","Control on-time (%)"),("rt_on_time_generated","Realtime on-time (%)"))):
        x0=forx[pi]; yy=lambda v: 580-v*3.9
        f.text(title,x0,105,15,"#23313b",True)
        for tick in (0,20,40,60,80,100):
            y=yy(tick); f.line(x0+35,y,x0+515,y,"#e5e9ec",.8); f.text(tick,x0+25,y-6,9,"#56636d",anchor="rm")
        for si,s in enumerate(scenarios):
            gx=x0+70+si*88; f.text(s["scenario_id"].replace("val_",""),gx+14,592,9,"#3d4a53")
            for j,name in enumerate(names):
                val=s["policies"][name]["metrics"].get(metric)
                if val is None: continue
                bx=gx+j*7.3; by=yy(100*val); f.rect(bx,by,6,580-by,POLICY_COLORS[name])
        f.line(x0+35,580,x0+515,580,"#697781",1)
    for i,name in enumerate(names):
        x=42+(i%5)*225; y=625+(i//5)*24; f.rect(x,y,12,12,POLICY_COLORS[name]); f.text(LABELS[name],x+18,y-2,9)
    f.save("validation_compliance")
    # 2: Realtime validation overload comparisons.
    s=next(x for x in scenarios if x["scenario_id"]=="val_004"); f=Figure("Validation overload: Realtime on-time delivery","1500 generated Realtime packets; common 100 ms deadline; V3/V4/V5 select the QoS Current expert")
    ymap=axes(f,300,135,750,430,100,(0,20,40,60,80,100),"On-time (%)")
    order=["propagation","congestion","qos_current","lifetime","queue_forecast","predictive","linear_q","ns_crpo","Ground-access symbolic V2","NS-CRPO V3 continuous pilot","NS-CRPO V4 categorical pilot","NS-CRPO V5 tuned categorical pilot"]
    for i,name in enumerate(order):
        val=100*s["policies"][name]["metrics"]["rt_on_time_generated"]; y=ymap(val); x=325+i*60
        f.rect(x,y,36,565-y,POLICY_COLORS[name]); f.text(f"{val:.1f}",x+18,y-18,9,"#26333b",anchor="mm"); f.text(str(i+1),x+18,572,9,"#26333b",anchor="mm")
        f.text(f"{i+1}. {LABELS[name]}",70,150+i*33,10,POLICY_COLORS[name])
    f.save("overload_realtime_compliance")
    # 3: QoS / Bulk trade-off on stress cases.
    f=Figure("Reliability and Bulk goodput trade-off on stress scenarios","Each point is a matched policy replay; Burst=val_002, overload=val_004")
    for si,sid in enumerate(("val_002","val_004")):
        s=next(x for x in scenarios if x["scenario_id"]==sid); x0=125+si*555; ymap=axes(f,x0,150,430,390,100,(0,20,40,60,80,100),"Realtime on-time (%)")
        f.text("Burst" if si==0 else "Overload",x0+180,112,14,"#27333b",True)
        for name in names:
            m=s["policies"][name]["metrics"]; x=x0+(m["bulk_kbps"]-5000)/8000*430; y=ymap(100*m["rt_on_time_generated"])
            f.rect(x-5,y-5,10,10,POLICY_COLORS[name]);
            if name in ("qos_current","predictive","linear_q","ns_crpo","Ground-access symbolic V2","NS-CRPO V5 tuned categorical pilot"):
                f.text(LABELS[name],x+7,y-7,8,"#28343d")
        f.text("Bulk goodput (kbps)",x0+140,562,10,"#3e4b55")
    f.save("stress_reliability_throughput")
    # 4: Packet outcomes for overload realtime.
    f=Figure("Validation overload Realtime packet outcomes","Counts are generated-packet based; Late includes delivered after deadline; categories are disjoint")
    policies=["qos_current","predictive","linear_q","ns_crpo","Ground-access symbolic V2","NS-CRPO V5 tuned categorical pilot"]
    chartx,chartw,base=180,900,555; ymax=1500
    for tick in (0,300,600,900,1200,1500):
        y=base-tick/ymax*350; f.line(chartx,y,chartx+chartw,y,"#e5e9ec",.8); f.text(tick,chartx-10,y-6,9,"#56636d",anchor="rm")
    vals=[]
    for name in policies:
        c=s["policies"][name]["classes"]["realtime"]; delivered=c.get("delivered",0); on=c.get("on_time",0); drop=c.get("dropped",0); late=max(0,delivered-on)
        vals.append((name,on,late,drop))
    for i,(name,on,late,drop) in enumerate(vals):
        x=220+i*140; y=base
        for v,col in ((on,"#59a14f"),(late,"#f28e2b"),(drop,"#e15759")):
            h=v/ymax*350; y-=h; f.rect(x,y,70,h,col)
        f.text(LABELS[name],x+35,565,8,"#27333b",anchor="mt")
    for i,(lab,col) in enumerate((("On time","#59a14f"),("Late","#f28e2b"),("Dropped","#e15759"))):
        x=300+i*175; f.rect(x,615,12,12,col); f.text(lab,x+18,612,10)
    f.save("overload_realtime_packet_outcomes")
    # 5: Realtime P95 latency heatmap.
    f=Figure("Realtime delivered-packet P95 latency","Milliseconds; high latency is shown alongside on-time compliance and drop counts")
    hm_names=["propagation","congestion","qos_current","predictive","linear_q","ns_crpo","Ground-access symbolic V2","NS-CRPO V5 tuned categorical pilot"]
    x0,y0,cellw,cellh=260,145,155,48
    for j,s in enumerate(scenarios): f.text(s["scenario_id"],x0+j*cellw+70,120,9,"#394650",anchor="mm")
    for i,name in enumerate(hm_names):
        f.text(LABELS[name],35,y0+i*cellh+14,9,"#303c45")
        for j,s in enumerate(scenarios):
            v=s["policies"][name]["metrics"].get("latency_ms_p95")
            if v is None: continue
            t=max(0,min(1,(v-70)/280)); col=(int(45+200*t),int(160-80*t),int(210-130*t)); hx=x0+j*cellw; hy=y0+i*cellh
            f.rect(hx,hy,140,38,"#%02x%02x%02x"%col); f.text(f"{v:.0f}",hx+70,hy+12,10,"#ffffff" if t>.42 else "#20313b",True,anchor="mm")
    f.save("realtime_p95_heatmap")
    # 6: PPO training / validation curves and optimizer diagnostics.
    f=Figure("PPO pilot learning and constraint diagnostics","Three independently seeded/configured attempts; validation at 2560 and 5000 transitions; no confirmation data")
    histories={"V3 continuous":Path("runs/v3_pilot/compact_expert_selector_seed42/train_history.json"),
               "V4 categorical":Path("runs/v4_pilot/compact_categorical_experts_seed42/train_history.json"),
               "V5 tuned categorical":Path("runs/v5_pilot/categorical_tuned_seed43/train_history.json")}
    chartx,chartw,top,bottom=95,980,145,500
    for tick in (0,25,50,75,100):
        y=bottom-tick/100*(bottom-top); f.line(chartx,y,chartx+chartw,y,"#e5e9ec",.8); f.text(tick,chartx-12,y-6,9,"#56636d",anchor="rm")
    for ri,(label,path) in enumerate(histories.items()):
        raw=json.loads(path.read_text()); basecolor=COLORS[ri]
        for row in raw:
            if row.get("val_rt_on_time_pct") is None: continue
            x=chartx+row["steps_done"]/5000*chartw; y=bottom-row["val_rt_on_time_pct"]/100*(bottom-top); f.rect(x-5,y-5,10,10,basecolor)
            f.text(f"{row['val_rt_on_time_pct']:.1f}%",x+7,y-7,8,basecolor)
        f.line(chartx+chartw-270,155+ri*26,chartx+chartw-245,155+ri*26,basecolor,2); f.text(label,chartx+chartw-238,149+ri*26,9)
    f.text("Transitions",490,518,10,"#3e4b55")
    f.text("Validation Realtime compliance (%)",26,290,10,"#3e4b55")
    f.save("training_validation_compliance")
    # 7: Advantage scale, multiplier, KL from V5.
    f=Figure("V5 PPO optimization diagnostics","Raw and multiplier-weighted advantage standard deviations and dual updates from actual training history")
    raw=json.loads(Path("runs/v5_pilot/categorical_tuned_seed43/train_history.json").read_text()); x0,y0,cw,ch=100,150,980,400
    maxv=max(row["adv_reward_std"] for row in raw)*1.1
    ymap=axes(f,x0,y0,cw,ch,maxv,(0,5,10,15,20,25),"Advantage std")
    for series,col in (("adv_reward_std","#2878b5"),("adv_realtime_weighted_std","#e15759"),("adv_control_weighted_std","#59a14f")):
        pts=[]
        for i,row in enumerate(raw):
            x=x0+i/(len(raw)-1)*cw; y=ymap(row[series]); pts.append((x,y))
        for a,b in zip(pts,pts[1:]): f.line(*a,*b,col,2)
        for x,y in pts: f.rect(x-3,y-3,6,6,col)
    for i,(lab,col) in enumerate((("Reward advantage","#2878b5"),("Weighted Realtime cost","#e15759"),("Weighted Control cost","#59a14f"))):
        f.rect(130+i*210,595,12,12,col); f.text(lab,148+i*210,592,9)
    f.save("v5_ppo_advantage_scales")
    # 8: Action-space marginal headroom, strictly hindsight.
    oracle=json.loads(Path("runs/nscrpo_finalization/expert_menu_headroom.json").read_text())
    f=Figure("Causal expert-menu validation headroom","Episode-level hindsight envelope by class; not jointly achievable or deployable")
    x0,y0,w,h=180,140,850,410; ymap=axes(f,x0,y0,w,h,100,(0,20,40,60,80,100),"On-time (%)")
    for i,row in enumerate(oracle["scenarios"]):
        x=x0+70+i*165; vals=[row["qos_current_control_pct"],row["best_control_on_time_pct"],row["qos_current_realtime_pct"],row["best_realtime_on_time_pct"]]
        cols=["#2878b5","#4e79a7","#e15759","#ff9da7"]
        for j,(v,c) in enumerate(zip(vals,cols)):
            by=ymap(v); f.rect(x+j*23,by,18,550-by,c)
        f.text(row["scenario_id"],x+35,565,9,"#3e4b55",anchor="mm")
    for i,(lab,col) in enumerate((("QoS Current Control","#2878b5"),("Best menu Control","#4e79a7"),("QoS Current Realtime","#e15759"),("Best menu Realtime","#ff9da7"))):
        f.rect(100+i*245,620,12,12,col); f.text(lab,118+i*245,617,9)
    f.save("expert_menu_hindsight_headroom")
    # 9: Access delay attribution, user-provided V1 audit figures.
    f=Figure("Late Realtime latency attribution (V1 audit)","Validation overload diagnostic: only queue components with packet-trace attribution are separated")
    components=[("Ground-link queue",65.85,"#e15759"),("ISL queue",0.28,"#2878b5"),("Remaining end-to-end latency",134.13-65.85-.28,"#bab0ab")]
    x0,y0,w,h=170,185,840,300; x= x0
    for name,val,col in components:
        bw=w*val/134.13; f.rect(x,y0,bw,h,col); f.text(f"{name}: {val:.2f} ms",x+bw/2,y0+h/2-10,12,"#ffffff" if col!="#bab0ab" else "#26343c",True,anchor="mm"); x+=bw
    f.text("Average late Realtime packet latency: 134.13 ms",170,530,13,"#303b44",True)
    f.text("Ground-link queue is 49.1% of total latency; ISL queue is 0.21%. The unassigned remainder includes",170,570,10,"#52616b")
    f.text("propagation, scheduler effects, routing path, and other queue components not isolated by current trace attribution.",170,590,10,"#52616b")
    f.save("v1_late_realtime_access_attribution")
    # 10: Complexity vs compute, measured where present.
    f=Figure("Model size and routing computation","Parameter counts and decision/inference time where reported; blank values mean no comparable model-timing field")
    selected=[("linear_q","linear_q"),("ns_crpo","ns_crpo"),("qos_current","qos_current"),("predictive","predictive")]
    mvals=[]
    for name,_ in selected:
        mvals.append((name,next(s for s in scenarios if s["scenario_id"]=="val_004")["policies"][name]["metrics"]))
    for i,(name,m) in enumerate(mvals):
        y=160+i*75; f.text(LABELS[name],95,y+8,10); params=m.get("parameter_count") or 0; decision=m.get("decision_ms_mean") or 0
        f.rect(260,y,math.log10(params+1)*95,18,POLICY_COLORS[name]); f.text(f"{params:.0f} params" if params else "heuristic",270+math.log10(params+1)*95,y+2,9)
        f.rect(730,y, min(250,decision/500*250),18,POLICY_COLORS[name]); f.text(f"{decision:.1f} ms decision",740+min(250,decision/500*250),y+2,9)
    f.text("log-scale model parameter count",260,110,10); f.text("Average controller decision time",730,110,10)
    f.save("model_complexity_and_compute")
    manifest={"figure_count":10,"formats":["PNG 300 DPI","vector PDF"],"data_source":str(DATA),"output_dir":str(OUT),"files":sorted(p.name for p in OUT.iterdir() if p.suffix in (".png",".pdf"))}
    (OUT/"manifest.json").write_text(json.dumps(manifest,indent=2))
    print(json.dumps(manifest,indent=2))


if __name__=="__main__": main()
