"""Generate print-ready AM-DDQN result figures (Pillow-only, from archived/raw metrics)."""
from pathlib import Path
import json, math
from PIL import Image, ImageDraw, ImageFont
OUT=Path('results/AM-DDQN/figures');OUT.mkdir(parents=True,exist_ok=True)
DATA=json.loads(Path('results/AM-DDQN/metrics.json').read_text(encoding='utf-8'))
rows=DATA['scenario_metrics']; aggs={x['policy_id']:x for x in DATA['aggregates']}
policies=DATA['policy_ids']; labels={x['policy_id']:x['policy'] for x in DATA['aggregates']}
NAVY='#102132'; PANEL='#182d40'; GRID='#345066'; TEXT='#eef4f7'; MUTED='#a8bbc8'; CYAN='#53d8cf'; GOLD='#ffbf69'; BLUE='#69a9ff'; RED='#ff6f77'; GREEN='#8ee3a1'; PURPLE='#bb9cff'; COLORS=[CYAN,BLUE,GOLD,GREEN,RED,PURPLE,'#e8df7a','#ff9c70','#77d7aa','#e2a4db']
fontpath='C:/Windows/Fonts/segoeui.ttf'
def font(sz,bold=False):
 path='C:/Windows/Fonts/segoeuib.ttf' if bold else fontpath
 try:return ImageFont.truetype(path,sz)
 except:return ImageFont.load_default()
def canvas(title,subtitle=None):
 im=Image.new('RGB',(1800,1050),NAVY);d=ImageDraw.Draw(im)
 d.text((90,55),title,font=font(42,True),fill=TEXT)
 if subtitle:d.text((92,112),subtitle,font=font(22),fill=MUTED)
 d.line((90,158,1710,158),fill=GRID,width=2)
 d.text((90,1000),'QoS-LEO Routing · AM-DDQN historical evaluation · source data and caveats in results/AM-DDQN',font=font(16),fill=MUTED)
 return im,d
def save(im,name):
 p=OUT/(name+'.png');im.save(p,dpi=(300,300),optimize=True)
 im.save(OUT/(name+'.pdf'),format='PDF',resolution=300.0)
def wrap(text,maxlen=18):
 words=text.split(); lines=[];cur=''
 for w in words:
  if cur and len(cur)+len(w)+1>maxlen:lines.append(cur);cur=w
  else:cur=(cur+' '+w).strip()
 if cur:lines.append(cur)
 return lines
def bars(name,title,subtitle,series,ylabel,percent=False):
 im,d=canvas(title,subtitle);x0,y0,x1,y1=150,245,1680,835
 d.line((x0,y1,x1,y1),fill=MUTED,width=2)
 vals=[v for k,vs in series for v in vs if v is not None];mx=max(vals or [1]);top=100 if percent else 0
 ymax=100 if percent else mx*1.18
 for j in range(6):
  y=y1-(y1-y0)*j/5; val=ymax*j/5
  d.line((x0,y,x1,y),fill=GRID,width=1);d.text((70,y-12),f'{val:.0f}' if percent else f'{val:.1f}',font=font(16),fill=MUTED)
 n=len(policies);group=(x1-x0)/n;bw=min(38,group/(len(series)*1.7))
 for i,pid in enumerate(policies):
  center=x0+(i+.5)*group
  for k,(sname,vs) in enumerate(series):
   v=vs[i]
   if v is None:continue
   h=max(1,(y1-y0)*v/ymax);x=center+(k-(len(series)-1)/2)*(bw+5)-bw/2
   d.rounded_rectangle((x,y1-h,x+bw,y1),radius=5,fill=COLORS[k%len(COLORS)])
   d.text((x+bw/2,y1-h-25),f'{v:.1f}',font=font(13),fill=TEXT,anchor='mm')
  lines=wrap(labels[pid],17)
  for li,line in enumerate(lines):d.text((center,y1+22+li*22),line,font=font(14),fill=MUTED,anchor='mt')
 legx=150
 for k,(sn,_) in enumerate(series):
  xx=legx+k*260;d.rectangle((xx,195,xx+20,215),fill=COLORS[k%len(COLORS)]);d.text((xx+30,193),sn,font=font(17),fill=TEXT)
 d.text((35,490),ylabel,font=font(18),fill=MUTED)
 save(im,name)
def grouped_vals(metric):return [aggs[p].get(metric) for p in policies]
# 01 System architecture
im,d=canvas('AM-DDQN: adaptive multipath routing architecture','Frozen 9,925-parameter Double-DQN policy; trained actions control only Realtime flow split')
boxes=[(100,300,410,550,'ns-3 observation\nqueues · flows · topology\npacket outcomes'),(500,300,810,550,'Causal compact state\n51 network/access +\n22 path + 7 temporal'),(900,300,1190,550,'Online Q network\n80 → 64 → 64 → 5\nLayerNorm + SiLU'),(1280,300,1680,550,'Direct action\n0 / 25 / 40 / 50 / 75%\nalternate Realtime share')]
for x,y,x2,y2,t in boxes:
 d.rounded_rectangle((x,y,x2,y2),radius=20,fill=PANEL,outline=CYAN,width=3)
 for i,line in enumerate(t.split('\n')):d.text(((x+x2)/2,y+55+i*48),line,font=font(25 if i==0 else 19,i==0),fill=TEXT if i==0 else MUTED,anchor='mm')
for x in (420,820,1200):d.line((x,425,x+70,425),fill=GOLD,width=7);d.polygon([(x+70,410),(x+95,425),(x+70,440)],fill=GOLD)
d.rounded_rectangle((410,680,1370,850),radius=16,fill='#183528',outline=GREEN,width=3)
d.text((890,725),'Double-DQN learning loop',font=font(25,True),fill=GREEN,anchor='mm');d.text((890,777),'actual packet reward → scenario-balanced replay → online/target update',font=font(21),fill=TEXT,anchor='mm')
d.line((1510,550,1510,640,1370,640,1370,760),fill=BLUE,width=4);d.polygon([(1356,748),(1370,770),(1384,748)],fill=BLUE)
d.text((895,915),'Control and Bulk routes remain QoS Current · hybrid EDF-DRR unchanged · route trees refresh every 50 ms',font=font(19),fill=MUTED,anchor='mm');save(im,'01_system_architecture')
# 02 MLP architecture
im,d=canvas('Compact Double-DQN network','Input schema: 80 values · 5 direct split actions · 9,925 trainable parameters')
layer=[('Input',80,150),('Dense',64,560),('Dense',64,1030),('Q values',5,1510)]
for name,n,x in layer:
 y=530-n*3
 d.rounded_rectangle((x-95,y,x+95,y+n*3+25),radius=15,fill=PANEL,outline=COLORS[layer.index((name,n,x))],width=3)
 d.text((x,440),name,font=font(24,True),fill=TEXT,anchor='mm');d.text((x,585),f'{n} units',font=font(18),fill=MUTED,anchor='mm')
for x in (245,655,1125):d.line((x,530,x+210,530),fill=GOLD,width=5);d.polygon([(x+210,518),(x+232,530),(x+210,542)],fill=GOLD)
d.text((800,760),'Hidden blocks: Linear → LayerNorm → SiLU; output head is linear',font=font(24),fill=TEXT,anchor='mm')
d.text((800,830),'Action order: 0%, 25%, 40%, 50%, 75% Realtime alternate path',font=font(21),fill=MUTED,anchor='mm');save(im,'02_neural_architecture')
# 03 training reward & validation
hist=[]
for stage in ('stage_1750','stage_2000'):
 p=Path('archive/runs/realtime_split_dqn_v22')/stage/'episode_history.json'
 if p.exists():hist.extend(json.loads(p.read_text(encoding='utf-8')))
if hist:
 im,d=canvas('Recorded training episode rewards','Only logged continuation episodes are shown; no synthetic points are inserted')
 pts=[(i,float(x['episode_reward'])) for i,x in enumerate(hist)];ys=[v for _,v in pts];mn=min(ys);mx=max(ys);x0,y0,x1,y1=150,230,1680,840
 for j in range(6):
  y=y1-(y1-y0)*j/5;v=mn+(mx-mn)*j/5;d.line((x0,y,x1,y),fill=GRID);d.text((80,y-10),f'{v:.1f}',font=font(16),fill=MUTED)
 coords=[(x0+i*(x1-x0)/max(len(ys)-1,1),y1-(v-mn)/(max(mx-mn,1e-9))*(y1-y0)) for i,v in pts]
 if len(coords)>1:d.line(coords,fill=CYAN,width=4)
 for x,y in coords:d.ellipse((x-4,y-4,x+4,y+4),fill=GOLD)
 d.text((900,895),f'{len(hist)} recorded episodes from stages 1750 and 2000 · reward is per-scenario episode sum',font=font(18),fill=MUTED,anchor='mm');save(im,'03_training_reward_history')
# 04 validation progression
steps=[]
for n in (1500,1750,2000,2250,2500,3000):
 p=Path('archive/runs/realtime_split_dqn_v22')/f'validation_step_{n}'/'evaluation.json'
 if not p.exists():continue
 e=json.loads(p.read_text(encoding='utf-8'));rs=e['scenario_results'];steps.append((n,sum(x['realtime_on_time_pct'] for x in rs)/len(rs),sum(x['control_on_time_pct'] for x in rs)/len(rs)))
if steps:
 im,d=canvas('Validation QoS by Double-DQN checkpoint','Five validation scenarios · macro average · no validation gradients')
 x0,y0,x1,y1=180,260,1650,800
 for j in range(6):
  y=y1-(y1-y0)*j/5;v=50+50*j/5;d.line((x0,y,x1,y),fill=GRID);d.text((105,y-10),str(int(v)),font=font(16),fill=MUTED)
 for idx,(label,col,pos) in enumerate([('Realtime',CYAN,1),('Control',GOLD,2)]):
  coords=[]
  for i,item in enumerate(steps):
   x=x0+i*(x1-x0)/max(len(steps)-1,1);v=item[pos];y=y1-(v-50)/50*(y1-y0);coords.append((x,y));d.ellipse((x-8,y-8,x+8,y+8),fill=col);d.text((x,y-29),f'{v:.1f}%',font=font(16),fill=TEXT,anchor='mm')
  if len(coords)>1:d.line(coords,fill=col,width=4)
  d.line((1240,205+idx*35,1270,205+idx*35),fill=col,width=5);d.text((1280,192+idx*35),label,font=font(18),fill=TEXT)
 for i,item in enumerate(steps):d.text((x0+i*(x1-x0)/max(len(steps)-1,1),y1+25),str(item[0])+' decisions',font=font(16),fill=MUTED,anchor='mt')
 save(im,'04_validation_progression')
# 05/06 main policy comparisons
bars('05_realtime_compliance','Realtime deadline compliance','Historical confirmation · pooled packet-count rate and equal-weight scenario macro', [('Pooled',[aggs[p]['realtime_compliance_pooled_pct'] for p in policies]),('Macro',[aggs[p]['realtime_compliance_macro_pct'] for p in policies])], 'On-time (%)',True)
bars('06_control_compliance','Control deadline compliance','Historical confirmation · pooled packet-count rate and equal-weight scenario macro',[('Pooled',[aggs[p]['control_compliance_pooled_pct'] for p in policies]),('Macro',[aggs[p]['control_compliance_macro_pct'] for p in policies])],'On-time (%)',True)
# 07 PDR + goodput
bars('07_delivery_goodput','Packet delivery and Bulk goodput','Macro across five scenarios · goodput from canonical per-class payload accounting',[('Realtime PDR',[aggs[p]['realtime_pdr_macro_pct'] for p in policies]),('Overall PDR',[aggs[p]['overall_pdr_macro_pct'] for p in policies]),('Bulk goodput / 100',[aggs[p]['bulk_goodput_macro_kbps']/100 for p in policies])],'Percent; Bulk kbps ÷ 100',False)
# 08 scenario heatmap
im,d=canvas('Realtime compliance by scenario and policy','Scenario names map to low-feasible, nominal, burst, handover and overload')
scs=DATA['scenario_ids'];names=['Low feasible','Nominal','Burst','Handover','Overload'];lookup={(r['scenario_id'],r['policy_id']):r['realtime_compliance_pct'] for r in rows};x0,y0=470,250;cw=230;rh=66
for j,sn in enumerate(names):d.text((x0+j*cw+cw/2,y0-28),sn,font=font(18,True),fill=TEXT,anchor='mm')
for i,pid in enumerate(policies):
 yy=y0+i*rh;d.text((x0-20,yy+rh/2),labels[pid],font=font(17),fill=TEXT,anchor='rm')
 for j,sc in enumerate(scs):
  v=lookup[(sc,pid)];t=max(0,min(1,(v-20)/80));col=(int(150-100*t),int(75+140*t),int(95+90*t));xx=x0+j*cw
  d.rounded_rectangle((xx,yy+5,xx+cw-8,yy+rh-5),radius=8,fill=col);d.text((xx+cw/2,yy+rh/2),f'{v:.1f}%',font=font(20,True),fill=TEXT,anchor='mm')
save(im,'08_scenario_realtime_heatmap')
# 09 latency and churn
bars('09_latency_tail','Realtime latency and route churn','Scenario-macro latency; route churn is summed flow-level route changes per simulation',[('Mean latency (ms)',[aggs[p]['realtime_mean_latency_macro_ms'] for p in policies]),('P95 latency (ms)',[aggs[p]['realtime_p95_latency_macro_ms'] for p in policies])],'Latency (ms)',False)
bars('10_route_churn','Route churn by policy','Total flow route changes over all five confirmation scenarios', [('Route changes',[aggs[p]['route_churn_total'] for p in policies])],'Route changes',False)
# 11 tradeoff scatter
im,d=canvas('Realtime–Bulk performance trade-off','Each point is a policy; macro values across five matched confirmation scenarios')
x0,y0,x1,y1=190,250,1630,830;xs=[aggs[p]['realtime_compliance_macro_pct'] for p in policies];ys=[aggs[p]['bulk_goodput_macro_kbps'] for p in policies];xmin,xmax=min(xs)-3,max(xs)+3;ymin,ymax=min(ys)-250,max(ys)+250
for j in range(6):
 yy=y1-(y1-y0)*j/5;val=ymin+(ymax-ymin)*j/5;d.line((x0,yy,x1,yy),fill=GRID);d.text((105,yy-10),f'{val:.0f}',font=font(15),fill=MUTED)
 xx=x0+(x1-x0)*j/5;val=xmin+(xmax-xmin)*j/5;d.line((xx,y0,xx,y1),fill=GRID);d.text((xx,y1+18),f'{val:.0f}%',font=font(15),fill=MUTED,anchor='mt')
for i,p in enumerate(policies):
 x=x0+(xs[i]-xmin)/(xmax-xmin)*(x1-x0);y=y1-(ys[i]-ymin)/(ymax-ymin)*(y1-y0);d.ellipse((x-10,y-10,x+10,y+10),fill=COLORS[i]);d.text((x+14,y-23),labels[p],font=font(15),fill=TEXT)
save(im,'11_realtime_bulk_tradeoff')
# 12 action distribution, recorded migration continuation stage only
cfg=json.loads(Path('archive/runs/realtime_split_dqn_v22/stage_2000/training_diagnostics.json').read_text(encoding='utf-8'));counts=cfg['action_counts'];acts=[0,25,40,50,75]
im,d=canvas('Exploratory action distribution','Recorded action counts in the 1,750 → 2,000 decision continuation (250 decisions)')
tot=sum(counts.values());x0,y0,x1,y1=250,300,1580,800;maxc=max(counts.values())
for i,a in enumerate(acts):
 x=x0+i*260;v=counts.get(str(i),0);h=v/maxc*430;d.rounded_rectangle((x,y1-h,x+150,y1),radius=10,fill=COLORS[i]);d.text((x+75,y1-h-35),f'{v} · {100*v/max(tot,1):.1f}%',font=font(18,True),fill=TEXT,anchor='mm');d.text((x+75,y1+30),f'{a}% alternate',font=font(19),fill=MUTED,anchor='mt')
d.text((900,225),f'{tot} logged choices · action order retained from checkpoint',font=font(18),fill=MUTED,anchor='mm');save(im,'12_training_action_distribution')
# 13 model size/runtime
bars('13_runtime_complexity','Inference cost and model size','Confirmation-run mean neural forward latency vs parameter count (scaled to thousands)', [('Parameters / 1,000',[aggs[p]['model_parameter_count']/1000 for p in policies]),('Inference mean (ms)',[aggs[p]['inference_mean_macro_ms'] for p in policies])],'Count ÷ 1,000; milliseconds',False)
# 14 loop-free multipath and RL interaction diagram
im,d=canvas('Packet-level split mechanism','Every Realtime flow has a QoS Current primary tree and a loop-free alternate tree')
xs=[150,450,750,1050,1350,1650];ys=[600,510,430,340,270,200]
for i in range(len(xs)-1):d.line((xs[i]+14,ys[i],xs[i+1]-14,ys[i+1]),fill=BLUE,width=8);d.ellipse((xs[i+1]-15,ys[i+1]-15,xs[i+1]+15,ys[i+1]+15),fill=BLUE)
d.text((140,660),'Ground source',font=font(18),fill=TEXT,anchor='mm');d.text((1650,145),'Ground destination',font=font(18),fill=TEXT,anchor='mm')
d.line((450,510,750,780,1050,340,1350,270),fill=GOLD,width=7)
for x,y in [(450,510),(750,780),(1050,340),(1350,270)]:d.ellipse((x-12,y-12,x+12,y+12),fill=GOLD)
d.text((820,800),'Alternate path avoids selected primary access bottleneck',font=font(19),fill=GOLD,anchor='mm')
d.rounded_rectangle((150,200,500,330),radius=14,fill=PANEL,outline=CYAN,width=2);d.text((325,245),'Learned split α',font=font(22,True),fill=TEXT,anchor='mm');d.text((325,290),'primary 1−α · alternate α',font=font(18),fill=MUTED,anchor='mm')
d.text((850,905),'Topology/routing refresh: 50 ms · learned share hold: 200 ms · scheduler untouched',font=font(19),fill=MUTED,anchor='mm');save(im,'14_multipath_mechanism')
# 15 training loop diagram
im,d=canvas('Training pipeline and ns-3 feedback','Historical training used ten training scenarios; validation used five scenarios without gradients')
steps=[('Scenario manifest','seeded train split'),('ns-3 engine','real queueing + packets'),('Causal state','80 normalized features'),('ε-greedy Q action','split every 200 ms'),('Packet reward','deadline + PDR + Bulk'),('Replay + Double-DQN','5-step · target net')]
for i,(a,b) in enumerate(steps):
 x=100+i*280;y=440+(i%2)*30
 d.rounded_rectangle((x,y,x+230,y+180),radius=18,fill=PANEL,outline=COLORS[i],width=3);d.text((x+115,y+55),a,font=font(20,True),fill=TEXT,anchor='mm');d.text((x+115,y+112),b,font=font(17),fill=MUTED,anchor='mm')
 if i<len(steps)-1:d.line((x+232,y+90,x+260,y+90),fill=GOLD,width=5);d.polygon([(x+260,y+80),(x+276,y+90),(x+260,y+100)],fill=GOLD)
d.text((900,760),'Checkpoints every 100 decisions · validation-only selection · all artifact hashes retained',font=font(20),fill=TEXT,anchor='mm');save(im,'15_training_pipeline')
print('Generated',len(list(OUT.glob('*.png'))),'PNGs and',len(list(OUT.glob('*.pdf'))),'PDFs in',OUT)
