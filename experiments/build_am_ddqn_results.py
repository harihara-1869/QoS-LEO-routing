from pathlib import Path
import json,csv,hashlib,statistics
SRC=Path('archive/evaluations/final_realtime_split_dqn/confirmation'); OUT=Path('results/AM-DDQN')
SCENARIOS=[f'confirm_{i:03}' for i in range(5)]
POLICIES=['propagation','congestion','qos_current','lifetime','queue_forecast','predictive','linear_q','fixed_split_0','fixed_split_40','double_dqn_v2_2']
LABELS=dict(zip(POLICIES,['Propagation','Congestion','QoS Current','Lifetime','Queue Forecast','Predictive','Linear Q-learning','Fixed 0% split','Fixed 40% split','AM-DDQN']))
def cls_stats(q,cls):
 c=q['classes'][cls]; key=cls.lower()
 return {f'{key}_{n}':c.get(k) for n,k in [('generated','generated'),('delivered','delivered'),('dropped','dropped'),('late','late_count'),('on_time','on_time_count')]} | {f'{key}_pdr_pct':100*c['delivered']/max(c['generated'],1),f'{key}_compliance_pct':100*c.get('on_time_count',0)/max(c['generated'],1),f'{key}_goodput_kbps':c['goodput_bps']/1000,f'{key}_mean_latency_ms':1000*c['delay_mean_s'] if c.get('delay_mean_s') is not None else None,f'{key}_p95_latency_ms':1000*c['delay_p95_s'] if c.get('delay_p95_s') is not None else None,f'{key}_p99_latency_ms':1000*c['delay_p99_s'] if c.get('delay_p99_s') is not None else None}
curated_path=Path('archive/evaluations/final_realtime_split_dqn/final_results/confirmation_scenario_metrics.csv')
with curated_path.open(newline='',encoding='utf-8') as f: curated={(r['scenario_id'],r['policy']):r for r in csv.DictReader(f)}
rows=[]
for sc in SCENARIOS:
 for pid in POLICIES:
  folder=SRC/sc/pid; d=json.loads((folder/'results.json').read_text(encoding='utf-8'));q=d['qos']
  c_row=curated[(sc,pid)]
  row={'scenario_id':sc,'family':c_row['family'],'seed':int(c_row['seed']),'policy_id':pid,'policy':LABELS[pid],'duration_s':d['duration_s'],'backend':d['backend'],'scheduler':q.get('config',{}).get('scheduler')}
  for c in ('CONTROL','REALTIME','BULK'):row.update(cls_stats(q,c))
  gen=sum(q['classes'][c]['generated'] for c in q['classes']);deliv=sum(q['classes'][c]['delivered'] for c in q['classes'])
  row['overall_pdr_pct']=float(c_row['pdr_pct']);row['overall_mean_latency_ms']=float(c_row['mean_latency_ms']);row['overall_p95_latency_ms']=float(c_row['p95_latency_ms']);row['route_churn']=int(c_row['route_churn']);row['model_parameter_count']=d.get('checkpoint',{}).get('parameter_count',0)
  t=json.loads((folder/'routing_timing.json').read_text(encoding='utf-8'));inf=[x['inference_seconds'] for x in t if x.get('inference_seconds') is not None];dec=[x['decision_seconds'] for x in t if x.get('decision_seconds') is not None]
  row['inference_mean_ms']=1000*statistics.mean(inf) if inf else None;row['inference_p95_ms']=1000*sorted(inf)[int(.95*(len(inf)-1))] if inf else None;row['decision_mean_ms']=1000*statistics.mean(dec) if dec else None
  rows.append(row)
with (OUT/'scenario_metrics.csv').open('w',newline='',encoding='utf-8') as f:w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
aggs=[]
for pid in POLICIES:
 ss=[r for r in rows if r['policy_id']==pid]; a={'policy_id':pid,'policy':LABELS[pid],'scenario_count':len(ss)}
 for m in ('control_compliance_pct','realtime_compliance_pct','realtime_pdr_pct','overall_pdr_pct','control_mean_latency_ms','control_p95_latency_ms','realtime_mean_latency_ms','realtime_p95_latency_ms','realtime_p99_latency_ms','overall_mean_latency_ms','overall_p95_latency_ms','bulk_goodput_kbps','bulk_mean_latency_ms','bulk_p95_latency_ms','route_churn','model_parameter_count','inference_mean_ms','inference_p95_ms','decision_mean_ms'):
  vals=[r[m] for r in ss if r.get(m) is not None]; a[m.replace('_pct','_macro_pct').replace('_kbps','_macro_kbps').replace('_ms','_macro_ms').replace('route_churn','route_churn_macro')]=statistics.mean(vals) if vals else None
 a['route_churn_total']=sum(int(r['route_churn']) for r in ss)
 for c in ('control','realtime','bulk'):
  for k in ('generated','delivered','dropped','late','on_time'):a[f'{c}_{k}_pooled']=sum(r[f'{c}_{k}'] or 0 for r in ss)
  a[f'{c}_pdr_pooled_pct']=100*a[f'{c}_delivered_pooled']/max(a[f'{c}_generated_pooled'],1)
  if c!='bulk':a[f'{c}_compliance_pooled_pct']=100*a[f'{c}_on_time_pooled']/max(a[f'{c}_generated_pooled'],1)
 a['overall_pdr_pooled_pct']=100*sum(a[f'{c}_delivered_pooled'] for c in ('control','realtime','bulk'))/max(sum(a[f'{c}_generated_pooled'] for c in ('control','realtime','bulk')),1);aggs.append(a)
with (OUT/'aggregate_metrics.csv').open('w',newline='',encoding='utf-8') as f:w=csv.DictWriter(f,fieldnames=list(aggs[0]));w.writeheader();w.writerows(aggs)
(OUT/'metrics.json').write_text(json.dumps({'source':str(SRC),'historical_confirmation':True,'scenario_ids':SCENARIOS,'policy_ids':POLICIES,'aggregation_note':'Macro = equal-weight arithmetic mean across five scenarios; pooled rates are ratios of summed packet counts. Bulk goodput reads only canonical qos.classes.BULK.goodput_bps. Latency p95/p99 values are scenario-macro percentiles, not pooled packet quantiles.','scenario_metrics':rows,'aggregates':aggs},indent=2,allow_nan=False)+'\n',encoding='utf-8')
for sc in SCENARIOS:
 f=SRC/sc/'manifest.json'
 if f.is_file():Path('results/AM-DDQN/scenarios'/f'{sc}_manifest.json').write_text(json.dumps(json.loads(f.read_text()),indent=2)+'\n',encoding='utf-8')
sha=hashlib.sha256(Path('models/am_ddqn/checkpoint.pt').read_bytes()).hexdigest()
Path('results/AM-DDQN/checkpoint_verification.json').write_text(json.dumps({'model':'AM-DDQN','checkpoint':'models/am_ddqn/checkpoint.pt','sha256':sha,'expected_sha256':'0a8eb416e896152d951414446ba388ff8c528c371f65075e0945e97bd5b2158f','verified':sha=='0a8eb416e896152d951414446ba388ff8c528c371f65075e0945e97bd5b2158f','historical_selected_checkpoint':'archive/runs/realtime_split_dqn_v22/stage_2000/checkpoint_step_002000.pt'},indent=2)+'\n',encoding='utf-8')
print('Rows:',len(rows),'policies:',len(aggs),'checkpoint:',sha)
