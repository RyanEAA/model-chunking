"""Supervised execution-aligned lower-residency frontier runner."""
from __future__ import annotations
import argparse, csv, datetime as dt, json, os, random, re, signal, statistics, subprocess, sys, threading, time, traceback, uuid
from pathlib import Path
from .ordinary_mlx_baseline import _append_jsonl, _write_json, _sample_memory

CHECKPOINT=Path('/Volumes/SanDISK/modelvm/checkpoints/gemma-4-E2B')
PACK=Path('/Volumes/SanDISK/modelvm/packed_models/gemma-4-E2B-execution-aligned-raw')
SELECTOR=Path('/Volumes/SanDISK/modelvm/results/e2b_group_async/group_repeatability.json')
PROMPTS={
 'prose':'The capital of France is',
 'code':'def fibonacci(n):\n    """Return the nth Fibonacci number."""\n    ',
 'repo':'# repository utility\ndef normalize_path(value: str) -> str:\n    """Normalize a relative source path."""\n    ',
}

def now(): return dt.datetime.now().astimezone().isoformat(timespec='milliseconds')
def stage(d,s,**kw): _append_jsonl(d/'stages.jsonl',{'timestamp':now(),'stage':s,**kw})

def selections():
 d=json.loads(SELECTOR.read_text()); ranking=d['group_ranking']
 regions=json.loads((PACK/'manifest.json').read_text())['execution_layout']['regions']
 sizes={g:int(regions[g]['logical_bytes']) for g in ranking if g in regions}
 def cap(limit):
  out=[]; used=0
  for g in ranking:
   if g in sizes and used+sizes[g]<=limit: out.append(g); used+=sizes[g]
  return out,used
 # Existing report is GiB-labelled: 2.5*2**30=2,684,354,560 and 3*2**30=3,221,225,472.
 historical={c['label_gb']:c for c in d['matched_memory_runs'] if c['kind']=='operation-group'}
 return {'2.5_decimal':(*cap(2_500_000_000),2_500_000_000),'3.0_decimal':(*cap(3_000_000_000),3_000_000_000),
         '3.500_historical':(historical[3.27]['selected'],3500190790,3500190790),
         'full_warm':(ranking,sum(sizes.values()),3726683206)}

def child(config:Path, attempt:Path):
 try:
  stage(attempt,'child_started',pid=os.getpid()); stage(attempt,'imports_started')
  from transformers import AutoTokenizer
  from .gemma_low_copy_benchmark import _summary, _pack_identity
  stage(attempt,'imports_completed')
  c=json.loads(config.read_text()); tokenizer=AutoTokenizer.from_pretrained(CHECKPOINT,local_files_only=True)
  ids=tokenizer(c['prompt'],return_tensors='np',add_special_tokens=True)['input_ids'][0].tolist()
  stage(attempt,'prefill_and_decode_started',input_tokens=len(ids))
  packs={'execution_mmap':_pack_identity(PACK)}
  r=_summary('execution_mmap',packs,CHECKPOINT,ids,c['tokens'],c['actual_bytes'],c['selected'])
  if not c.get('retain_logits',False): r.pop('logits',None)
  r.update({'configuration':c,'input_token_ids':ids,'input_tokens':len(ids)})
  _write_json(attempt/'child_result.json',r); stage(attempt,'report_completed',steady_tokens=r['steady_tokens'])
 except BaseException as e:
  (attempt/'child_exception.txt').write_text(''.join(traceback.format_exception(e))); stage(attempt,'child_exception',type=type(e).__name__,message=str(e)); raise

def one(root:Path, config:dict, timeout:float=900):
 attempt=root/f"attempt_{dt.datetime.now().astimezone().strftime('%Y%m%dT%H%M%S%z')}_{uuid.uuid4().hex[:8]}"; attempt.mkdir(parents=True)
 _write_json(attempt/'config.json',config); parent={'started':now(),'pid':os.getpid(),'config':config}; _write_json(attempt/'parent.json',parent)
 cmd=[sys.executable,'-m','modelvm.lower_frontier','--child',str(attempt/'config.json'),str(attempt)]
 with (attempt/'child.stdout.log').open('wb') as out,(attempt/'child.stderr.log').open('wb') as err:
  p=subprocess.Popen(cmd,stdout=out,stderr=err,start_new_session=True); parent.update(child_pid=p.pid,process_group=p.pid); _write_json(attempt/'parent.json',parent)
  stop=threading.Event(); t=threading.Thread(target=_sample_memory,args=(stop,attempt/'memory_samples.jsonl',p.pid,1),daemon=True);t.start(); timeout_hit=False
  try: rc=p.wait(timeout=timeout)
  except subprocess.TimeoutExpired:
   timeout_hit=True; os.killpg(p.pid,signal.SIGTERM); rc=p.wait(timeout=10)
  finally: stop.set();t.join(3)
 result=json.loads((attempt/'child_result.json').read_text()) if (attempt/'child_result.json').exists() else None
 report={'attempt_dir':str(attempt),'returncode':rc,'timed_out':timeout_hit,'status':'ok' if rc==0 and result else 'failed','result':result}
 _write_json(attempt/'supervisor_report.json',report); return report

def run(root:Path,tokens:int,repeats:int):
 root.mkdir(parents=True,exist_ok=True); sels=selections(); _write_json(root/'selections.json',{'selector':str(SELECTOR),'pack':str(PACK),'note':'previous 2.5/3.0 labels used binary GiB; new sets are hard decimal caps', 'selections':{k:{'actual_bytes':v[1],'hard_cap':v[2],'groups':v[0]} for k,v in sels.items()}})
 schedule=[(w,c,r) for w in PROMPTS for c in sels for r in range(repeats)]; random.Random(60106).shuffle(schedule); rows=[]
 for i,(w,c,r) in enumerate(schedule,1):
  selected,actual,cap=sels[c]; cfg={'workload':w,'prompt':PROMPTS[w],'configuration':c,'selected':selected,'actual_bytes':actual,'hard_cap_bytes':cap,'tokens':tokens,'repeat':r+1,'seed':60106}
  print(f'[{i}/{len(schedule)}] {w} {c}',flush=True); rep=one(root,cfg); rows.append(rep); _write_json(root/'matrix_progress.json',{'rows':rows})
  if rep['status']!='ok': break
 _write_json(root/'matrix_summary.json',{'completed':len(rows),'planned':len(schedule),'rows':rows}); return rows

def aggregate(root: Path):
 """Create a compact, trial-level aggregate without re-running MLX work."""
 source = root/'matrix_summary.json'
 if not source.exists(): source = root/'matrix_progress.json'
 rows = json.loads(source.read_text())['rows']
 out = []
 for workload in PROMPTS:
  for configuration in ('2.5_decimal','3.0_decimal','3.500_historical','full_warm'):
   selected = [r for r in rows if r['status']=='ok' and r['result']['configuration']['workload']==workload and r['result']['configuration']['configuration']==configuration]
   if not selected: continue
   metrics = [r['result'] for r in selected]
   def values(key): return [float(m[key]) for m in metrics if m.get(key) is not None]
   tok = values('steady_throughput_tokens_per_second')
   p95 = values('steady_p95_ms_per_token')
   rss = values('process_rss_highwater_bytes')
   mlx = values('mlx_peak_bytes')
   memory = []
   for r in selected:
    p=Path(r['attempt_dir'])/'memory_samples.jsonl'
    if p.exists():
     for line in p.read_text().splitlines():
      try: memory.append(json.loads(line))
      except json.JSONDecodeError: pass
   # The supervisor deliberately keeps the native `sysctl vm.swapusage`
   # string as evidence; extract only its reported used field for summaries.
   swaps=[]
   for sample in memory:
    found=re.search(r'used = ([0-9.]+)([KMG])',str(sample.get('swapusage','')))
    if found:
     scale={'K':1024,'M':1024**2,'G':1024**3}[found.group(2)]
     swaps.append(float(found.group(1))*scale)
   out.append({'workload':workload,'configuration':configuration,'n':len(metrics),
       'persistent_decoder_bytes':metrics[0]['configuration']['actual_bytes'],
       'tokens_per_trial':[len(m['generated_ids']) for m in metrics],
       'steady_tok_s_trials':tok,'steady_tok_s_mean':statistics.mean(tok),
       'steady_tok_s_median':statistics.median(tok),'steady_tok_s_sd':statistics.stdev(tok) if len(tok)>1 else 0.0,
       'steady_median_latency_ms_median':statistics.median(values('steady_median_ms_per_token')),
       'steady_p95_latency_ms_median':statistics.median(p95),
       'logical_mmap_bytes_per_token_median':statistics.median(values('mmap_bytes_per_token')),
       'cpu_staged_bytes_per_token_median':statistics.median(values('mmap_staged_bytes_per_token')),
       'mlx_peak_bytes_median':statistics.median(mlx) if mlx else None,
       'rss_highwater_bytes_median':statistics.median(rss) if rss else None,
       'external_swap_used_bytes_min':min(swaps) if swaps else None,
       'external_swap_used_bytes_max':max(swaps) if swaps else None})
 _write_json(root/'aggregate.json',{'source':str(source),'steady_window':'generated steps >= 5','groups':out})
 fields=['workload','configuration','n','persistent_decoder_bytes','steady_tok_s_median','steady_tok_s_mean','steady_tok_s_sd','steady_median_latency_ms_median','steady_p95_latency_ms_median','logical_mmap_bytes_per_token_median','cpu_staged_bytes_per_token_median','mlx_peak_bytes_median','rss_highwater_bytes_median','external_swap_used_bytes_min','external_swap_used_bytes_max']
 with (root/'aggregate.csv').open('w',newline='') as f:
   w=csv.DictWriter(f,fieldnames=fields,extrasaction='ignore');w.writeheader();w.writerows(out)
 return out

def correctness(root: Path):
 """Fresh-process, short teacher-forced-equivalent decode smoke checks."""
 import numpy as np
 root.mkdir(parents=True,exist_ok=True); sels=selections(); rows=[]
 for workload,prompt in PROMPTS.items():
  refs={}
  for configuration in ('full_warm','2.5_decimal','3.0_decimal','3.500_historical'):
   selected,actual,cap=sels[configuration]
   rep=one(root,{'workload':workload,'prompt':prompt,'configuration':configuration,
       'selected':selected,'actual_bytes':actual,'hard_cap_bytes':cap,'tokens':8,
       'repeat':1,'seed':60106,'retain_logits':True})
   if rep['status']!='ok': _write_json(root/'correctness.json',{'rows':rows,'failed':rep}); return rows
   got=rep['result']; logits=np.asarray(got['logits'],dtype=np.float32)
   if configuration=='full_warm': refs[workload]=got; verdict={'reference':True}
   else:
    ref=refs[workload]; ref_logits=np.asarray(ref['logits'],dtype=np.float32); diff=np.abs(logits-ref_logits)
    verdict={'max_abs_logit_error':float(diff.max()),'mean_abs_logit_error':float(diff.mean()),
       'top1_agreement':float(np.mean(np.argmax(logits,-1)==np.argmax(ref_logits,-1))),
       'generated_ids_equal':got['generated_ids']==ref['generated_ids']}
   got.pop('logits',None); rows.append({'workload':workload,'configuration':configuration,'verdict':verdict,'attempt_dir':rep['attempt_dir']})
   _write_json(root/'correctness_progress.json',{'rows':rows})
 _write_json(root/'correctness.json',{'rows':rows,'reference':'full_warm per workload','tokens':8}); return rows
def main():
 p=argparse.ArgumentParser();p.add_argument('--output-dir',type=Path);p.add_argument('--tokens',type=int,default=64);p.add_argument('--repeats',type=int,default=3);p.add_argument('--child',nargs=2);p.add_argument('--aggregate',type=Path);p.add_argument('--correctness',type=Path);a=p.parse_args()
 if a.child: child(Path(a.child[0]),Path(a.child[1]))
 elif a.aggregate: aggregate(a.aggregate)
 elif a.correctness: correctness(a.correctness)
 else: run(a.output_dir,a.tokens,a.repeats)
if __name__=='__main__': main()
