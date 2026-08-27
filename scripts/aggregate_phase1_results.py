#!/usr/bin/env python
"""Aggregate saved per-sample VQA predictions and paired bootstrap CIs."""
import argparse, json
from pathlib import Path
import numpy as np
from depalm.phase1.statistics import paired_bootstrap, visual_gain_recovery

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--text", required=True)
    parser.add_argument("--direct", required=True)
    parser.add_argument("--processed", required=True)
    parser.add_argument("--vision", required=True)
    parser.add_argument("--wrong", required=True)
    parser.add_argument("--output", default="phase1_results.json")
    args=parser.parse_args()
    paths={"Text-only":args.text,"VLM Direct":args.direct,"MLLM Processed Knowledge":args.processed,"Vision Feature Transfer":args.vision,"Wrong Image":args.wrong}
    rows={}
    for name, path in paths.items():
        payload=json.loads(Path(path).read_text())
        rows[name]=payload.get("samples", payload) if isinstance(payload, dict) else payload
    ids=set.intersection(*(set(int(r["question_id"]) for r in rs) for rs in rows.values()))
    ids=sorted(ids)
    score_by_name={name:{int(r["question_id"]):float(r["score"]) for r in rs} for name,rs in rows.items()}
    means={name:100*float(np.mean([score_by_name[name][i] for i in ids])) for name in rows}
    text, direct=means["Text-only"], means["VLM Direct"]
    table=[]
    for name in ["Text-only","Vision Feature Transfer","MLLM Processed Knowledge","Wrong Image","VLM Direct"]:
        table.append({"Method":name,"Accuracy":means[name],"Gain_vs_Text":means[name]-text,"Recovery":visual_gain_recovery(means[name],text,direct)})
    processed=np.array([score_by_name["MLLM Processed Knowledge"][i] for i in ids])
    result={"n":len(ids),"table":table,"paired_bootstrap":{"Processed-TextOnly":paired_bootstrap(processed,np.array([score_by_name["Text-only"][i] for i in ids])),"Processed-VisionFeature":paired_bootstrap(processed,np.array([score_by_name["Vision Feature Transfer"][i] for i in ids])),"Processed-WrongImage":paired_bootstrap(processed,np.array([score_by_name["Wrong Image"][i] for i in ids]))}}
    Path(args.output).write_text(json.dumps(result,indent=2)+"\n")
    print(json.dumps(result,indent=2))

if __name__=="__main__": main()
