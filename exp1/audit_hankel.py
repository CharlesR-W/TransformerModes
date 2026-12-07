"""Independent numpy audit of SPEC_HANKEL. Run numerics, then report. No remote computation."""
import argparse
import hashlib
import itertools
import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

for var in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "BLIS_NUM_THREADS"):
    os.environ[var] = "3"
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SCR = Path("/data/tmp/TransformerModes-hankel-audit")
AN = Path("/data/tmp/TransformerModes-hankel/full_out")
PACK = Path("/data/tmp/TransformerModes-hankel-site/pack_full")
PROBE = Path("/data/tm_acts/probe/probe.json")
BLOCKS = {"pythia": (0, 3, 6, 9, 11), "mamba": (0, 6, 12, 18, 23), "olmo": (0, 4, 8, 12, 15)}
NAMES = {"pythia": "Pythia-160m", "mamba": "Mamba-130m", "olmo": "OLMo-1B"}
UNITS = ("pythia_trained", "pythia_init", "mamba_trained", "olmo_trained", "olmo_init")
RANKS = (4, 8, 16)
ORIGINS = ("given", "average")
OFFSETS = (0, 1, 2, 4, 8, 16, 32, 64, 128)
REVISIONS = {
    "pythia": ("EleutherAI/pythia-160m","50f5173d932e8e61f858120bcb800b97af589f46"),
    "mamba": ("state-spaces/mamba-130m-hf","1e76775f628fbf1350fbe4dbb3d971ba64af25a1"),
    "olmo": ("allenai/OLMo-1B-0724-hf","d7cbab742d80589e714b1a2d7f838dcd21cbe143"),
}
LIMIT = {"R": .0001, "W": .002, "D": .002, "shift": .002, "store": .002}
PAGES = ("xsite/gen_h1.py","content/experiments/h1-layer-states.html","content/experiments/_lede_hk.html","hankel_tab.html","js/hankel.js")
CHECKS = []
FROZEN_COVERAGE = []
BINARY16_COUNTS = []
PREFIX = ""


def read(path):
    return json.loads(path.read_text())


def write(path, obj):
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    try:
        tmp.write_text(json.dumps(obj, allow_nan=False, default=lambda v: v.item(), separators=(",", ":")))
        tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)


def sha(path):
    with path.open("rb") as f:
        h = hashlib.sha256()
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def check(group, key, ok, **info):
    CHECKS.append(dict(group=group, name=PREFIX + key, passed=bool(ok), **info))


def relative(x, y):
    return float(np.linalg.norm(x-y) / max(np.linalg.norm(y), 1e-300))


def compare_gram(name, actual, saved, tol):
    err = relative(actual, saved.astype("d"))
    check("inputs", "Gram/" + name, err <= tol, relative_frobenius=err, limit=tol)


def get(attempt, unit, filename, destination):
    dest = destination / filename
    if not dest.exists():
        total, used, free = shutil.disk_usage(SCR)
        if (used + 1.2e9) / total >= .90:
            raise RuntimeError("Insufficient scratch headroom below 90%")
        tmp = dest.with_suffix(".partial")
        tmp.unlink(missing_ok=True)
        subprocess.run(["modal", "volume", "get", "tm-exp1", f"hankel/full/{attempt}/{unit}/{filename}", str(tmp)], check=True)
        tmp.replace(dest)
    return dest


def kernel_table(D, audit, saved, manifest, bi):
    rows = np.array(manifest["plan"]["rows"])
    bal = np.flatnonzero(manifest["plan"]["balanced"])
    n, p, width = D.shape
    w0, probe = (audit[k].astype("d") for k in ("W0", "probes"))
    banks = manifest["plan"]["banks"]
    stats = manifest["blocks"][str(bi)]["stats"]
    norms = np.empty((n, p))
    for j in range(p):
        v = D[:, j].astype("d")
        norms[:, j] = np.sqrt(np.einsum("ij,ij->i", v, v))
    floor = np.median(norms[bal]) * 1e-6
    check("inputs", "response dimensions and finite", D.dtype == np.float16 and (n,p,width)==(1984,128,2048 if manifest["checkpoint"]=="olmo" else 768) and np.isfinite(norms).all())
    check("inputs", "audit inputs finite", all(np.isfinite(audit[k]).all() for k in audit.files))
    check("inputs", "cosine floor", abs(floor/stats["cos_floor"]-1)<.002)
    check("inputs", "cosine floor count", (norms[bal] <= floor).sum()==stats["cos_zero_blocks_balanced"])
    compare_gram("norms", norms, saved["norms"], .002)
    compare_gram("w0_norms",np.linalg.norm(w0,axis=1),saved["w0_norms"],1e-12)
    kernels = {}
    full = np.zeros((n,n))
    grand = np.zeros((len(bal),width))
    dropped = {}
    for bank, idx in banks.items():
        summed = np.zeros_like(full)
        equal = np.zeros((len(bal),len(bal)))
        cosine = np.zeros_like(equal)
        mean = np.zeros_like(grand)
        # Translation by a constant vector changes a Gram by b_i+b_j+||c||².
        add = {k: np.zeros(len(bal)) for k in ("W_dot","R_dot")}
        dropped[bank] = 0
        for count, j in enumerate(idx, 1):
            v = D[:,j].astype("f")
            gram = v @ v.T
            summed += gram
            vbal = v[bal].astype("d")
            mean += vbal
            balanced_gram = gram[np.ix_(bal,bal)].astype("d")
            length = norms[bal,j]
            ms = np.mean(length**2)
            if ms:
                equal += balanced_gram / ms
            else:
                dropped[bank] += 1
            inv = np.divide(1.,length,out=np.zeros_like(length),where=length>floor)
            cosine += balanced_gram * inv[:,None] * inv[None,:]
            for name, c in (("W_dot",w0[j]),("R_dot",w0[j]+probe[j])):
                add[name] += vbal @ c + (c @ c)/2
            if count in (8,16,32):
                name = f"{bank}{count}/D_dot"
                kernels[name] = summed[np.ix_(bal,bal)]/count
                compare_gram(name,kernels[name],saved[name],.002)
        m = len(idx)
        primary = summed / m
        full += primary / 2
        compare_gram(bank+"/D_dot", primary, saved[bank+"/D_dot"], .002)
        base = primary[np.ix_(bal,bal)]
        kernels[bank+"/D_dot"] = base
        mean /= m
        grand += mean/2
        variants = {"D_eq": equal/max(1,m-dropped[bank]), "D_cos":cosine/m, "D_mean":mean @ mean.T}
        for name, shift in add.items():
            variants[name] = base + (shift[:,None] + shift[None,:])/m
        for name, K in variants.items():
            compare_gram(bank+"/"+name,K,saved[bank+"/"+name],.002)
            weight = m-dropped[bank] if name=="D_eq" else m
            if name != "D_mean":
                if name not in kernels:
                    kernels[name] = np.zeros_like(K)
                kernels[name] += weight*K
    for key in ("D_eq","D_cos","R_dot","W_dot"):
        kernels[key] /= p-sum(dropped.values()) if key=="D_eq" else p
    kernels["D_dot"] = full[np.ix_(bal,bal)]
    kernels["D_mean"] = grand @ grand.T
    compare_gram("pooled/D_mean",kernels["D_mean"],saved["pooled/D_mean"],.002)
    for name, v in (("out",audit["y_end"]),("write",audit["y_end"].astype("d")-audit["x_end"])):
        data = v[bal].astype("d")
        kernels[name] = data @ data.T
        compare_gram(name,kernels[name],saved[name],2e-7)
    check("inputs","zero RMS counts",dropped == stats["eq_dropped_probes"])
    check("inputs","stored Gram key inventory", set(saved.files)=={f"{s}/{k}" for s in "AB" for k in ("D_dot","D_eq","D_cos","D_mean","R_dot","W_dot")}|{f"{s}{k}/D_dot" for s in "AB" for k in (8,16,32)}|{"pooled/D_mean","norms","w0_norms","out","write"})
    sel = audit["oracle_probe_index"]
    cuts = audit["oracle_cuts"]
    check("inputs","oracle sampling", len(set(sel.tolist()))==6 and set(cuts)=={1,8,264,512})
    o0 = audit["oracle_origin"].astype("d")
    origin = w0[sel]+probe[sel]
    check("inputs","oracle origin raw and write",relative(origin,o0)<=LIMIT["R"] and relative(w0[sel],o0-probe[sel])<=LIMIT["W"])
    for t, observed in zip(cuts,audit["oracle_R"].astype("d")):
        i = np.flatnonzero((rows[:,0]==0)&(rows[:,1]==t)).item()
        delta = D[i,sel].astype("d")
        # Binary16 roundoff bounded entrywise by 2^-11 * |x| plus half a subnormal.
        quant = (2**-11*np.linalg.norm(delta) + np.sqrt(delta.size)*2**-25)/(1-2**-11)
        for name, pred, ref in (("R",delta+origin,observed),("W",delta+w0[sel],observed-probe[sel]),("D",delta,observed-o0)):
            error = relative(pred,ref)
            lim = LIMIT[name]+quant/max(np.linalg.norm(ref),1e-300)
            check("inputs",f"oracle/{t}/{name}",error<=lim,relative_frobenius=error,limit=lim)
    return kernels, full, rows, bal, dropped


def center(K):
    avg = K.mean(axis=0)
    return K - avg[:,None] - avg[None,:] + avg.mean()


def modes(K, vectors):
    if vectors:
        w,v = np.linalg.eigh(K)
        v = v[:,-1:-18:-1].copy()
    else:
        w,v = np.linalg.eigvalsh(K),None
    return w[::-1].clip(0),v


def flag(w, r):
    return bool(w[0]<=0 or w[r-1]<1e-10*w[0] or w[r-1] < 1.05**2*w[r])


def pairs(a,b,ranks=RANKS):
    product = (a[1].T @ b[1])**2
    return {str(r):dict(overlap=product[:r,:r].sum()/r,flag=flag(a[0],r) or flag(b[0],r)) for r in ranks}


def locality(K, rows):
    idx = {tuple(key):i for i,key in enumerate(rows)}
    lens = np.sqrt(K.diagonal())
    ids = np.array([[idx[d,t] for t in range(1,257)] for d in (0,1)])
    ans = dict(within_document={},other_document_same_cuts={},pairs={},max_cut=256)
    for lag in OFFSETS:
        i = ids[:,:256-lag]
        j = ids[:,lag:]
        h = j[::-1]
        valid = (lens[i]>0)&(lens[j]>0)&(lens[h]>0)
        for dst,col in (("within_document",j),("other_document_same_cuts",h)):
            ans[dst][str(lag)] = (K[i[valid],col[valid]]/(lens[i[valid]]*lens[col[valid]])).mean()
        ans["pairs"][str(lag)] = int(valid.sum())
    return ans


def measures(kernels, full, rows, bal, drops, manifest, bi):
    out = dict(M4_locality=locality(full,rows),eq_dropped_probes=drops)
    info = manifest["blocks"][str(bi)]
    out.update(gates={k:v for k,v in info["gates"].items() if k!="cases"}, replay_seconds=info["replay_seconds"])
    eigs, arrays = {}, {}
    n = len(bal)
    labels = {"document":rows[bal,0], "cut":rows[bal,1]}
    groups = {k:[np.flatnonzero(v==i) for i in np.unique(v)] for k,v in labels.items()}
    width = 2048 if manifest["checkpoint"]=="olmo" else 768
    for key in ("D_dot","D_eq","D_cos","R_dot","W_dot","D_mean","out","write"):
        base = kernels[key]
        for o in ORIGINS:
            K = center(base) if o=="average" else base
            eig = modes(K,key in ("D_dot","out","write"))
            w,V = eig
            ident = key+"|"+o
            # A mean over probes has only width features, as do endpoint views.
            ceiling = min(n-(o=="average"),width if key in ("out","write","D_mean") else 128*width)
            out[ident] = dict(largest_singular_value=np.sqrt(w[0]),relative_singular_values=np.sqrt(w[:64]/w[0]).tolist(),
                        trace=w.sum(),participation=w.sum()**2/(w@w),modes_90=int(np.argmax(w.cumsum()>=.9*w.sum())+1),
                        common_direction_share=K.mean()/K.diagonal().mean(),rank_ceiling=ceiling,
                        degenerate={str(r):flag(w,r) for r in RANKS})
            if V is not None:
                eigs[ident] = eig
                if key != "write":
                    arrays[ident+"/lam"],arrays[ident+"/U"] = w[:18],V
                if key=="D_dot":
                    arrays["embedding/"+o] = V[:,:16]*np.sqrt(w[:16])
            if key in ("out","write","D_dot") and o=="average":
                shares = {}
                for label,gs in groups.items():
                    numerator = sum(K[np.ix_(g,g)].sum()/len(g) for g in gs)
                    shares[label] = dict(share=numerator/K.trace(),unstructured=(len(gs)-1)/(n-1))
                out.setdefault("M7_group_shares",{})[key]=shares
    D,W,M = (kernels[k] for k in ("D_dot","W_dot","D_mean"))
    out["M2_between_prefix_share"] = 1 - W.mean()/W.diagonal().mean()
    out["M2_within_cut_share"] = 1 - np.mean([W[np.ix_(g,g)].mean() for g in groups["cut"]])/W.diagonal().mean()
    out["M2_change_from_separator_over_write"] = D.trace()/W.trace()
    out["M3b_probe_share_of_departure"] = 1 - M.trace()/D.trace()
    out["M3b_probe_share_of_differences"] = 1 - center(M).trace()/center(D).trace()
    out["M3_bank_stability"] = {}
    for o in ORIGINS:
        for lab in ("","8","16","32"):
            es = []
            for bank in "AB":
                k = kernels[bank+lab+"/D_dot"]
                es.append(modes(k if o=="given" else center(k),True))
            res = pairs(*es)
            if lab:
                out["M3_bank_stability"][o]["first_"+lab] = res
            else:
                out["M3_bank_stability"][o] = res
        for key in ("out","write"):
            out["M5_"+key+"|"+o] = pairs(eigs["D_dot|"+o],eigs[key+"|"+o])
    i,j = np.triu_indices(n,1)
    def dist(K):
        d = K.diagonal()
        return np.sqrt(np.maximum(0,d[i]+d[j]-2*K[i,j]))
    d = dist(D)
    for key in ("out","write"):
        out["M5_"+key+"_distance_correlation"] = np.corrcoef(d,dist(kernels[key]))[0,1]
    idx = np.stack(groups["cut"])
    small = D[idx].mean(axis=1)[:,idx].mean(axis=2)
    w,v = modes(small,True)
    arrays["cut_average/lam"],arrays["cut_average/U"] = w[:18],v
    return out,arrays


def full_ledger():
    return {c["unit"]:c for c in read(ROOT/"exp1/runs/hankel_ledger.json")["calls"] if c["stage"]=="full"}


def numerics():
    global PREFIX
    raw = SCR/"raw"
    raw.mkdir(parents=True,exist_ok=True)
    for unit, entry in full_ledger().items():
        folder = SCR/unit
        folder.mkdir(exist_ok=True)
        mf = get(entry["attempt"],unit,"manifest.json",folder)
        manifest = read(mf)
        if unit not in UNITS:
            continue
        for b in BLOCKS[manifest["checkpoint"]]:
            PREFIX = f"{unit}/{b}/"
            dest = folder/f"block{b:02}.json"
            if dest.exists():
                continue
            CHECKS.clear()
            tag = f"block{b:02}"
            working = raw/f"{unit}-{tag}"
            working.mkdir(exist_ok=True)
            print(f"Fetching {PREFIX}",flush=True)
            paths = [get(entry["attempt"],unit,tag+s+".npz",working) for s in ("_D","_audit","")]
            print(f"Computing {PREFIX}",flush=True)
            with np.load(paths[0]) as z, np.load(paths[1]) as a, np.load(paths[2]) as g:
                K,full,rows,bal,drop = kernel_table(z["D"],a,g,manifest,b)
            values,arrays = measures(K,full,rows,bal,drop,manifest,b)
            del K,full
            np.savez(folder/(tag+".npz"),**arrays)
            write(dest,dict(measures=values,checks=CHECKS,source_sha256={p.name:sha(p) for p in paths},manifest_sha256=sha(mf)))
            shutil.rmtree(working)
            print(f"Saved {PREFIX}",flush=True)




def cross_numerics():
    """Factor a rearranged inner product into a sum of 24 document-pair inner products.
    Reuse those small matrices for all 1,000 permutations and all three ranks.
    """
    rng = np.random.default_rng(0)
    perm = np.array([rng.permutation(24) for _ in range(1000)])
    free = np.array([rng.permutation(1536) for _ in range(100)])
    result = {}
    for key in ("cut_average","D_dot|average","D_dot|given","out|average","out|given"):
        bases = {}
        for u in UNITS:
            for b in BLOCKS[u.split("_")[0]]:
                with np.load(SCR/u/f"block{b:02}.npz") as a:
                    bases[u,b] = a[key+"/lam"],np.ascontiguousarray(a[key+"/U"][:,:16])
        table = {}
        for u,v in itertools.combinations(sorted(UNITS),2):
            grid = {}
            for bu,bv in itertools.product(BLOCKS[u.split("_")[0]],BLOCKS[v.split("_")[0]]):
                a,b = bases[u,bu],bases[v,bv]
                ranges = (4,8) if key=="cut_average" else RANKS
                vals = pairs(a,b,ranges)
                if key!="cut_average":
                    left,right = a[1].reshape(24,64,16),b[1].reshape(24,64,16)
                    dot = left.transpose(0,2,1)[:,None] @ right[None]
                    doc_products = np.zeros((1000,16,16))
                    for i in range(24):
                        doc_products += dot[i,perm[:,i]]
                    row_products = np.empty((100,16,16))
                    for start in range(0,100,10):
                        row_products[start:start+10] = a[1].T @ b[1][free[start:start+10]]
                    for r in ranges:
                        null = np.sum(doc_products[:,:r,:r]**2,axis=(1,2))/r
                        cell = vals[str(r)]
                        cell.update(document_null_mean=float(null.mean()),document_null_max=float(null.max()),
                                    document_null_share_at_or_above=float(np.mean(null>=cell["overlap"])),
                                    document_null_values=None,row_shuffle_mean=float(np.mean(np.sum(row_products[:,:r,:r]**2,axis=(1,2)))/r))
                grid[f"{bu}x{bv}"] = vals
            table[u+"~"+v] = grid
        result[key] = table
    write(SCR/"cross.json",result)


def balanced_rows():
    return [[d,t] for d in range(24) for t in range(8,513,8)]


def describe_null_count_differences(cross):
    """Resolve a threshold-count difference using the two input precisions.
    Keep the original count check and its verdict in the report.
    """
    failures=[c for c in BINARY16_COUNTS if not c["passed"]]
    if not failures:
        return []
    rng=np.random.default_rng(0)
    perm=np.stack([rng.permutation(24) for _ in range(1000)])
    diagnostics=[]
    for c in failures:
        _,view,pair,blocks,rank,_=c["name"].split("/")
        units=pair.split("~")
        bs=list(map(int,blocks.split("x")))
        r=int(rank)
        margins=[]
        for from_raw in (True,False):
            vectors=[]
            for u,b in zip(units,bs):
                path=SCR/u/f"block{b:02}.npz" if from_raw else AN/(u+".npz")
                key=("" if from_raw else f"{b}/")+view+"/U"
                with np.load(path) as z:
                    vectors.append(np.ascontiguousarray(z[key][:,:r]))
            a,b=vectors
            seen=np.sum((a.T@b)**2)/r
            products=a.reshape(24,64,r).transpose(0,2,1)[:,None] @ b.reshape(24,64,r)[None]
            sums=np.zeros((1000,r,r))
            for i in range(24):
                sums+=products[i,perm[:,i]]
            margins.append(np.sum(sums**2,axis=(1,2))/r-seen)
        raw,source=margins
        flips=(raw>=0)!=(source>=0)
        source_count=int(np.count_nonzero(source>=0))
        published=cross[view][pair][blocks][rank]["document_null_share_at_or_above"]
        check("measures",c["name"]+"/source eigenvector control",source_count==round(1000*published))
        diagnostics.append(dict(cell=c["name"],raw_count=int(np.count_nonzero(raw>=0)),source_count=source_count,
                           published_count=round(1000*published),flipped_draws=int(flips.sum()),
                           max_margin_shift=float(np.max(np.abs(raw-source))),
                           largest_source_margin_at_flip=float(np.max(np.abs(source[flips]),initial=0))))
    return diagnostics

def manifest_checks(manifests, pool):
    rng = np.random.default_rng(20261129)
    probes = []
    for start in (24,28):
        draws = rng.choice(4*497,64,replace=False)
        probes.extend([[start+int(j)//497,16+int(j)%497] for j in draws])
    primary = balanced_rows()
    extra = [[d,t] for d in (0,1) for t in range(1,257) if t%8]
    ledger = full_ledger()
    check("inputs","full ledger identities",set(ledger)==set(UNITS)|{"mamba_init"})
    limits = dict(**LIMIT, origin_W=LIMIT["W"], permuted=LIMIT["D"])
    for u,m in manifests.items():
        p = m["plan"]
        check("inputs",u+"/unit identity",m["attempt"]==ledger[u]["attempt"] and u==m["checkpoint"]+"_"+m["weights"] and m["stage"]=="full")
        check("inputs",u+"/checkpoint and library revision",(m["model_id"],m["revision"])==REVISIONS[m["checkpoint"]] and m["transformers"]=="4.57.6")
        check("inputs",u+"/frozen tolerances",m["tolerances"]==LIMIT)
        check("rows_tokens",u+"/balanced and locality rows",p["rows"]==primary+extra and p["balanced"]==[True]*1536+[False]*448 and m["n_rows"]==1984)
        check("rows_tokens",u+"/document and cut design",p["dense_docs"]==[0,1] and p["row_docs"]==list(range(24)) and p["length"]==512 and p["cut_step"]==8)
        check("rows_tokens",u+"/seeded probe positions and disjoint donor banks",p["probes"]==probes and p["banks"]=={"A":list(range(64)),"B":list(range(64,128))} and
              p["bank_docs"]=={"A":list(range(24,28)),"B":list(range(28,32))} and m["n_probes"]==128)
        distinct = {k:len({pool[probes[i][0]]["token_ids"][probes[i][1]-1] for i in inds}) for k,inds in p["banks"].items()}
        check("rows_tokens",u+"/distinct donor token IDs",distinct==m["bank_distinct_token_ids"])
        check("inputs",u+"/block selection",set(map(int,m["blocks"]))==set(BLOCKS[m["checkpoint"]]))
        passing = []
        eligible = [i for i,row in enumerate(p["rows"]) if row[1]<=511]
        needed = eligible[::12]
        for b, info in m["blocks"].items():
            g = info["gates"]
            if u in UNITS:
                FROZEN_COVERAGE.append(dict(name=f"{u}/{b}/G3 original eligible row coverage",passed=g["shift_cases"]==len(needed),
                      actual=g["shift_cases"],expected=len(needed),eligible=len(eligible),
                      locality_only_in_spec_stride=sum(not p["balanced"][i] for i in needed)))
                balanced_eligible=[i for i in eligible if p["balanced"][i]]
                check("inputs",f"{u}/{b}/section 9 as-run shift sample",len(balanced_eligible)==1512
                      and len(eligible)-len(balanced_eligible)==448 and g["shift_cases"]==len(balanced_eligible[::12])==126)
            ok = bool(g["all_saved_finite"]) and all(np.isfinite(g[k]) and 0<=g[k]<=lim for k,lim in limits.items())
            passing.append(ok)
            check("inputs",f"{u}/{b}/frozen gate decision",ok==g["passed"])
            cases = g["cases"]
            check("inputs",f"{u}/{b}/oracle cases and recorded maxima", [c["cut"] for c in cases]==[0,1,8,264,512] and
                  all(max(c[k] for c in cases if k in c and (k!="W" or c["cut"]>0))==g[k] for k in ("R","W","D")) and
                  cases[0]["W"]==g["origin_W"] and max(c.get("permuted",0) for c in cases)<=g["permuted"] and g["shift_cases"]==126)
        check("inputs",u+"/unit decision and inclusion",all(passing)==m["passed"]==ledger[u]["result"]["passed"]==(u in UNITS))
        # The author's analysis consumed local manifest copies. Verify byte-for-byte against Modal.
        check("inputs",u+"/analysis manifest matches full attempt", sha(AN.parent/"full"/u/"manifest.json")==sha(SCR/u/"manifest.json"))
    check("inputs","random initialization source fixes seed zero",
          "torch.manual_seed(0)" in (ROOT/"exp1/hankel.py").read_text())


def match(group,path,actual,expected,*,rtol=2e-3,atol=1e-5):
    """Numeric arrays count as one check, including their full shape and every element."""
    if isinstance(expected,dict):
        if not isinstance(actual,dict):
            check(group,path,False,reason="expected object")
            return
        if set(expected)!=set(actual):
            check(group,path+"/keys",False,missing=sorted(set(expected)-set(actual)),extra=sorted(set(actual)-set(expected)))
        for k in sorted(expected.keys() & actual.keys()):
            match(group,path+"/"+k,actual[k],expected[k],rtol=rtol,atol=atol)
    elif isinstance(expected,(list,tuple,np.ndarray)) and len(expected) and np.asarray(expected).dtype.kind in "fiu":
        ref=np.asarray(expected)
        arr=np.asarray(actual)
        if arr.shape!=ref.shape:
            check(group,path,False,reason="shape")
            return
        exact = ref.dtype.kind in "iu"
        err = np.abs(arr-ref)
        ok = np.array_equal(arr,ref) if exact else np.allclose(arr,ref,rtol=rtol,atol=atol)
        check(group,path,ok,max_absolute=float(err.max()),size=int(arr.size))
    elif isinstance(expected,(float,np.floating)):
        if actual is None:
            check(group,path,False,expected=expected,actual=None)
            return
        tol = atol+rtol*abs(expected)
        if path.startswith("M6/") and path.endswith("/document_null_share_at_or_above"):
            # Store the exact cross-precision comparison for every tail count.
            # All corresponding original-precision counts are checked exactly, too.
            BINARY16_COUNTS.append(dict(group=group,name=path,passed=actual==expected,actual=actual,expected=expected,
                                        absolute=abs(actual-expected),limit=0))
            return
        err = abs(actual-expected)
        check(group,path,err<=tol,absolute=float(err),limit=float(tol),**({} if err<=tol else {"actual":actual,"expected":expected}))
    else:
        good = actual == expected
        check(group,path,good,**({} if good else {"actual":actual,"expected":expected}))


def align_columns(x,y):
    return x*np.where(np.sum(x*y,axis=0)<0,-1,1)


def coordinate_check(name,actual,want):
    actual = np.asarray(actual,dtype="d")
    if actual.shape!=want.shape:
        check("embeddings",name,False,reason="coordinate shape")
        return
    delta = align_columns(actual,want)-want
    per_mode = np.linalg.norm(delta,axis=0)/np.maximum(np.linalg.norm(want,axis=0),1e-300)
    worst = int(per_mode.argmax())
    check("embeddings",name,per_mode[worst]<=.002,relative_column_l2=float(per_mode[worst]),mode=worst+1,limit=.002)


def block_data(meta,results):
    measurements = {}
    all_emb = np.load(AN/"embeddings.npz")
    expected_emb=set()
    table_keys=set()
    for u in UNITS:
        entries = [v for v in meta["units"] if v["key"]==u]
        check("inputs",u+"/unique pack entry",len(entries)==1)
        if not entries:
            continue
        unit, = entries
        model = u.split("_")[0]
        blocks = BLOCKS[model]
        m = read(SCR/u/"manifest.json")
        published = results["units"][u]
        check("inputs",u+"/standalone and joined unit",read(AN/(u+".json"))==published)
        check("inputs",u+"/results manifest fields",all(m[k]==published[k] for k in ("checkpoint","passed","attempt","weights","bank_distinct_token_ids")))
        check("rows_tokens",u+"/analysis row keys",list(map(list,zip(published["documents"],published["cuts"])))==balanced_rows())
        check("inputs",u+"/pack unit metadata",all(unit[k]==m[k] for k in ("model_id","revision","checkpoint","weights","attempt")) and unit["blocks"]==list(blocks) and unit["name"]==NAMES[model] and unit["width"]==(2048 if model=="olmo" else 768))
        measurements[u] = {}
        raw = np.fromfile(PACK/unit["file"],dtype="<i2").reshape(len(blocks),2,1536,16)
        z = np.load(AN/(u+".npz"))
        archive_keys=set()
        for j,b in enumerate(blocks):
            base = f"{u}/{b}"
            folder = SCR/u
            cache = read(folder/f"block{b:02}.json")
            check("inputs",base+"/manifest on raw recomputation",cache["manifest_sha256"]==sha(folder/"manifest.json"))
            CHECKS.extend(cache["checks"])
            values = cache["measures"]
            measurements[u][str(b)] = values
            match("measures",base,published["blocks"][str(b)],values)
            with np.load(folder/f"block{b:02}.npz") as data:
                for k in data.files:
                    archive_keys.add(f"{b}/{k}")
                    actual = z[f"{b}/{k}"]
                    if k.endswith("/lam"):
                        match("measures",base+"/"+k,actual,data[k])
                    else:
                        coordinate_check(base+"/unit archive/"+k,actual,data[k])
                for oi,o in enumerate(ORIGINS):
                    k = base+"/"+o
                    table_keys.add(k)
                    expected_emb.add(k)
                    X = all_emb[k].astype("d")
                    own = data["embedding/"+o]
                    coordinate_check(k+"/combined",X,own)
                    check("embeddings",k+"/archive join",np.array_equal(X,z[f"{b}/embedding/{o}"]))
                    scale = np.array(unit["scales"][j][oi])
                    check("embeddings",k+"/scales",np.array_equal(scale,np.abs(X).max(axis=0)/32767))
                    decoded = raw[j,oi]*scale
                    check("embeddings",k+"/quantization",np.all(np.abs(X-decoded)<=scale*(.5+1e-8)))
                    coordinate_check(k+"/decoded pack",decoded,own)
                    w = data["D_dot|"+o+"/lam"]
                    flags = ["null" if w[i]<w[0]*1e-10 else "tie" if flag(w,i+1) or (i>0 and flag(w,i)) else None for i in range(16)]
                    s = values["D_dot|"+o]
                    match("embeddings",k+"/viewer metadata",meta["mode_table"][k],dict(lam=w[:16],share=w[:16]/s["trace"],flag=flags,modes_90=s["modes_90"],common=s["common_direction_share"]))
        check("inputs",u+"/unit archive keys",archive_keys==set(z.files))
        z.close()
    check("embeddings","combined keys and viewer keys",expected_emb==set(all_emb.files) and table_keys==set(meta["mode_table"]))
    all_emb.close()
    return measurements


def at_depth(cross, key, a, b, ba, bb):
    if a>b:
        a,b,ba,bb = b,a,bb,ba
    return cross[key][a+"~"+b][f"{ba}x{bb}"]["8"]


def major_facts(M,cross,manifests):
    f = dict(stage="full",stage_word="full run",documents=24,cuts_per_document=64,rows=1536,cut_step=8,cut_first=8,cut_last=512,
             probes_per_bank=64,probes=128,bank_a_docs="24–27",bank_b_docs="28–31",row_docs="0–23",modes=16,units=5,has_random="yes",
             tail=12,rank=8,tie_pct=5,null_draws=1000,null_exhaustive="no",null_note="1,000 random ways of pairing the 24 documents.",
             random_note="The random-weights twin is in this data.",dense_max=256)
    for m,blocks in BLOCKS.items():
        prefix="model."+m
        f[prefix]=NAMES[m]
        f[prefix+".chosen"]=", ".join(map(str,blocks))
        f[prefix+".blocks"]=blocks[-1]+1
        f[prefix+".last"]=blocks[-1]
        f[prefix+".width"]=2048 if m=="olmo" else 768
    f["bank_distinct_ids"]=", ".join(map(str,sorted({x for u in UNITS for x in manifests[u]["bank_distinct_token_ids"].values()})))
    train = [(u,int(b),x) for u in UNITS if u.endswith("_trained") for b,x in M[u].items()]
    v = [x for u,b,x in train]
    mx = max(x["gates"][k] for bs in M.values() for x in bs.values() for k in ("R","W","D","shift","permuted"))
    f["gate_max_error"] = f"{mx:.0e}".replace("e-0","e-")
    def span(k,values):
        vals = list(values)
        f.update({k+".min":min(vals,default=None),k+".max":max(vals,default=None),k+".n":len(vals)})
    for origin in ORIGINS:
        span(f"m1.{origin}.modes_90",(x["D_dot|"+origin]["modes_90"] for x in v))
    span("m1.given.common",(x["D_dot|given"]["common_direction_share"] for x in v))
    f["m1.ceiling"] = 1536
    for k,p in (("m2.share","M2_between_prefix_share"),("m2.within_cut","M2_within_cut_share"),("m3b.departure","M3b_probe_share_of_departure"),
                ("m3b.differences","M3b_probe_share_of_differences"),("m5.distcorr","M5_out_distance_correlation")):
        span(k,(x[p] for x in v))
    low=[f"{NAMES[u.split('_')[0]]} block {b}" for u,b,x in train if x["M2_between_prefix_share"]<.01]
    f["m2.below_1pct"],f["m2.below_1pct_where"]=len(low),"; ".join(low) or "none"
    for m in BLOCKS:
        b,x=max(M[m+"_trained"].items(),key=lambda pair:pair[1]["M2_between_prefix_share"])
        f["m2."+m+".max_block"],f["m2."+m+".max"]=int(b),x["M2_between_prefix_share"]
    for tag,rows in (("m3",[x["M3_bank_stability"]["average"]["8"] for x in v]),("m5",[x["M5_out|average"]["8"] for x in v])):
        f[tag+".flagged"] = sum(bool(c["flag"]) for c in rows)
        span("m3.unflagged" if tag=="m3" else "m5.overlap_unflagged",(c["overlap"] for c in rows if not c["flag"]))
    f["m3.total"]=len(v)
    L = [x["M4_locality"] for x in v]
    last=str(max(OFFSETS))
    f["m4.offset_max"]=max(OFFSETS)
    for k,series,t in (("within_1","within_document","1"),("within_max","within_document",last),("other_max","other_document_same_cuts",last)):
        span("m4."+k,(item[series][t] for item in L))
    ds=[item["within_document"][str(t)]>item["other_document_same_cuts"][str(t)] for t in OFFSETS if t for item in L]
    f["m4.within_above_other"],f["m4.comparisons"]=sum(ds),len(ds)
    for key,n in (("document",24),("cut",64)):
        for view in ("D_dot","out","write"):
            span("m7."+key+"."+view,(x["M7_group_shares"][view][key]["share"] for x in v))
        f["m7."+key+".unstructured"]=(n-1)/1535
    f["blocks_trained"]=len(v)
    f["m7.doc_above_out"]=sum(x["M7_group_shares"]["D_dot"]["document"]["share"]>x["M7_group_shares"]["out"]["document"]["share"] for x in v)
    cells = [at_depth(cross,"D_dot|average",a+"_trained",b+"_trained",ba,bb) for a,b in itertools.combinations(BLOCKS,2) for ba,bb in zip(BLOCKS[a],BLOCKS[b])]
    ok=[c for c in cells if not c["flag"]]
    f.update({"m6.cells":len(cells),"m6.flagged":len(cells)-len(ok),"m6.unflagged":len(ok),
              "m6.above_null_max":sum(c["overlap"]>c["document_null_max"] for c in ok)})
    span("m6.overlap_unflagged",(c["overlap"] for c in ok))
    span("m6.null_max_unflagged",(c["document_null_max"] for c in ok))
    span("m6.null_mean",(c["document_null_mean"] for c in cells))
    return f


def format_number(x,digits=None,percent=False):
    if x is None:
        return "n/a"
    if isinstance(x,str):
        return x
    if percent:
        x *= 100
        if digits is None:
            digits = 0 if abs(x)>=9.95 else 1
    text = format(x,",d" if isinstance(x,int) and digits is None else f",.{3 if digits is None else digits}f")
    if float(text.replace(",","")) == 0:
        text = text.lstrip("-")
    return text+("%" if percent else "")


def chart_data(M,C):
    """Construct the chart's data independently. Appearance-only fields are ignored."""
    ans = {}
    depth = ["0","¼","½","¾","last"]
    unit_name = lambda u: NAMES[u.split("_")[0]]+(", random weights" if u.endswith("_init") else "")
    def chart(key,panels,**extra):
        ans[key]=dict(panels=panels,**extra)
    def series_plot(key,labels,funcs,flagfuncs=None):
        panels=[]
        for j,(title,fn) in enumerate(zip(labels,funcs)):
            series=[]
            for u in UNITS:
                xs=list(M[u].values())
                s=dict(name=unit_name(u),values=[fn(x) for x in xs])
                if flagfuncs and flagfuncs[j]:
                    s["hollow"]=[flagfuncs[j](x) for x in xs]
                series.append(s)
            panels.append(dict(title=title,series=series))
        chart(key,panels,categories=depth)
    for origin in ORIGINS:
        panels=[]
        for m in BLOCKS:
            series=[]
            for u in UNITS:
                if u.split("_")[0]!=m:
                    continue
                for i,x in enumerate(M[u].values()):
                    s="depth "+depth[i]+(", random weights" if u.endswith("_init") else "")
                    series.append(dict(name=s,y=x["D_dot|"+origin]["relative_singular_values"]))
            panels.append(dict(title=NAMES[m],x=list(range(1,65)),series=series))
        chart("spectra_"+origin,panels)
    rows=[]
    for u in UNITS:
        for i,(b,x) in enumerate(M[u].items()):
            s,t=x["D_dot|given"],x["D_dot|average"]
            cells=[unit_name(u),f"{b} ({depth[i]})",str(s["modes_90"]),str(t["modes_90"]),f'{s["participation"]:.1f}',f'{t["participation"]:.1f}',
                   format_number(s["common_direction_share"],percent=True),f'{s["rank_ceiling"]:,}']
            rows.append(dict(cells=[dict(text=x) for x in cells]))
    ans["spectra_table"]=dict(rows=rows)
    series_plot("m2",["All prefixes","Prefixes with the same cut"],[lambda x:x["M2_between_prefix_share"],lambda x:x["M2_within_cut_share"]])
    series_plot("m3b",["Of the change from the separator-only state","Of the differences between prefixes"],[lambda x:x["M3b_probe_share_of_departure"],lambda x:x["M3b_probe_share_of_differences"]])
    series_plot("m5",["Overlap with the block's output, first 8 modes","Correlation of distances between prefixes"],
                [lambda x:x["M5_out|average"]["8"]["overlap"],lambda x:x["M5_out_distance_correlation"]],[lambda x:x["M5_out|average"]["8"]["flag"],None])
    panels,local=[],[]
    for m in BLOCKS:
        xs=list(M[m+"_trained"].values())
        lines=[]
        for count in (8,16,32,64):
            vals=[x["M3_bank_stability"]["average"] for x in xs]
            cells=[(s if count==64 else s["first_"+str(count)])["8"] for s in vals]
            lines.append(dict(name=("all " if count==64 else "first ")+str(count)+" probes of each bank",values=[c["overlap"] for c in cells],hollow=[c["flag"] for c in cells]))
        panels.append(dict(title=NAMES[m],series=lines))
        lines=[]
        for i in (0,2,4):
            for name,label in (("within_document","same document"),("other_document_same_cuts","other document, same cuts")):
                lines.append(dict(name="depth "+depth[i]+": "+label,y=[xs[i]["M4_locality"][name][str(t)] for t in OFFSETS]))
        local.append(dict(title=NAMES[m],x=list(range(len(OFFSETS))),series=lines))
    chart("m3",panels,categories=depth)
    chart("m4",local,xticklabels=list(map(str,OFFSETS)))
    for label in ("cut","document"):
        panels=[]
        for m in BLOCKS:
            xs=list(M[m+"_trained"].values())
            lines=[]
            for view,s in (("D_dot","answer table (this study)"),("out","block's output"),("write","block's write (output − input)")):
                lines.append(dict(name=s,values=[x["M7_group_shares"][view][label]["share"] for x in xs]))
            panels.append(dict(title=NAMES[m],refline={"y":((24 if label=="document" else 64)-1)/1535},series=lines))
        chart("m7_"+label,panels,categories=depth)
    for wt in ("trained","init"):
        paired=[(a+"_"+wt,b+"_"+wt) for a,b in itertools.combinations(BLOCKS,2) if a+"_"+wt in UNITS and b+"_"+wt in UNITS]
        for key in ("D_dot|average","D_dot|given","out|average","grid"):
            panels=[]
            for a,b in paired:
                aa,bb=BLOCKS[a.split("_")[0]],BLOCKS[b.split("_")[0]]
                if key=="grid":
                    mat=[[at_depth(C,"D_dot|average",a,b,i,j) for j in bb] for i in aa]
                    panels.append(dict(title=f"{unit_name(a)} (rows) and {unit_name(b)} (columns)",rows=[f"{i} ({t})" for i,t in zip(aa,depth)],cols=[f"{i} ({t})" for i,t in zip(bb,depth)],
                                       z=[[c["overlap"] for c in row] for row in mat],marks=[[c["flag"] for c in row] for row in mat],
                                       extra=[[{"documents permuted, largest":f'{c["document_null_max"]:.2f}'} for c in row] for row in mat]))
                else:
                    cells=[at_depth(C,key,a,b,i,j) for i,j in zip(aa,bb)]
                    lines=[]
                    for col,word in (("overlap","the two checkpoints, same prefixes"),("document_null_mean","documents permuted: average"),("document_null_max","documents permuted: largest"),("row_shuffle_mean","rows shuffled freely: average")):
                        s=dict(name=word,values=[c[col] for c in cells])
                        if col=="overlap":
                            s["hollow"]=[c["flag"] for c in cells]
                        lines.append(s)
                    panels.append(dict(title=f"{unit_name(a)} and {unit_name(b)}",series=lines))
            if key=="grid":
                chart("m6grid_"+wt,panels)
            else:
                chart("m6_"+key.replace("|","_")+"_"+wt,panels,categories=depth)
    return ans


def compare_charts(charts,want,group="charts"):
    numeric_payload={"values","y","x","z","marks","hollow","refline","extra","cells","xticklabels","categories","series","rows","panels"}
    if group=="whole_kernel":
        numeric_payload |= {"columns","sub","small","text","title","label","name","color","marker","ylabel","xlabel","yrange"}
    def walk(path,actual,expected):
        if isinstance(expected,dict):
            # Reject any unverified data series in an otherwise familiar chart.
            check(group,path+"/fields",isinstance(actual,dict) and set(expected)<=set(actual) and not ((set(actual)&numeric_payload)-set(expected)))
            for k,v in expected.items():
                if k in actual:
                    walk(path+"/"+k,actual[k],v)
        elif isinstance(expected,list) and expected and isinstance(expected[0],(list,dict)):
            check(group,path+"/count",len(actual)==len(expected))
            for i,(a,b) in enumerate(zip(actual,expected)):
                walk(path+"/"+str(i),a,b)
        else:
            match(group,path,actual,expected,rtol=0,atol=2e-12)
    check(group,"expected figures",set(charts)==set(want))
    for k in sorted(charts.keys()&want.keys()):
        walk(k,charts[k],want[k])


def numeric_chart_points(actual, independent, key):
    """Verify every unrounded plotting coordinate directly against the raw-data path."""
    if isinstance(independent,dict):
        for label, val in independent.items():
            if label in actual:
                numeric_chart_points(actual[label],val,key+"/"+label)
    elif isinstance(independent,list) and independent:
        if isinstance(independent[0],(dict,list)):
            for j,(a,b) in enumerate(zip(actual,independent)):
                numeric_chart_points(a,b,key+f"/{j}")
        elif all(isinstance(x,(float,np.floating)) for x in independent):
            match("charts",key+"/independent",actual,independent)
    elif isinstance(independent,(float,np.floating)):
        match("charts",key+"/independent",actual,independent)


def matched_cells(C,kind,origin,r):
    cells=[]
    for a,b in itertools.combinations(sorted(UNITS),2):
        count=a.endswith("_init")+b.endswith("_init")
        if kind!=("TT","TR","RR")[count] and kind!="all":
            continue
        blocks=zip(BLOCKS[a.split("_")[0]],BLOCKS[b.split("_")[0]])
        cells.extend(C[origin][a+"~"+b][f"{ba}x{bb}"][str(r)] for ba,bb in blocks)
    return cells


def extra_facts(M,C,ms):
    f={}
    def span(k,it):
        v=list(it)
        f[k+".min"],f[k+".max"],f[k+".n"]=min(v,default=None),max(v,default=None),len(v)
    trained=[(u,b,x) for u in UNITS if u.endswith("_trained") for b,x in M[u].items()]
    random=[(u,b,x) for u in UNITS if u.endswith("_init") for b,x in M[u].items()]
    twins=[(M[u.replace("_init","_trained")][b],x) for u,b,x in random]
    n90=lambda x:x["D_dot|average"]["modes_90"]
    dep=lambda x:x["M3b_probe_share_of_differences"]
    group=lambda x,label,view="D_dot":x["M7_group_shares"][view][label]["share"]
    matched_trained=[(u,b,x) for u,b,x in trained if u.replace("_trained","_init") in M]
    f.update({"random.models":"Pythia-160m and OLMo-1B","random.n_models":2,"random.blocks":len(random)})
    for label,view in itertools.product(("document","cut"),("D_dot","out")):
        span("m7r."+label+"."+view,(group(x,label,view) for _,_,x in random))
    f["m7.doc_random_above_trained"]=sum(group(r,"document")>group(t,"document") for t,r in twins)
    span("m7.matched.document.D_dot",(group(t,"document") for t,r in twins))
    unstr=63/1535
    first=[group(x,"cut") for _,b,x in trained if b=="0"]
    last=[group(x,"cut") for u,b,x in trained if int(b)==BLOCKS[u.split("_")[0]][-1]]
    f["m7.cut.above_unstructured"]=sum(group(x,"cut")>unstr for _,_,x in trained)
    f["m7.cut.last_below"]=sum(v<unstr for v in last)
    f["m7.cut.first_over_unstructured"]=max(first)/unstr
    span("m7.cut.first",first)
    span("m7.cut.last",last)
    span("m1r.average.modes_90",(n90(x) for _,_,x in random))
    for k,z in (("trained",matched_trained),("random",random)):
        span("m1r.after_first."+k,(n90(x) for u,b,x in z if b!="0"))
        for u,b,x in z:
            if b=="0":
                f["m1r.first."+u.split("_")[0]+"."+k]=n90(x)
    f["m1r.trained_more"]=sum(n90(t)>n90(r) for t,r in twins)
    span("m1.mamba_trained.average.modes_90",map(n90,M["mamba_trained"].values()))
    f["m3b.trained_half"]=sum(dep(x)>=.5 for _,_,x in trained)
    f["m3b.trained_above_random"]=sum(dep(t)>dep(r) for t,r in twins)
    for m in ("pythia","olmo"):
        rows=list(M[m+"_init"].values())
        span("m3b.random."+m,map(dep,rows))
        span("m3b.random."+m+".after_first",map(dep,rows[1:]))
        span("m5.random."+m+".distcorr",(x["M5_out_distance_correlation"] for x in rows))
        span("m2.random."+m,(x["M2_between_prefix_share"] for x in rows))
    f["m3b.trained_below_half_where"]="; ".join(f"{NAMES[u.split('_')[0]]} block {b} ({format_number(dep(x),percent=True)})" for u,b,x in trained if dep(x)<.5) or "none"
    s=[x["M3_bank_stability"]["average"]["8"] for _,_,x in random]
    span("m3r.unflagged",(z["overlap"] for z in s if not z["flag"]))
    f["m3r.flagged"]=sum(z["flag"] for z in s)
    first8=[x["M3_bank_stability"]["average"]["first_8"]["8"] for _,_,x in trained]
    span("m3.first8.unflagged",(c["overlap"] for c in first8 if not c["flag"]))
    f["m3r.where"]=" and ".join(sorted({NAMES[u.split("_")[0]] for u,_,x in random if not x["M3_bank_stability"]["average"]["8"]["flag"]})) or "none"
    f["m3.r16_unflagged"]=sum(not x["M3_bank_stability"]["average"]["16"]["flag"] for _,_,x in trained)
    loc=[x["M4_locality"] for _,_,x in random]
    for a,b in (("within_max","within_document"),("other_max","other_document_same_cuts")):
        span("m4r."+a,(s[b][str(max(OFFSETS))] for s in loc))
    diff=[v["within_document"][str(t)]>v["other_document_same_cuts"][str(t)] for v in loc for t in OFFSETS if t]
    f["m4r.within_above_other"],f["m4r.comparisons"]=sum(diff),len(diff)
    f["m4r.above_trained"]=sum(r["M4_locality"]["within_document"][str(t)]>a["M4_locality"]["within_document"][str(t)] for a,r in twins for t in OFFSETS if t)
    f["m1.ceiling_average"]=min(x["D_dot|average"]["rank_ceiling"] for bs in M.values() for x in bs.values())
    f["m5r.flagged"]=sum(x["M5_out|average"]["8"]["flag"] for _,_,x in random)
    f["m5r.cells"]=len(random)
    for cls in ("TT","TR","RR"):
        for o in ORIGINS:
            cells=[c for r in RANKS for c in matched_cells(C,cls,"D_dot|"+o,r)]
            valid=[c for c in cells if not c["flag"]]
            tag="m6s."+cls+"."+o
            f[tag+".cells"],f[tag+".unflagged"]=len(cells),len(valid)
            f[tag+".above_max"]=sum(c["overlap"]>c["document_null_max"] for c in valid)
            for suffix,key in (("overlap","overlap"),("null_max","document_null_max")):
                span(tag+"."+suffix,(c[key] for c in valid))
        cells=matched_cells(C,cls,"D_dot|average",8)
        f["m6s."+cls+".lead.cells"]=len(cells)
        f["m6s."+cls+".lead.flagged"]=sum(c["flag"] for c in cells)
    for cls,n in (("TT",0),("TR",1),("RR",2)):
        descriptions=[]
        for u,v in itertools.combinations(UNITS,2):
            if u.endswith("_init")+v.endswith("_init")!=n:
                continue
            a,b=sorted((u,v))
            for rank in RANKS:
                for depth,ba,bb in zip(("0","¼","½","¾","last"),BLOCKS[a.split("_")[0]],BLOCKS[b.split("_")[0]]):
                    val=C["D_dot|given"][a+"~"+b][f"{ba}x{bb}"][str(rank)]
                    if not val["flag"]:
                        descriptions.append(f'{val["overlap"]:.2f} against {val["document_null_max"]:.2f} (depth {depth}, rank {rank})')
        f["m6s."+cls+".given.readable_list"]="; ".join(descriptions) or "none"
    all_blocks=[x for bs in M.values() for x in bs.values()]
    f.update({"checks.g2_cuts":"1, 8, 264 and 512","checks.g2_n_cuts":4,"checks.g2_document":0,"checks.g2_probes":6,
              "checks.g2_locality_cuts":"1","checks.g3_cases":126,"checks.g3_eligible":1512,"checks.g3_every":12})
    f["sens.blocks"]=len(all_blocks)
    f["sens.same_average"]=sum(all(x[k+"|average"]["modes_90"]==n90(x) and abs(x[k+"|average"]["trace"]/x["D_dot|average"]["trace"]-1)<=1e-4 for k in ("W_dot","R_dot")) for x in all_blocks)
    f["sens.eq_dropped"]=sum(sum(x["eq_dropped_probes"].values()) for x in all_blocks)
    for key in ("R","W"):
        span("sens.common."+key,(x[key+"_dot|given"]["common_direction_share"] for _,_,x in trained))
    for key in ("eq","cos"):
        metric=lambda x:x["D_"+key+"|average"]["modes_90"]
        span("sens."+key+".modes_90",(metric(x) for _,_,x in trained))
        span("sens."+key+".ratio",(metric(x)/n90(x) for x in all_blocks))
    f["m6s.ranks"]="4, 8 and 16"
    for n,cls in enumerate(("TT","TR","RR")):
        cells=[r for o in ORIGINS for pair,grid in C["D_dot|"+o].items() if sum(u.endswith("_init") for u in pair.split("~"))==n for ranks in grid.values() for r in ranks.values()]
        ok=[r for r in cells if not r["flag"]]
        f["m6g."+cls+".cells"]=len(cells)
        f["m6g."+cls+".unflagged"]=len(ok)
        f["m6g."+cls+".above_max"]=sum(r["overlap"]>r["document_null_max"] for r in ok)
    cc=matched_cells(C,"all","cut_average",4)
    span("m6.cut_average",(c["overlap"] for c in cc if not c["flag"]))
    f["m6.cut_average.flagged"]=sum(c["flag"] for c in cc)
    f["m6.cut_average.cells"]=len(cc)
    unavailable=0
    for pair,grid in C["cut_average"].items():
        a,b=pair.split("~")
        indices=zip(BLOCKS[a.split("_")[0]],BLOCKS[b.split("_")[0]])
        unavailable += all(grid[f"{ba}x{bb}"]["4"]["flag"] for ba,bb in indices)
    f["m6.cut_average.pairs"]=len(C["cut_average"])
    f["m6.cut_average.pairs_unreadable"]=unavailable
    f["m6.cut_average.pair_min"]=min(c["overlap"] for c in cc if not c["flag"])
    span("m6.row_shuffle",(c["row_shuffle_mean"] for c in matched_cells(C,"TT","D_dot|average",8)))
    failed=ms["mamba_init"]["blocks"]
    f.update({"excluded.n":1,"excluded.units":"Mamba-130m with random weights"})
    tag="excluded.mamba_init."
    words=lambda xs:", ".join(xs[:-1])+" and "+xs[-1] if len(xs)>1 else xs[0]
    failed_blocks=[b for b,x in failed.items() if not x["gates"]["passed"]]
    f[tag+"blocks_failed"],f[tag+"n_failed"]=words(failed_blocks),len(failed_blocks)
    f[tag+"blocks"]=words(list(failed))
    gs=[x["gates"] for x in failed.values()]
    for k in ("R","D","W"):
        f[tag+k+".worst"]=f"{max(x[k] for x in gs):.1e}".replace("e-0","e-")
        f[tag+k+".limit"]=f"{LIMIT[k]:.0e}".replace("e-0","e-")
    for k in ("shift","permuted"):
        f[tag+k+".largest"]=f"{max(x[k] for x in gs):.1e}".replace("e-0","e-")
    f[tag+"shift_cases"]=max(x["shift_cases"] for x in gs)
    ledger=read(ROOT/"exp1/runs/hankel_ledger.json")
    f["spend.cap"]=ledger["caps"]["total"]
    total=0
    for stage in ("full","pilot"):
        rows=[r for r in ledger["calls"] if r["stage"]==stage]
        costs=[r["result"]["estimated_usd"] for r in rows if (r.get("result") or {}).get("estimated_usd") is not None]
        held=[r["reserved_usd"] for r in rows if (r.get("result") or {}).get("estimated_usd") is None]
        f["spend."+stage+".estimated"]=sum(costs)
        f["spend."+stage+".unused"]=sum(held)
        f["spend."+stage+".idle_calls"]=len(held)
        total+=sum(costs)+sum(held)
    f["spend.total"]=total
    return f


def extra_charts(expected,M,C):
    depth=expected["m2"]["categories"]
    for label in ("cut","document"):
        name="m7_"+label
        original=expected.pop(name)
        expected[name+"_views"]=original
        panels=[]
        for m,old in zip(BLOCKS,original["panels"]):
            ss=[]
            for view,txt in (("D_dot","answer table"),("out","block's output")):
                for w,word in (("trained","trained"),("init","random weights")):
                    u=m+"_"+w
                    vals=[x["M7_group_shares"][view][label]["share"] for x in M[u].values()] if u in M else [None]*5
                    ss.append(dict(name=txt+", "+word,values=vals))
            panels.append(dict(title=NAMES[m],refline=old["refline"],series=ss))
        expected[name]=dict(panels=panels,categories=depth)
    local,twins=[],[]
    for m in ("pythia","olmo"):
        xs=list(M[m+"_init"].values())
        line=[]
        for i in (0,2,4):
            for k,label in (("within_document","same document"),("other_document_same_cuts","other document, same cuts")):
                line.append(dict(name="depth "+depth[i]+": "+label,y=[xs[i]["M4_locality"][k][str(t)] for t in OFFSETS]))
        local.append(dict(title=NAMES[m]+", random weights",series=line,x=list(range(len(OFFSETS)))))
        cells=[at_depth(C,"D_dot|average",m+"_init",m+"_trained",b,b) for b in BLOCKS[m]]
        series=[]
        for name,k in (("the two checkpoints, same prefixes","overlap"),("documents permuted: average","document_null_mean"),("documents permuted: largest","document_null_max"),("rows shuffled freely: average","row_shuffle_mean")):
            d=dict(name=name,values=[c[k] for c in cells])
            if k=="overlap":
                d["hollow"]=[c["flag"] for c in cells]
            series.append(d)
        twins.append(dict(title=NAMES[m]+" and its random-weights twin",series=series))
    expected["m4_init"]=dict(xticklabels=list(map(str,OFFSETS)),panels=local)
    expected["m6_twin"]=dict(categories=depth,panels=twins)
    rows=[]
    for cls,word in (("TT","trained and trained"),("TR","trained and random weights"),("RR","random weights and random weights")):
        for o,title in (("average","average prefix"),("given","separator-only state")):
            cells=[dict(text=word),dict(text=title)]
            for r in RANKS:
                cs=matched_cells(C,cls,"D_dot|"+o,r)
                valid=[c for c in cs if not c["flag"]]
                count=sum(c["overlap"]>c["document_null_max"] for c in valid)
                cells.append(dict(text=f"{len(valid)} of {len(cs)}",small=f"{count} above the largest re-pairing" if valid else "none readable",muted=not valid))
            rows.append(dict(cells=cells))
    expected["m6_summary"]=dict(rows=rows)
    sensitivity=[]
    for u in UNITS:
        for i,(b,x) in enumerate(M[u].items()):
            title=NAMES[u.split("_")[0]]+(", random weights" if u.endswith("_init") else "")
            labels=[title,f"{b} ({depth[i]})"]+[str(x[k+"|average"]["modes_90"]) for k in ("D_dot","D_eq","D_cos")]
            labels += [format_number(x[k+"_dot|given"]["common_direction_share"],percent=True) for k in ("D","W","R")]
            sensitivity.append(dict(cells=[dict(text=s) for s in labels]))
    expected["sensitivity_table"]=dict(rows=sensitivity)


def digest(data,compact=False):
    return hashlib.sha256(json.dumps(data,sort_keys=True,separators=(",",":") if compact else None).encode()).hexdigest()


def metadata_checks(meta,results,ms,pool):
    check("inputs","included units",set(results["units"])==set(UNITS)=={u["key"] for u in meta["units"]})
    check("inputs","frozen models and depth",meta["checkpoints"]==list(BLOCKS) and meta["modes"]==16 and meta["origins"]==list(ORIGINS) and meta["tail"]==12 and meta["tie"]==1.05 and meta["null"]==1e-10)
    check("inputs","full ledger stage and coverage",meta["stage"]=="full" and meta["expected_units"]==["pythia_trained","pythia_init","mamba_trained","mamba_init","olmo_trained","olmo_init"] and
          meta["missing_cross"]==[] and meta["failed_gates"]==[] and meta["missing_units"]==[] and meta["complete"] is True)
    check("measures","trajectory null design",results["null"]==dict(kind="whole documents permuted at matching cuts",draws=1000,exhaustive=False,permutations=None) and
          (meta["null_kind"],meta["null_draws"],meta["null_exhaustive"])==(results["null"]["kind"],1000,False))
    check("rows_tokens","frozen pool and viewer document set",set(pool)==set(range(32)) and set(meta["documents"])==set(map(str,range(24))))
    rows=balanced_rows()
    check("rows_tokens","viewer row keys",list(map(list,zip(meta["rows"]["documents"],meta["rows"]["cuts"])))==rows)
    for d in range(24):
        doc=meta["documents"][str(d)]
        check("rows_tokens",f"document {d}/subset and every token",doc["subset"]==pool[d]["subset"] and doc["tokens"]==pool[d]["token_strings"][:512])
        for t in range(8,513,8):
            check("rows_tokens",f"hover {d}/{t}",doc["tokens"][max(0,t-meta["tail"]):t]==pool[d]["token_strings"][max(0,t-12):t])
    code = {k:sha(ROOT/"exp1"/k) for k in ("hankel_analyze.py","hankel.py","pack_hankel.py")}
    check("inputs","analysis and pack code hashes",digest(code)==meta["code_sha256"] and sha(ROOT/"SPEC_HANKEL.md")==meta["spec_sha256"])
    runchecks=dict(manifests={u:sha(SCR/u/"manifest.json") for u in UNITS},g2_cuts=[1,8,264,512],g2_origin=True,g2_document=0,g2_probes=6,g3_cases=126,g3_eligible=1512)
    check("inputs","pack sample record and included manifests",meta.get("run_checks")==runchecks)
    excluded=meta.get("excluded_units",[])
    check("inputs","precisely one excluded unit",len(excluded)==1 and excluded[0]["unit"]=="mamba_init")
    exrecord={}
    for e in excluded:
        if e["unit"]!="mamba_init":
            continue
        m=ms["mamba_init"]
        path=SCR/"mamba_init"/"manifest.json"
        limits=dict(LIMIT,origin_W=LIMIT["W"],permuted=LIMIT["D"])
        g={int(b):info["gates"] for b,info in m["blocks"].items()}
        failed={(b,k):(v[k],lim) for b,v in g.items() for k,lim in limits.items() if v[k]>lim}
        actual={(x["block"],x["gate"]):(x["value"],x["limit"]) for x in e["failed"]}
        start=len(CHECKS)
        check("inputs","exclusion manifest identity",e["attempt"]==m["attempt"]==full_ledger()["mamba_init"]["attempt"] and e["manifest_sha256"]==sha(path) and not m["passed"] and not full_ledger()["mamba_init"]["result"]["passed"])
        check("inputs","exclusion failed block/gate values",failed==actual and len(e["failed"])==len(actual) and sorted({b for b,k in failed})==e["blocks_failed"])
        for k,lim in limits.items():
            rec=[x for x in e["passed_everywhere"] if x["gate"]==k]
            if any(kk==k for b,kk in failed):
                check("inputs","excluded/partial gate/"+k,not rec)
            else:
                check("inputs","excluded/passing gate/"+k,len(rec)==1 and rec[0]["largest"]==max(v[k] for v in g.values()) and rec[0]["limit"]==lim and rec[0]["blocks"]==len(g))
        exrecord["mamba_init"]=dict(attempt=m["attempt"],manifest_sha256=sha(path),passed=all(c["passed"] for c in CHECKS[start:]) and bool(failed))
    return exrecord


def format_fact(key,v):
    if v is None or isinstance(v,str):
        return format_number(v)
    if key.startswith("m8."):
        if isinstance(v,(int,np.integer)):
            return format_number(int(v))
        if key.startswith("m8.energy."):
            return format_number(v,percent=True)
        digits = 3 if key.startswith(("m8.bank.trained.","m8.bank.trained_second","m8.bank.random.","m8.out.trained.","m8.out.olmo_middle.","m8.out_x.olmo_mid_others.")) else 2
        return format_number(v,digits)
    if key.startswith("spend."):
        return format_number(v,0 if key=="spend.cap" else None if key.endswith(".idle_calls") else 2)
    if key.endswith((".min",".max")):
        if any(s in key for s in ("modes_90","m1r.after_first")):
            return format_number(v,0)
        if key.startswith(("m2.","m3b.","m7.","m7r.")) or key.startswith(("m1.given.common","sens.common")):
            return format_number(v,percent=True)
        return format_number(v,3 if key.startswith(("m3r.","m6.row_shuffle")) else 2)
    if key=="m6.cut_average.pair_min":
        return format_number(v,2)
    if key.endswith(".unstructured"):
        return format_number(v,1,True)
    if key=="m7.cut.first_over_unstructured":
        return format_number(v,1)
    return format_number(v)


# Auditor's glossary of the wording differences reviewed on the full pack. A string
# in a numeric table cell is data too: do not wildcard text, numbers inside text,
# tooltip values, or names of series. New vocabulary needs an explicit review.
SITE_WORDS = {
    'label': [('two banks','two probe sets')],
    'title': [('its random-weights twin','its random-weights version'), ('separator-only state','empty prefix'),
              ('Prefixes with the same cut','Prefixes of the same length'), ('The two probe banks','The two probe sets')],
    'sub': [('average origin','from the average prefix'), ('separator origin','from the empty prefix'),
            ('no structure','random grouping'), ('origin at the average prefix','measured from the average prefix'),
            ('origin: raw output','from the raw output'), ('origin: separator-only state','from the empty prefix'),
            ('origin: zero write','from zero added (output = input)'), ("bank A's kernel against bank B's","set A's comparison table against set B's"),
            ('primary (any of the three origins)','main table (any of the three reference points)'),
            ('share of the write that differs between prefixes','share of what the block adds that differs between prefixes')],
    'name': [('probes of each bank','probes of each set'), ("block's write (output − input)",'what the block adds (output − input)'),
             ('other document, same cuts','other document, same two lengths'), ('documents permuted:','re-pairings:'),
             ('documents re-paired:','re-pairings:'), ('rows shuffled freely','prefixes shuffled freely'),
             ('the two checkpoints, same prefixes','the two models, same prefixes')],
    'text': [('separator-only state','empty prefix')],
    'xlabel': [('tokens between the two cuts','tokens between the two prefix lengths')],
    'ylabel': [('alignment of the whole kernels','alignment of the whole comparison tables'),
               ('share of the variation between cuts','share of the variation between prefix lengths')],
    'hollowLabel': [('hollow: cuts through near-equal modes (not interpreted)','hollow: not read (mode-cutoff rule)')],
    'hollowText': [('flagged: not interpreted','not read')], 'markLabel': [('flagged: cuts through near-equal modes','not read (mode-cutoff rule)')],
}


def expected_site_copy(obj, path=()):
    if isinstance(obj, list):
        return [expected_site_copy(v,path+(i,)) for i,v in enumerate(obj)]
    if isinstance(obj, dict):
        # Only the tooltip heading changes, never the value belonging to it.
        ans = {}
        for k,v in obj.items():
            new = 'largest re-pairing' if 'extra' in path and k=='documents permuted, largest' else k
            if new in ans:
                raise ValueError('ambiguous tooltip label at '+str(path))
            ans[new] = expected_site_copy(v,path+(k,))
        if len(path)==4 and path[0]=='panels' and path[2]=='series':
            roles = {'answer table, trained':'far', 'answer table, random weights':'near', 'answer table (this study)':'far'}
            if obj.get('name') in roles:
                ans['color'] = roles[obj['name']]
        return ans
    if isinstance(obj,str) and path:
        field = path[-1]
        if path[:1]==('columns',) and len(path)==3 and field=='label':
            obj={'checkpoint':'model','kernel':'compared on','origin':'measured from'}.get(obj,obj)
        if field in ('name','sub','text','title'):
            obj = obj.replace("block's output",'end-of-prefix output')
        for old,new in SITE_WORDS.get(field,()):
            obj = obj.replace(old,new)
    return obj


LEAD_KEYS = ('key_modes','key_probe','key_docshare')


def lead_payload(key, blocks):
    """Index the measurement by (quantity, unit, actual block number), never table order."""
    modes = key=='key_modes'
    payload = dict(categories=['first','¼','½','¾','last'], xlabel='depth of the block in its model', xname='depth ',
                   ylabel=dict(key_modes='modes for 90%',key_probe='share that depends on the probe',key_docshare='share between documents')[key],
                   yrange=[10,1600] if modes else [0,1], fmt='int' if modes else 'pct', panels=[],
                   cols=3,mobile_stack=True,interval=False,connect=True,dodge=7,direct=True,r=5)
    if modes:
        payload.update(yscale='log',yticks=[10,30,100,300,1000])
    for model,depths in BLOCKS.items():
        panel = dict(title=NAMES[model],sub='random-weights run excluded' if model=='mamba' else None,series=[])
        for weights in ('trained','init'):
            rand = weights=='init'
            series = dict(name='random weights' if rand else 'trained',short='random' if rand else 'trained',
                          color='near' if rand else 'far',values=[])
            if rand:
                series['marker']='diamond'
            for b in depths:
                value=None
                if not (rand and model=='mamba'):
                    m=blocks[model+'_'+weights][str(b)]
                    if modes:
                        value=m['D_dot|average']['modes_90']
                    elif key=='key_probe':
                        value=m['M3b_probe_share_of_differences']
                    else:
                        value=m['M7_group_shares']['D_dot']['document']['share']
                series['values'].append(value)
            panel['series'].append(series)
        if key=='key_docshare':
            y=(24-1)/(1536-1)
            panel['refline']=dict(y=y,label=f'random grouping, {y:.1%}',above=True,align='end')
        payload['panels'].append(panel)
    return payload


def figure_sources(manuscript,verified,entry):
    from html.parser import HTMLParser
    class Figures(HTMLParser):
        def handle_starttag(self,tag,attrs):
            a=dict(attrs)
            if tag!='figure' and not {'data-live','data-src'}.intersection(a) and 'live' not in (a.get('class') or '').split():
                return
            src=a.get('data-src') or ''
            key=src.rsplit('#',1)[-1]
            if (tag!='figure' or len(attrs)!=len(a) or src!='assets/x/h1-layer-states.json#'+key or key not in verified
                or not a.get('data-live') or a['data-live']!=verified.get(key) or 'live' not in (a.get('class') or '').split()):
                invalid.append(src)
            if key in LEAD_KEYS:
                leads.append((key,a.get('data-live')))
    invalid,leads=[],[]
    Figures().feed(manuscript)
    if entry and leads!=[(key,'points') for key in LEAD_KEYS]:
        invalid.append('expected the three lead point plots in quantity order')
    return invalid


def served_checks(generator,charts,published,measurements):
    from tempfile import TemporaryDirectory
    verified={}
    payload_sha=None
    try:
        with TemporaryDirectory() as temp:
            # Exercise the release entry point on the real pack, with its normal claims
            # enabled. Only its serialized output is the subject under test.
            generator.run_hankel(PACK,Path(temp))
            raw=(Path(temp)/'h1-layer-states.json').read_bytes()
            payload_sha=hashlib.sha256(raw).hexdigest()
            shown=json.loads(raw)
        check('charts','served/chart inventory',set(shown)==set(charts)|set(LEAD_KEYS) and not set(charts).intersection(LEAD_KEYS))
        for key,obj in charts.items():
            ok=key in shown and digest(shown[key])==digest(expected_site_copy(obj))
            check('charts','served/'+key+'/reviewed edits only',ok)
            if ok:
                if 'columns' in obj and 'rows' in obj:
                    verified[key]='table'
                else:
                    panel=obj['panels'][0]
                    if 'z' in panel:
                        verified[key]='heatmap'
                    elif 'y' in panel['series'][0]:
                        verified[key]='lines'
                    elif 'values' in panel['series'][0]:
                        verified[key]='points'
        for key in LEAD_KEYS:
            start=len(CHECKS)
            ok=key in shown and digest(shown[key])==digest(lead_payload(key,published))
            check('charts','served/'+key+'/exact data and encoding',ok)
            if ok:
                for p,q in zip(shown[key]['panels'],lead_payload(key,measurements)['panels']):
                    for s,t in zip(p['series'],q['series']):
                        match('charts','served/'+key+'/'+q['title']+'/'+t['name']+'/independent',s['values'],t['values'])
                if all(c['passed'] for c in CHECKS[start:]):
                    verified[key]='points'
    except (OSError,ValueError,KeyError,TypeError,IndexError) as e:
        check('charts','served/checks completed',False,error=str(e))
    return verified,payload_sha


def sentence_checks(facts,charts):
    # Use the actual presentation predicates with independent numerical inputs. The
    # checker is temporarily instrumented so one failing sentence cannot hide another.
    import tempfile
    sys.dont_write_bytecode=True
    sys.path.insert(0,str(ROOT/"site/xsite"))
    try:
        import gen_h1
    finally:
        sys.path.pop(0)
    original=gen_h1.claim
    gen_h1.claim=lambda ok,what:check("facts","sentence/"+what,ok)
    try:
        with tempfile.TemporaryDirectory() as temp:
            path=Path(temp)
            write(path/"facts.json",{k:dict(value=v,text=format_fact(k,v),source="independent reconstruction") for k,v in facts.items()})
            write(path/"charts.json",charts)
            gen_h1.run_hankel(path,path)
    except (ValueError,KeyError,TypeError) as e:
        check("facts","sentence checks completed",False,error=str(e))
    finally:
        gen_h1.claim=original
    return gen_h1


FROZEN_SPEC_SHA256 = "1b7519571637eea251dcb11e942e73041a5288c349b7295a27e98223b6cd52ff"


def frozen_spec_digest():
    original=(ROOT/"SPEC_HANKEL.md").read_bytes().split(b"\n## 9. As run")[0]
    return hashlib.sha256(original).hexdigest()


def cache_fingerprint():
    import inspect
    fns=(kernel_table,center,modes,flag,pairs,locality,measures,cross_numerics)
    return digest(dict(code=[inspect.getsource(f) for f in fns],spec=frozen_spec_digest(),
                       units=UNITS,blocks=BLOCKS,ranks=RANKS,origins=ORIGINS,offsets=OFFSETS,limits=LIMIT))


def numerical_files():
    paths=[SCR/"cross.json"]
    for u in (*UNITS,"mamba_init"):
        paths.append(SCR/u/"manifest.json")
        if u in UNITS:
            for b in BLOCKS[u.split("_")[0]]:
                paths.extend(SCR/u/f"block{b:02}.{ext}" for ext in ("json","npz"))
    return {str(p.relative_to(SCR)):sha(p) for p in paths}


def finish_cache():
    cross_numerics()
    write(SCR/"cache_index.json",dict(fingerprint=cache_fingerprint(),files=numerical_files()))


def precision_numerics():
    """An exact precision control for every discrete M6 permutation-tail count.
    Derive independent eigenvectors from the saved Grams whose bytes and entries
    the raw calculation already verified. A count is discontinuous in its inputs.
    """
    import inspect
    stamp=digest({"code":inspect.getsource(precision_numerics),"raw":sha(SCR/"cache_index.json")})
    dst=SCR/"precision_counts.json"
    if dst.exists() and read(dst)["fingerprint"]==stamp:
        return
    gr=None
    bases={}
    controls=[]
    for u in UNITS:
        manifest=read(SCR/u/"manifest.json")
        for b in BLOCKS[manifest["checkpoint"]]:
            tag=f"block{b:02}"
            cache=read(SCR/u/(tag+".json"))
            rawdir=SCR/"raw"/(u+"-"+tag)
            rawdir.mkdir(parents=True,exist_ok=True)
            f=get(manifest["attempt"],u,tag+".npz",rawdir)
            if sha(f)!=cache["source_sha256"][f.name]:
                raise ValueError(f"Changed Gram archive {u}/{b}")
            idx=np.flatnonzero(manifest["plan"]["balanced"])
            with np.load(f) as z, np.load(SCR/u/(tag+".npz")) as raw:
                gr=(z["A/D_dot"][np.ix_(idx,idx)]+z["B/D_dot"][np.ix_(idx,idx)])/2
                for view,K in (("D_dot",gr),("out",z["out"].astype("d"))):
                    for origin in ORIGINS:
                        key=view+"|"+origin
                        _,U=modes(K if origin=="given" else center(K),True)
                        U=np.ascontiguousarray(U[:,:16])
                        Ur=np.ascontiguousarray(raw[key+"/U"][:,:16])
                        # Frobenius distance between rank-r projectors divided by sqrt(r).
                        distances={}
                        for r in RANKS:
                            basis,rounded=U[:,:r],Ur[:,:r]
                            residual=rounded-basis@(basis.T@rounded)
                            distances[r]=float(np.sqrt(2/r)*np.linalg.norm(residual))
                        bases[u,b,key]=U,Ur,distances
            f.unlink()
            rawdir.rmdir()
            print("Full-precision M6 basis",u,b,flush=True)
    rng=np.random.default_rng(0)
    perm=np.stack([rng.permutation(24) for _ in range(1000)])
    for key in ("D_dot|given","D_dot|average","out|given","out|average"):
        for u,v in itertools.combinations(sorted(UNITS),2):
            for i,j in itertools.product(BLOCKS[u.split("_")[0]],BLOCKS[v.split("_")[0]]):
                left,right=bases[u,i,key],bases[v,j,key]
                margins=[]
                for a,b in zip(left[:2],right[:2]):
                    matched=a.T@b
                    d=a.reshape(24,64,16).transpose(0,2,1)[:,None] @ b.reshape(24,64,16)[None]
                    z=np.zeros((1000,16,16))
                    for doc in range(24):
                        z+=d[doc,perm[:,doc]]
                    margins.append({r:((z[:,:r,:r]**2).sum((1,2))-(matched[:r,:r]**2).sum())/r for r in RANKS})
                for r in RANKS:
                    orig,rounded=margins[0][r],margins[1][r]
                    flips=(orig>=0)!=(rounded>=0)
                    # Overlap is tr(PQ)/r. Trace Cauchy-Schwarz bounds its change by the
                    # sum of the normalized projector errors; a (null - observed) margin
                    # has twice this bound, including after a row permutation.
                    bound=2*(left[2][r]+right[2][r])+5e-12
                    controls.append(dict(key=key,pair=u+"~"+v,cell=f"{i}x{j}",rank=str(r),
                                         count=int((orig>=0).sum()),binary16_count=int((rounded>=0).sum()),
                                         flips=int(flips.sum()),max_flip_margin=float(np.abs(orig[flips]).max(initial=0)),
                                         max_margin_shift=float(np.abs(orig-rounded).max()),projector_bound=bound))
    write(dst,dict(fingerprint=stamp,controls=controls))


def m8_factor(gram):
    """Unit-Frobenius centred Gram for CKA, and trace-normalised scores for Procrustes."""
    if gram.dtype != np.float64 or not np.array_equal(gram, gram.T):
        raise ValueError("M8 needs a symmetric Gram promoted to float64 before centring")
    k = center(gram)
    trace = np.trace(k)
    if not trace > 0:
        raise ValueError("Zero-energy centred Gram")
    eigen, U = np.linalg.eigh(k)
    # The saved float32 endpoint Gram can have tiny negative eigenvalues. Only
    # the square root needs PSD projection; use the literal trace in the divisor.
    pos = eigen > 0
    X = np.ascontiguousarray((U[:, pos] * np.sqrt(eigen[pos] / trace))[:, ::-1])
    leading = X[:, :128].copy()
    energy = np.vdot(leading, leading)
    return dict(k=k / np.linalg.norm(k), X=X, leading=leading / np.sqrt(energy),
                energy=float(energy), clipped_trace_fraction=float(-eigen[~pos].sum()/trace))


def m8_observed(a, b):
    return float(np.vdot(a["k"], b["k"])), float(np.linalg.svdvals(a["X"].T @ b["X"]).sum())


def m8_permutations():
    rng = np.random.default_rng(1)
    perms = np.array([rng.permutation(24) for _ in range(1000)])
    if np.any((perms == np.arange(24)).all(axis=1)):
        raise ValueError("Identity in the specified seed-1 draws")
    return perms


def m8_cross(left, right, perms):
    """In the lexically second unit replace (doc, cut) with (perm[doc], cut)."""
    alignment, proc = m8_observed(left, right)
    docs = np.arange(24)
    # For each of the 24² pairs of documents, dot the 64x64 cut-by-cut tiles.
    # Permuting only the document indices reuses those products for every draw.
    def tiles(k):
        return k.reshape(24,64,24,64).transpose(0,2,1,3).reshape(576,4096)
    tile_dots = tiles(left["k"]) @ tiles(right["k"]).T
    right_tiles = (24*perms[:,:,None]+perms[:,None,:]).reshape(len(perms),576)
    anull = tile_dots[np.arange(576),right_tiles].sum(axis=1)

    A, B = left["leading"], right["leading"]
    leading = np.linalg.svdvals(A.T @ B).sum()
    a, b = A.reshape(24,64,128), B.reshape(24,64,128)
    products = a.transpose(0,2,1)[:,None] @ b[None]
    pnull = np.empty(len(perms))
    for start in range(0,len(perms),16):
        ids = perms[start:start+16]
        mat = np.zeros((len(ids),128,128))
        for doc in docs:
            mat += products[doc,ids[:,doc]]
        pnull[start:start+len(ids)] = np.linalg.svdvals(mat).sum(axis=1)
    # Direct row permutation checks the fast null implementation on the first
    # draw, including both row axes, preservation of cuts, and normalisation.
    rows = (64*perms[0,:,None]+np.arange(64)).ravel()
    direct = np.vdot(left["k"],right["k"][np.ix_(rows,rows)])
    direct_p = np.linalg.svdvals(A.T @ B[rows]).sum()
    if max(abs(direct-anull[0]),abs(direct_p-pnull[0])) > 5e-13:
        raise ArithmeticError("M8 direct row-permutation control failed")
    def summary(values, observed):
        return float(values.mean()), float(values.max()), int(np.count_nonzero(values >= observed))
    am, ax, ac = summary(anull,alignment)
    pm, px, pc = summary(pnull,leading)
    return dict(alignment=alignment,procrustes=proc,procrustes_leading=float(leading),
                alignment_null_mean=am,alignment_null_max=ax,alignment_null_at_or_above=ac,
                procrustes_leading_null_mean=pm,procrustes_leading_null_max=px,
                procrustes_leading_null_at_or_above=pc)


def m8_block(unit, block, workdir):
    tag = f"block{block:02}"
    manifest = read(SCR/unit/"manifest.json")
    attempt = full_ledger()[unit]["attempt"]
    if manifest["attempt"] != attempt:
        raise ValueError("Unexpected M8 manifest attempt")
    ids = np.flatnonzero(manifest["plan"]["balanced"])
    if [manifest["plan"]["rows"][i] for i in ids] != balanced_rows():
        raise ValueError("Unexpected balanced row identities or order")
    dest = workdir/unit
    dest.mkdir(exist_ok=True,parents=True)
    f = get(attempt,unit,tag+".npz",dest)
    old = read(SCR/unit/(tag+".json"))
    if sha(f) != old["source_sha256"][f.name]:
        raise ValueError(f"Gram differs from the audited response-table archive: {unit}/{tag}")
    with np.load(f) as z:
        a, b = (z[key][np.ix_(ids,ids)] for key in ("A/D_dot","B/D_dot"))
        out = z["out"]
        if a.dtype != np.float64 or b.dtype != np.float64 or out.dtype != np.float32 or out.shape != a.shape:
            raise ValueError("Unexpected M8 stored Gram precision or axes")
    f.unlink()
    pooled = (a+b)*0.5
    fa, fb = m8_factor(a), m8_factor(b)
    bank_a, bank_p = m8_observed(fa,fb)
    del a,b,fa,fb
    primary, endpoint = m8_factor(pooled), m8_factor(out.astype("d"))
    output_a, output_p = m8_observed(primary,endpoint)
    stats = dict(bank_alignment=bank_a,bank_procrustes=bank_p,output_alignment=output_a,
                 output_procrustes=output_p,energy_in_leading_modes=primary["energy"])
    return stats, {"D":primary,"out":endpoint}


def m8_fingerprint():
    import inspect
    fns = (center, balanced_rows, m8_factor, m8_observed, m8_permutations, m8_cross, m8_block, m8_numerics)
    return digest(dict(code=[inspect.getsource(f) for f in fns], previous=sha(SCR/"cache_index.json"),
                       blocks=BLOCKS,units=UNITS,numpy=np.__version__))


def m8_numerics():
    path = SCR/"m8.json"
    fingerprint = m8_fingerprint()
    if path.exists():
        e = read(path)
        if e["fingerprint"] == fingerprint and e["digest"] == digest(e["depths"]):
            return
    workdir = SCR/"m8-work"
    workdir.mkdir(exist_ok=True)
    perms = m8_permutations()
    depths = []
    for depth in range(5):
        progress = workdir/f"depth{depth}.json"
        if progress.exists():
            saved = read(progress)
            if saved["fingerprint"] == fingerprint and saved["digest"] == digest(saved["data"]):
                depths.append(saved["data"])
                continue
        factors = {}
        data = dict(units={},cross={"D":{},"out":{}},energies={},clipped_trace_fraction={})
        for u in UNITS:
            b = BLOCKS[u.split("_")[0]][depth]
            print("M8 balanced Grams",u,b,flush=True)
            stats, factors[u] = m8_block(u,b,workdir)
            data["units"][u] = {str(b):stats}
            data["energies"][u] = {v:k["energy"] for v,k in factors[u].items()}
            data["clipped_trace_fraction"][u] = {v:k["clipped_trace_fraction"] for v,k in factors[u].items()}
        for u,v in itertools.combinations(sorted(UNITS),2):
            i,j = (BLOCKS[w.split("_")[0]][depth] for w in (u,v))
            for view, cells in data["cross"].items():
                cells[u+"~"+v] = {f"{i}x{j}":m8_cross(factors[u][view],factors[v][view],perms)}
        del factors
        depths.append(data)
        write(progress,dict(fingerprint=fingerprint,data=data,digest=digest(data)))
        print("M8 verified unpermuted and 1,000 permuted comparisons, depth",depth,flush=True)
    write(path,dict(fingerprint=fingerprint,depths=depths,digest=digest(depths)))
    shutil.rmtree(workdir)


def m8_sample_fingerprint():
    import inspect
    return digest([inspect.getsource(m8_sample), inspect.getsource(m8_factor),
                   inspect.getsource(m8_observed), sha(SCR/"cache_index.json")])


def m8_sample():
    """Additional end-to-end M8 spot check from one binary16 response table and fp32 endpoints."""
    dest = SCR/"m8-binary16-sample.json"
    fingerprint = m8_sample_fingerprint()
    if dest.exists():
        old = read(dest)
        if old["fingerprint"] == fingerprint and old["digest"] == digest([old["values"],old["diagnostics"]]):
            return
    unit, block = "pythia_trained", 0
    folder = SCR/"raw"/"m8-sample"
    folder.mkdir(exist_ok=True,parents=True)
    manifest = read(SCR/unit/"manifest.json")
    reference = read(SCR/unit/"block00.json")["source_sha256"]
    def array(filename, key):
        f = get(manifest["attempt"],unit,filename,folder)
        if sha(f) != reference[filename]:
            raise ValueError("M8 response-table sample differs from the recorded source")
        with np.load(f) as z:
            x = z[key]
        f.unlink()
        return x
    ids = np.flatnonzero(manifest["plan"]["balanced"])
    D = array("block00_D.npz","D")
    bank = {}
    for name, probes in manifest["plan"]["banks"].items():
        gram = np.zeros((len(ids),len(ids)),dtype="d")
        for j in probes:
            x = D[ids,j].astype("d")
            gram += x @ x.T
        bank[name] = gram / len(probes)
    del D
    out = array("block00_audit.npz","y_end")[ids].astype("d")
    a, b = m8_factor(bank["A"]), m8_factor(bank["B"])
    primary = m8_factor((bank["A"]+bank["B"])/2)
    endpoint_gram = out @ out.T
    endpoint = m8_factor(endpoint_gram)
    gram_file = get(manifest["attempt"],unit,"block00.npz",folder)
    if sha(gram_file) != reference[gram_file.name]:
        raise ValueError("Changed Gram archive for the end-to-end M8 sample")
    with np.load(gram_file) as z:
        volume_a,volume_b = (z[k][np.ix_(ids,ids)] for k in ("A/D_dot","B/D_dot"))
        volume_out = z["out"].astype("d")
    gram_file.unlink()
    diagnostics = dict(relative_gram_errors={"A":relative(bank["A"],volume_a),"B":relative(bank["B"],volume_b),
                                             "out":relative(endpoint_gram,volume_out)})
    # Hold one side constant to isolate precision effects on the full cosine.
    vol_p,vol_o = m8_factor((volume_a+volume_b)/2),m8_factor(volume_out)
    diagnostics["binary16_primary_volume_output"] = m8_observed(primary,vol_o)[1]
    diagnostics["volume_primary_endpoint_vectors"] = m8_observed(vol_p,endpoint)[1]
    ba, bp = m8_observed(a,b)
    oa, op = m8_observed(primary,endpoint)
    values = dict(bank_alignment=ba,bank_procrustes=bp,output_alignment=oa,
                  output_procrustes=op,leading_energy_primary=primary["energy"],
                  leading_energy_output=endpoint["energy"])
    write(dest,dict(fingerprint=fingerprint,unit=unit,block=block,values=values,diagnostics=diagnostics,digest=digest([values,diagnostics])))
    folder.rmdir()


def m8_evidence():
    cached = read(SCR/"m8.json")
    depths = cached["depths"]
    check("inputs","M8 provenance and evidence digest",
          cached["fingerprint"] == m8_fingerprint() and cached["digest"] == digest(depths))
    expected = dict(units={u:{} for u in UNITS},cross={"D":{},"out":{}},
                    procrustes_null_modes=128,
                    null=dict(kind="whole documents permuted at matching cuts",seed=1,draws=1000))
    clipped = {}
    for depth,row in enumerate(depths):
        for u in UNITS:
            block = str(BLOCKS[u.split("_")[0]][depth])
            record = dict(row["units"][u][block])
            record["leading_energy_primary"] = record.pop("energy_in_leading_modes")
            record["leading_energy_output"] = row["energies"][u]["out"]
            expected["units"][u][block] = record
            clipped[u,block] = row["clipped_trace_fraction"][u]
        for view,side in row["cross"].items():
            for pair,cells in side.items():
                expected["cross"][view].setdefault(pair,{}).update(cells)
    return expected,clipped


def check_m8(source, expected, clipped, section):
    # Full precision for the stored Grams; the only rank truncation in the
    # specification is for the Procrustes null and its corresponding observation.
    # A negative tail from fp32 storage makes tr(K) differ from tr(K_+). Bound
    # its effect from the actual clipped mass, independently for each kernel.
    pairs = list(itertools.combinations(sorted(UNITS),2))
    def cells(u,v):
        return {f"{a}x{b}" for a,b in zip(BLOCKS[u.split("_")[0]],BLOCKS[v.split("_")[0]])}
    check("whole_kernel","M8 25 unit-blocks and 100 matched pair-depth-view cells",
          set(expected["units"])==set(UNITS) and all(set(expected["units"][u])==set(map(str,BLOCKS[u.split("_")[0]])) for u in UNITS)
          and set(expected["cross"])=={"D","out"} and all(set(side)=={u+"~"+v for u,v in pairs}
          and all(set(side[u+"~"+v])==cells(u,v) for u,v in pairs) for side in expected["cross"].values()))
    check("whole_kernel","M8 top-level fields",set(source)==set(expected))
    match("whole_kernel","M8/null",source.get("null"),expected["null"],rtol=0,atol=0)
    match("whole_kernel","M8/null rank",source.get("procrustes_null_modes"),128)
    for group in ("units","cross"):
        def walk(path, seen, want):
            if isinstance(want,dict):
                if not isinstance(seen,dict):
                    check("whole_kernel","M8/"+"/".join(path),False,reason="expected object")
                    return
                check("whole_kernel","M8/"+"/".join(path)+"/fields",set(want)==set(seen),
                      missing=sorted(set(want)-set(seen)),extra=sorted(set(seen)-set(want)))
                for k in seen.keys() & want.keys():
                    walk([*path,k],seen[k],want[k])
                return
            field = path[-1]
            name = "M8/"+"/".join(path)
            if isinstance(want,int):
                check("whole_kernel",name,type(seen) is int and seen==want,actual=seen,expected=want)
                return
            if type(seen) not in (int,float) or not np.isfinite(seen):
                check("whole_kernel",name,False,reason="expected a finite number")
                return
            tolerance = 2e-10
            if path[0]=="units":
                _,u,b,_ = path
                if field=="output_procrustes":
                    tolerance += sum(clipped[u,b].values())/2
                elif field=="leading_energy_output":
                    tolerance += clipped[u,b]["out"]
            elif field == "procrustes":
                _,view,pair,blocks,_ = path
                tolerance += sum(clipped[u,b][view] for u,b in zip(pair.split("~"),blocks.split("x")))/2
            match("whole_kernel",name,seen,want,rtol=0,atol=tolerance)
            # The literal-trace check above is retained. Also test the specific
            # alternative convention (normalisation after projecting to PSD).
            divisor = None
            if path[0]=="units" and field=="output_procrustes":
                divisor = np.sqrt((1+clipped[u,b]["D"])*(1+clipped[u,b]["out"]))
            elif path[0]=="units" and field.startswith("leading_energy_"):
                divisor = 1+clipped[u,b]["out" if field.endswith("output") else "D"]
            elif path[0]=="cross" and field=="procrustes":
                divisor = np.sqrt(np.prod([1+clipped[u,b][view]
                                           for u,b in zip(pair.split("~"),blocks.split("x"))]))
            if divisor is not None:
                match("whole_kernel",name+"/positive-spectrum trace control",seen,want/divisor,rtol=0,atol=2e-10)
        walk([group],source.get(group),expected[group])

    draws = m8_permutations()
    check("whole_kernel","M8 null consists of 1000 nonidentity whole-document permutations",
          draws.shape==(1000,24) and np.all(np.sort(draws,axis=1)==np.arange(24)) and
          not np.any(np.all(draws==np.arange(24),axis=1)))
    # A 3:1 scaling counterexample to the initially published equality condition.
    X = np.array([[1.,0.],[0.,2.],[-1.,-2.]])
    a, b = m8_factor(X @ X.T), m8_factor(9*(X @ X.T))
    _, value = m8_observed(a,b)
    check("whole_kernel","M8 spec equality condition includes uniform positive rescaling",
          abs(value-1)<1e-12 and "positive overall scale" in section,scaled_cosine=value)
    check("whole_kernel","M8 both retained-energy shares specified",
          all(k in section for k in ("leading_energy_primary","leading_energy_output")))
    sample = read(SCR/"m8-binary16-sample.json")
    check("inputs","M8 binary16 sample provenance",sample["fingerprint"]==m8_sample_fingerprint() and
          sample["digest"]==digest([sample["values"],sample["diagnostics"]]) and (sample["unit"],sample["block"])==("pythia_trained",0))
    for view,val in sample["diagnostics"]["relative_gram_errors"].items():
        limit = 2e-7 if view=="out" else .002
        check("inputs","M8 Pythia trained block 0 direct balanced Gram/"+view,val<=limit,relative_frobenius=val,limit=limit)
    return {k:dict(from_response_table=v,from_volume_gram=expected["units"]["pythia_trained"]["0"][k],
                   absolute=abs(v-expected["units"]["pythia_trained"]["0"][k]))
            for k,v in sample["values"].items()}


def m8_facts(whole):
    f = {"m8.draws":whole["null"]["draws"],"m8.modes":whole["procrustes_null_modes"]}
    def span(key, numbers):
        values = list(numbers)
        f[key+".min"],f[key+".max"],f[key+".n"] = min(values,default=None),max(values,default=None),len(values)
    records = [(u,b,c) for u,blocks in whole["units"].items() for b,c in blocks.items()]
    for view, name in (("D","primary"),("out","output")):
        span("m8.energy."+view,(c["leading_energy_"+name] for _,_,c in records))
    trained = [(u,b,c) for u,b,c in records if u.endswith("_trained")]
    for key,field in (("bank","bank_alignment"),("bank.procrustes","bank_procrustes"),
                      ("out","output_alignment"),("out.procrustes","output_procrustes")):
        span("m8."+key+".trained",(c[field] for _,_,c in trained))
    span("m8.bank.random",(c["bank_alignment"] for u,_,c in records if u.endswith("_init")))
    ordered = sorted((c["bank_alignment"],NAMES[u.split("_")[0]],b) for u,b,c in trained)
    f["m8.bank.trained_lowest_where"] = f"{ordered[0][1]} block {ordered[0][2]}"
    f["m8.bank.trained_second"] = ordered[1][0]
    for model in ("olmo","pythia"):
        span("m8.out.random."+model,(c["output_alignment"] for c in whole["units"][model+"_init"].values()))
    middle = BLOCKS["olmo"][1:-1]
    f["m8.olmo_middle.blocks"] = f"{middle[0]}, {middle[1]} and {middle[2]}"
    span("m8.out.olmo_middle",(whole["units"]["olmo_trained"][str(b)]["output_alignment"] for b in middle))
    olmo_middle = {"pythia":[], "others":[]}
    for view, pairs in whole["cross"].items():
        for n_init,label in enumerate(("TT","TR","RR")):
            rows = []
            for pair,grid in pairs.items():
                if pair.count("_init") != n_init:
                    continue
                for cell,r in grid.items():
                    blocks = tuple(map(int,cell.split("x")))
                    gap = r["alignment"]-r["alignment_null_max"]
                    rows.append((blocks==(0,0),gap,r))
                    units = pair.split("~")
                    if view=="out" and "olmo_trained" in units and blocks[units.index("olmo_trained")] in middle:
                        key = "pythia" if "pythia_trained" in units else "others"
                        olmo_middle[key].append((pair,r))
            key = "m8."+view+"."+label
            f[key+".procrustes_above"] = sum(r["procrustes_leading"]>r["procrustes_leading_null_max"] for _,_,r in rows)
            for tag, field in (("obs","alignment"),("null_mean","alignment_null_mean"),("null_max","alignment_null_max"),("procrustes","procrustes")):
                span(key+"."+tag,(r[field] for _,_,r in rows))
            for subset,group in (("",rows),(".first",[v for v in rows if v[0]]),(".after",[v for v in rows if not v[0]])):
                gaps = [g for _,g,_ in group]
                pos = [g for g in gaps if g>0]
                base = key+subset
                f[base+".cells"],f[base+".above"] = len(gaps),len(pos)
                span(base+".excess",pos)
                if subset:
                    span(base+".gap",gaps)
    other = olmo_middle["others"]
    base = "m8.out_x.olmo_mid_others"
    span(base,(c["alignment"] for _,c in other))
    f[base+".cells"],f[base+".models"] = len(other),len({p for p,_ in other})
    selected = [c for _,c in olmo_middle["pythia"]]
    base = "m8.out_x.olmo_pythia"
    for tag,field in (("obs","alignment"),("null_mean","alignment_null_mean"),("null_max","alignment_null_max")):
        span(base+"."+tag,(r[field] for r in selected))
    f[base+".equal_2dp"] = sum(f'{c["alignment"]:.2f}'==f'{c["alignment_null_max"]:.2f}' for c in selected)
    f[base+".not_above"] = sum(c["alignment"]<=c["alignment_null_max"] for c in selected)
    f[base+".depths"] = "¼, ½ and ¾"
    counts = [r["alignment_null_at_or_above"] for r in selected]
    f[base+".reach"] = f"{counts[0]}, {counts[1]} and {counts[2]}"
    compared = []
    for weight in ("init","trained"):
        pair = whole["cross"]["D"][f"olmo_{weight}~pythia_{weight}"]
        compared.append([pair[f"{a}x{b}"] for a,b in zip(BLOCKS["olmo"],BLOCKS["pythia"])])
    twins = list(zip(*compared))
    base = "m8.D.same.pythia_olmo"
    f[base+".depths"] = len(twins)
    f[base+".random_higher"] = sum(r["alignment"]>t["alignment"] for r,t in twins)
    f[base+".trained_further"] = sum(t["alignment"]-t["alignment_null_max"]>r["alignment"]-r["alignment_null_max"] for r,t in twins)
    describe = {u:("random-weights " if u.endswith("_init") else "trained ")+NAMES[u.split("_")[0]] for u in UNITS}
    f["m8.D.RR.models"] = " and ".join(describe[u] for u in UNITS if u.endswith("_init"))
    other_units = {u for p,_ in other for u in p.split("~") if u!="olmo_trained"}
    names = [describe[u] for u in UNITS if u in other_units]
    f["m8.out_x.olmo_mid_others.names"] = ", ".join(names[:-1])+" and "+names[-1]
    return f


def m8_charts(whole, facts):
    labels = ["0","¼","½","¾","last"]
    unit_name = {u:NAMES[u.split("_")[0]]+(", random weights" if u.endswith("_init") else "") for u in UNITS}
    def table(headers, rows):
        return dict(columns=[dict(label=h[0],**({"sub":h[1]} if len(h)>1 else {})) for h in headers],
                    rows=[dict(cells=[dict(text=s) for s in row]) for row in rows])
    def points(panels, unit=False):
        return dict(categories=labels,panels=panels,ylabel="alignment of the whole kernels",yrange=[0,1],
                    xlabel="relative depth of the block" if unit else "relative depth of both blocks")
    unit_panels = []
    for field,title,sub in (("bank_alignment","The two probe banks","bank A's kernel against bank B's"),
                            ("output_alignment","Answer table against the block's output","on the same prefixes")):
        series = []
        for u in UNITS:
            model,weights = u.split("_")
            values = [whole["units"][u][str(b)][field] for b in BLOCKS[model]]
            series.append(dict(name=unit_name[u],values=values,color=model,marker="circle" if weights=="trained" else "diamond"))
        unit_panels.append(dict(title=title,sub=sub,series=series))
    charts = {"m8_units":points(unit_panels,True)}
    headers = [("checkpoint",),("block","(depth)"),("two banks","alignment"),("two banks","Procrustes cosine"),
               ("against the output","alignment"),("against the output","Procrustes cosine"),
               ("leading 128 modes","share of the answer table's variation"),("leading 128 modes","share of the output's variation")]
    rows = []
    for u in UNITS:
        for b,label in zip(BLOCKS[u.split("_")[0]],labels):
            c = whole["units"][u][str(b)]
            rows.append([unit_name[u],f"{b} ({label})"]+
                        [format_number(c[k],3) for k in ("bank_alignment","bank_procrustes","output_alignment","output_procrustes")]+
                        [format_number(c[k],percent=True) for k in ("leading_energy_primary","leading_energy_output")])
    charts["m8_units_table"] = table(headers,rows)
    summaries,cell_tables = [],[]
    for view, view_name in (("D","answer table"),("out","block's output")):
        by_group,rows_by_group = {},{}
        for n_init,tag,description in ((0,"TT","trained and trained"),(1,"TR","trained and random weights"),(2,"RR","random weights and random weights")):
            panels,cell_rows = [],[]
            for u,v in itertools.combinations(UNITS,2):
                if sum(x.endswith("_init") for x in (u,v))!=n_init:
                    continue
                left,right = sorted((u,v))
                first, second = (BLOCKS[x.split("_")[0]] for x in (left,right))
                grid = whole["cross"][view][left+"~"+right]
                records = [grid[f"{a}x{b}"] for a,b in zip(first,second)]
                for b,c,depth,rec in zip(BLOCKS[u.split("_")[0]],BLOCKS[v.split("_")[0]],labels,records):
                    fields = ("alignment","alignment_null_mean","alignment_null_max","alignment_null_at_or_above",
                              "procrustes_leading","procrustes_leading_null_mean","procrustes_leading_null_max","procrustes_leading_null_at_or_above","procrustes")
                    cell_rows.append([view_name,unit_name[u]+" and "+unit_name[v],f"{b} and {c} ({depth})"]+
                                     [str(rec[k]) if k.endswith("_at_or_above") else format_number(rec[k],3) for k in fields])
                label_blocks = [", ".join(map(str,BLOCKS[x.split("_")[0]])) for x in (u,v)]
                series = []
                for key,name in (("alignment","the two models, same prefixes"),("alignment_null_mean","documents re-paired: average"),("alignment_null_max","documents re-paired: largest")):
                    s = dict(name=name,values=[c[key] for c in records],color={"alignment":"accent","alignment_null_mean":"mute","alignment_null_max":"mute2"}[key])
                    if key!="alignment":
                        s["marker"] = "diamond"
                    series.append(s)
                panels.append(dict(title=unit_name[u]+" and "+unit_name[v],sub="blocks "+" and ".join(label_blocks),series=series))
            by_group[tag],rows_by_group[tag] = panels,cell_rows
            key = "m8."+view+"."+tag
            counts = lambda field: f'{facts[key+"."+field]} of {facts[key+".cells"]}'
            ranges = []
            for field in ("obs","null_mean","null_max","excess"):
                digits = 3 if field=="excess" else 2
                lo,hi = (facts[f"{key}.{field}.{bound}"] for bound in ("min","max"))
                ranges.append(f"{lo:.{digits}f} to {hi:.{digits}f}")
            summaries.append([view_name,description,counts("above"),*ranges,counts("procrustes_above")])
        cell_tables.extend(rows_by_group["TT"]+rows_by_group["RR"]+rows_by_group["TR"])
        same = by_group["TT"]+by_group["RR"]
        if view=="D":
            charts["m8_cross_D"] = points(same)
            charts["m8_cross_D_TR"] = points(by_group["TR"])
        else:
            charts["m8_cross_out"] = points(same+by_group["TR"])
    headers = [("kernel",),("pair of models",),("above the largest re-pairing","alignment, matched depths"),
               ("alignment","the two models"),("re-pairings","average"),("re-pairings","largest"),
               ("excess","over the largest, where above"),("above the largest re-pairing","Procrustes cosine on the leading 128 modes, against its own re-pairings")]
    charts["m8_summary"] = table(headers,summaries)
    headers = [("kernel",),("pair of models",),("blocks","(depth)"),("alignment",),("re-pairings","average"),
               ("re-pairings","largest"),("re-pairings at or above","of 1,000"),("Procrustes cosine","leading 128 modes"),
               ("its re-pairings","average"),("its re-pairings","largest"),("its re-pairings at or above","of 1,000"),("Procrustes cosine","all modes (no re-pairing)")]
    charts["m8_cells_table"] = table(headers,cell_tables)
    return charts


def m8_article_checks(article, facts):
    check("facts","M8 post hoc status, average origin and rescaling in H1",
          "post hoc" in article.lower() and "positive overall scale" in article and "average prefix" in article)
    check("facts","M8 whole and truncated Procrustes and the two retained-energy ranges in H1",
          all(t in article for t in ("all modes", "leading {{fact:x.hk.m8.modes}} modes", "m8.energy.out.min","m8.energy.D.min"))
          and ("has no re-pairings" in article or "no re-pairing computed" in article))
    same = all(facts[f"m8.D.{g}.above"]==facts[f"m8.D.{g}.procrustes_above"] for g in ("TT","TR","RR"))
    check("facts","M8 agreement of counts has the stated scope",
          "gives the same counts." not in article or same)
    check("facts","M8 excess direction in plotted comparison", "light diamond above it" not in article)
    raw_max = facts["m8.out.olmo_middle.max"]
    check("facts","M8 rounded-down middle OLMo maximum is not stated as a strict upper bound",
          not ("at most {{fact:x.hk.m8.out.olmo_middle.max}}" in article and float(format_fact("m8.out.olmo_middle.max",raw_max))<raw_max))
    check("facts","M8 each pictured cell and both views referenced in H1",
          all("h1-layer-states.json#"+k+'"' in article for k in ("m8_cross_D","m8_cross_D_TR","m8_cross_out","m8_units","m8_units_table","m8_summary","m8_cells_table")))


def check_precision_counts(results,rawcross):
    control=read(SCR/"precision_counts.json")
    import inspect
    stamp=digest({"code":inspect.getsource(precision_numerics),"raw":sha(SCR/"cache_index.json")})
    check("inputs","full precision M6 control provenance",control["fingerprint"]==stamp)
    got=set()
    for c in control["controls"]:
        k,p,b,r=(c[x] for x in ("key","pair","cell","rank"))
        got.add((k,p,b,r))
        name=f"M6/{k}/{p}/{b}/{r}/count control"
        published=results[k][p][b][r]["document_null_share_at_or_above"]
        counts_ok=(published==c["count"]/1000 and rawcross[k][p][b][r]["document_null_share_at_or_above"]==c["binary16_count"]/1000)
        check("measures",name+"/exact integers at each precision",counts_ok)
        check("measures",name+"/all permutation margins within independently measured projector bound",
              c["max_margin_shift"]<=c["projector_bound"] and c["max_flip_margin"]<=c["projector_bound"],
              max_margin_shift=c["max_margin_shift"],projector_bound=c["projector_bound"])
    required={(k,p,b,r) for k,table in results.items() if k!="cut_average" for p,grid in table.items() for b,ranks in grid.items() for r in ranks}
    check("measures","M6 all tail counts checked at both precisions",got==required and len(control["controls"])==len(required)==3000)
    return control


def report():
    global PREFIX
    PREFIX=""
    CHECKS.clear()
    FROZEN_COVERAGE.clear()
    BINARY16_COUNTS.clear()
    index=read(SCR/"cache_index.json")
    check("inputs","cached numerical provenance",index["fingerprint"]==cache_fingerprint() and index["files"]==numerical_files())
    check("inputs","frozen protocol sections 1 through 8",frozen_spec_digest()==FROZEN_SPEC_SHA256)
    site=ROOT/"site"
    page_hashes={k:sha(site/k) for k in PAGES}
    article=" ".join((site/PAGES[1]).read_text().split())
    as_run=(ROOT/"SPEC_HANKEL.md").read_text().split("## 9. As run",1)[-1]
    check("inputs","section 9 documents locality-only G3 departure","126 of 1,512" in as_run and "No locality-only row" in as_run)
    check("facts","H1 states sampled G3 and locality-only omission","none was in the next-step" in article and "checks.g3_cases" in article and "checks.g3_eligible" in article)
    check("facts","H1 states translation changes uncentred spectrum and axes","does change the spectrum and the axes" in article)
    check("facts","H1 states rank-cut singular-value degeneracy","modes $r$ and $r+1$" in article and "in singular value" in article)
    check("facts","H1 scopes random probe contrast to paired checkpoints","m3b.trained_above_random" in article and "random.models" in article)

    inv={f"{PACK.name}/{p.relative_to(PACK)}":sha(p) for p in PACK.rglob("*") if p.is_file()}
    meta=read(PACK/"meta.json")
    ledger=ROOT/"exp1/runs/hankel_ledger.json"
    ledger_hash=sha(ledger)
    results=read(AN/"results.json")
    owncross=read(SCR/"cross.json")
    ms={u:read(SCR/u/"manifest.json") for u in (*UNITS,"mamba_init")}
    pool={int(x["id"]):x for x in read(PROBE)["contexts"] if x["kind"]=="pool"}
    manifest_checks(ms,pool)
    excluded=metadata_checks(meta,results,ms,pool)
    m8, clipped = m8_evidence()
    whole_bytes = (AN/"whole_kernel.json").read_bytes()
    whole = json.loads(whole_bytes)
    m8_sample_errors = check_m8(whole,m8,clipped,as_run.split("## 10.",1)[-1])
    srcpaths={"whole_kernel.json":AN/"whole_kernel.json","results.json":AN/"results.json","embeddings.npz":AN/"embeddings.npz","probe.json":PROBE,
              **{u+".npz":AN/(u+".npz") for u in UNITS}}
    sources={k:sha(v) for k,v in srcpaths.items()}
    check("inputs","M8 source hash binds the parsed bytes",sources["whole_kernel.json"]==hashlib.sha256(whole_bytes).hexdigest())
    tracked=[ROOT/"exp1"/name for name in ("pack_hankel.py","hankel_analyze.py","hankel.py")]+[ROOT/"SPEC_HANKEL.md"]
    dirt=subprocess.check_output(["git","status","--porcelain","--",*(str(p.relative_to(ROOT)) for p in tracked)],cwd=ROOT,text=True)
    check("inputs","committed pack and measure code",not dirt.strip() and meta["code_dirty"]==[])
    check("inputs","source inventory",sources==meta["sources"] and Path(meta["source_dir"]).resolve()==AN.resolve())
    check("inputs","run ledger",ledger_hash==(meta.get("spend") or {}).get("sha256"))
    expected_files={f"emb/{u}.bin" for u in UNITS}|{"charts.json","facts.json"}
    check("inputs","pack file list",set(meta["files"])==expected_files and {k.split("/",1)[1] for k in inv}==expected_files|{"meta.json"})
    for file,h in meta["files"].items():
        check("inputs","pack file/"+file,inv.get(PACK.name+"/"+file)==h["sha256"] and (PACK/file).stat().st_size==h["bytes"])
    measurements=block_data(meta,results)
    match("measures","M6",results["cross"],owncross)
    null_diagnostics=describe_null_count_differences(results["cross"])
    check_precision_counts(results["cross"],owncross)
    published={u:results["units"][u]["blocks"] for u in UNITS}
    facts=read(PACK/"facts.json")
    own=major_facts(measurements,owncross,ms)
    own.update(extra_facts(measurements,owncross,ms))
    exact=major_facts(published,results["cross"],ms)
    exact.update(extra_facts(published,results["cross"],ms))
    own_m8 = m8_facts(m8)
    own.update(own_m8)
    m8_article_checks(article,own_m8)
    try:
        exact_m8 = m8_facts(whole)
        packed_m8_charts = m8_charts(whole,exact_m8)
    except (KeyError,TypeError,ValueError) as err:
        check("whole_kernel","source permits reconstruction of all presentation data",False,error=str(err))
        exact_m8,packed_m8_charts = {},{}
    exact.update(exact_m8)
    check("facts","full fact key list",set(facts)==set(own),missing=sorted(set(own)-set(facts)),extra=sorted(set(facts)-set(own)))
    for k in sorted(facts.keys()&own.keys()):
        fact=facts[k]
        if k.startswith("m8."):
            # Monotone extrema retain the per-cell literal-vs-PSD trace discrepancy.
            tol = max(x for c in clipped.values() for x in c.values()) if ("procrustes" in k or ".energy." in k) else 0
            match("facts",k+"/independent",fact["value"],own[k],rtol=0,atol=2e-10+tol)
            if k not in exact:
                continue
        else:
            match("facts",k+"/independent",fact["value"],own[k])
        match("facts",k+"/published precision",fact["value"],exact[k],rtol=1e-12,atol=1e-13)
        expected=format_fact(k,exact[k])
        check("facts",k+"/display",fact["text"]==expected and bool(fact["source"]),**({} if fact["text"]==expected else {"expected":expected,"actual":fact["text"]}))
    charts=read(PACK/"charts.json")
    # The exact product uses source values checked above against D. This second path
    # distinguishes a packing error from unavoidable binary16 display rounding.
    chart_expect=chart_data(published,results["cross"])
    extra_charts(chart_expect,published,results["cross"])
    chart_expect.update(packed_m8_charts)
    compare_charts(charts,chart_expect)
    independent_m8_charts = m8_charts(m8,own_m8)
    compare_charts({k:v for k,v in charts.items() if k.startswith("m8_")},independent_m8_charts,"whole_kernel")
    owncharts=chart_data(measurements,owncross)
    extra_charts(owncharts,measurements,owncross)
    numeric_chart_points(charts,owncharts,"figures")
    generator=sentence_checks(own,{**charts,**independent_m8_charts})
    verified,payload_sha=served_checks(generator,charts,published,measurements)
    for page in PAGES:
        if not page.endswith(".html"):
            continue
        manuscript=(site/page).read_text()
        cited=set(re.findall(r"\{\{fact:x\.hk\.([^}]+)\}\}",manuscript))
        figs=set(re.findall(r'h1-layer-states\.json#([A-Za-z0-9_]+)',manuscript))
        check("facts",page+"/fact references",cited<=set(facts),missing=sorted(cited-set(facts)))
        invalid=figure_sources(manuscript,verified,page==PAGES[1])
        check("charts",page+"/figure references",figs<=verified.keys() and not invalid,missing=sorted(figs-verified.keys()),invalid=invalid)
    check("inputs","pack and page files stable throughout report",inv=={f"{PACK.name}/{p.relative_to(PACK)}":sha(p) for p in PACK.rglob("*") if p.is_file()} and
          page_hashes=={k:sha(site/k) for k in PAGES} and sources=={k:sha(v) for k,v in srcpaths.items()})
    gram_checks = [c for c in CHECKS if c["group"]=="inputs" and "/Gram/" in c["name"] and "relative_frobenius" in c]
    gram_maxima = {}
    for key,subset in (("all",gram_checks),
                       ("full_banks",[c for c in gram_checks if c["name"].endswith(("/Gram/A/D_dot","/Gram/B/D_dot"))]),
                       ("endpoint",[c for c in gram_checks if c["name"].endswith("/Gram/out")])):
        worst = max(subset,key=lambda c:c["relative_frobenius"])
        gram_maxima[key] = dict(cell=worst["name"],relative_frobenius=worst["relative_frobenius"])
    errors_by_field = {}
    for c in CHECKS:
        if c["group"]=="whole_kernel" and c["name"].startswith(("M8/units/","M8/cross/")) and "absolute" in c:
            field = c["name"].rsplit("/",1)[-1]
            if field not in errors_by_field or c["absolute"]>errors_by_field[field]["absolute"]:
                errors_by_field[field] = {"cell":c["name"],"absolute":c["absolute"]}
    # Section 10 now quotes two rounded absolute effects of the PSD convention.
    for names,field,printed in ((("bank_procrustes","procrustes","output_procrustes"),"output_procrustes",2.3e-7),
                                (("leading_energy_primary","leading_energy_output"),"leading_energy_output",7.7e-7)):
        candidates = [errors_by_field[k] for k in names if k in errors_by_field]
        peak = max(candidates,key=lambda c:c["absolute"],default={})
        check("whole_kernel","section 10 reported rounding effect/"+field,
              peak.get("cell")=="M8/units/pythia_trained/11/"+field and
              float(format(peak["absolute"],".2g"))==printed and peak["absolute"]<8e-7,
              measured=peak,rounded=printed)
    counts={g:{"checks":sum(c["group"]==g for c in CHECKS),"failed":sum(c["group"]==g and not c["passed"] for c in CHECKS)} for g in ("inputs","measures","embeddings","rows_tokens","charts","facts","whole_kernel")}
    output=dict(passed=all(c["passed"] for c in CHECKS),checks=CHECKS,counts=counts,
                auditor="GPT-6.2 Astra independent numpy implementation",frozen_protocol_sha256=FROZEN_SPEC_SHA256,script_sha256=sha(Path(__file__)),cache_index_sha256=sha(SCR/"cache_index.json"),
                generated_chart_payload_sha256=payload_sha,
                sources=sources,presentation_sha256=digest(page_hashes),presentation_files=page_hashes,pack_meta_sha256=inv[PACK.name+"/meta.json"],
                excluded_units=excluded,ledger_sha256=ledger_hash,inventory=dict(algorithm="sha256",files=inv,digest=digest(inv,True)),
                m8=dict(cache_sha256=sha(SCR/"m8.json"),binary16_sample_sha256=sha(SCR/"m8-binary16-sample.json"),
                        binary16_sample=dict(unit="pythia_trained",block=0,comparison=m8_sample_errors,**read(SCR/"m8-binary16-sample.json")["diagnostics"]),
                        maximum_absolute_discrepancies=errors_by_field,response_table_gram_validation=gram_maxima,
                        positive_trace_control="The rounded output endpoint Grams can have tiny negative eigenvalues. Each full score is checked with its literal trace, allowing only the independently observed clipped mass plus 2e-10 arithmetic tolerance, and again with the positive-spectrum trace at 2e-10. CKA uses the unprojected centred kernel; rank-128 Procrustes uses only the retained positive eigenvalues. All integer exceedance counts are exact.",

                        permutations_sha256=hashlib.sha256(m8_permutations().astype("<i4").tobytes()).hexdigest(),
                        method="Fetched one Volume block at a time and matched its SHA256 to the original response-table audit. Independently centred each Gram on the manifest balanced rows in float64; equal-weight bank mean; CKA by Frobenius products and Procrustes by singular values of the cross-product of trace-normalised score matrices. All ten unit pairs, five matched depths, both views. Seed 1; permuted the lexically second unit with a common stream at every cell. Two-sided row and column reindexing retains cuts. Verified a direct row permutation per cell. Full-rank CKA and 128-mode Procrustes nulls; count criterion >=, 1000 draws. No new model execution.",
                        findings=["The original equality wording omitted a uniform positive scale; the scale factor cancels from the cosine.",
                                  "The original JSON reported only the primary retained energy although both views were truncated; both explicit fields are checked against independent spectra.",
                                  "CKA and Procrustes weight individual large modes more heavily, but a sufficiently numerous tail can contribute substantially, particularly to the full Procrustes cosine.",
                                  "An earlier H1 draft assigned the same exceedance counts to both metrics. The primary mixed trained/random pairs exceed the maximum in 15/30 for CKA and 20/30 for 128-mode Procrustes.",
                                  "Earlier captions reversed the sign of positive excess and called 0.014 a strict upper bound on 0.01420667. H1 now describes subtraction in the observed-minus-null direction and reports the OLMo range.",
                                  "M6 and M8 use the same document-permutation design and count with different seeds. The per-cell table now includes the leading Procrustes null mean as well as its maximum and count.",
                                  "Roundoff in printed ranges matters at the boundary: the largest primary retained fraction is about 0.998153 and the largest random-bank alignment is about 0.999960."],
                        max_clipped_trace_fraction=max(x for vals in clipped.values() for x in vals.values())),
                audit_scope="Reproduction and accurate disclosure of the study as run, including SPEC_HANKEL section 9; frozen-protocol coverage is recorded independently below.",
                frozen_protocol_checks=FROZEN_COVERAGE,frozen_protocol_coverage_passed=all(c["passed"] for c in FROZEN_COVERAGE),
                binary16_vs_original_count_checks=BINARY16_COUNTS,binary16_vs_original_counts_passed=all(c["passed"] for c in BINARY16_COUNTS),
                precision_control_sha256=sha(SCR/"precision_counts.json"),threshold_count_diagnostics=null_diagnostics,protocol_departures=[dict(gate="G3",status="partial coverage",required="Approximately every twelfth eligible row (frozen section 4)",actual="Every twelfth eligible balanced row. 126/1512 balanced, 0/448 locality-only. At the same stride over the entire eligible design the count would be 164/1960.",affected="M4 is the only measure using the extra rows.",as_run_documentation="SPEC_HANKEL.md section 9")],
                method="25 full blocks, every response and both banks. Relative Frobenius tolerance 0.002 on binary16-derived Grams (frozen G4 scale, about twice the worst ordinary scalar-product roundoff from two 2^-11 perturbations). Endpoint tolerance 2e-7 for recorded fp32 Grams. M6 uses exactly 1000 seed-0 document permutations and 100 subsequent arbitrary row permutations. Coordinates aligned one sign per column. Numeric comparison uses 0.002 relative plus 1e-5 absolute, with exact integer/flag checks. All 3000 M6 exceedance counts are independently recomputed exactly from the original-precision stored Grams; every float16 count is also recorded, and every draw margin is checked against the projector perturbation bound. Display values checked against independently aggregated full-precision source numbers.",
                limitations=["M8 reproduces every published null summary and integer threshold count. The source JSON does not contain the individual draw scores. Every archived original-precision Gram is tied by SHA256 to the earlier all-block response-table audit; the additional fresh M8 response-table reconstruction covers one block.","No new model execution. Intact/replay, shift, permuted replay and pre-storage G4 decisions use run records; G2 saved oracle tensors compared independently allowing only bounded binary16 rounding in D.","Random-weight seed zero is in the source, not the manifests. Probe seed reproduced exactly. Manifest provenance does not independently identify a weight tensor, model runtime, tokenizer execution or donor activation.","Independent derivation of article facts and current generator predicates; a hash binds additional prose and presentation. Ledger estimates are not an external billing statement."])
    dest=PACK.parent/"audit_hankel"/"report.json"
    dest.parent.mkdir(exist_ok=True)
    write(dest,output)
    print(json.dumps(counts), "PASS" if output["passed"] else "FAIL", dest)
    return output["passed"]


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("step",choices=("numerics","report"))
    parser.add_argument("--analysis",type=Path,help="explicit analysis source to verify; default is the pack source_dir")
    parser.add_argument("--pack",type=Path,default=PACK)
    parser.add_argument("--scratch",type=Path,default=SCR,help="numerics cache; choose an empty directory for a fresh download")
    cfg=parser.parse_args()
    SCR=cfg.scratch
    if cfg.step=="numerics":
        if (SCR/"cache_index.json").exists():
            idx=read(SCR/"cache_index.json")
            if idx["fingerprint"]!=cache_fingerprint() or idx["files"]!=numerical_files():
                raise SystemExit("Numerics cache differs from its recorded source or files. Move the old cache aside before recomputing.")
        else:
            numerics()
            finish_cache()
        precision_numerics()
        m8_numerics()
        m8_sample()
    else:
        PACK=cfg.pack
        AN=cfg.analysis or Path(read(PACK/"meta.json")["source_dir"])
        sys.exit(0 if report() else 1)
