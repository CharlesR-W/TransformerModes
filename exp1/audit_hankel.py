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
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, allow_nan=False, default=lambda v: v.item(), separators=(",", ":")))
    tmp.replace(path)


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


def compare_charts(charts,want):
    numeric_payload={"values","y","x","z","marks","hollow","refline","extra","cells","xticklabels","categories","series","rows","panels"}
    def walk(path,actual,expected):
        if isinstance(expected,dict):
            # Reject any unverified data series in an otherwise familiar chart.
            check("charts",path+"/fields",isinstance(actual,dict) and set(expected)<=set(actual) and not ((set(actual)&numeric_payload)-set(expected)))
            for k,v in expected.items():
                if k in actual:
                    walk(path+"/"+k,actual[k],v)
        elif isinstance(expected,list) and expected and isinstance(expected[0],(list,dict)):
            check("charts",path+"/count",len(actual)==len(expected))
            for i,(a,b) in enumerate(zip(actual,expected)):
                walk(path+"/"+str(i),a,b)
        else:
            match("charts",path,actual,expected,rtol=0,atol=2e-12)
    check("charts","expected figures",set(charts)==set(want))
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
        with tempfile.TemporaryDirectory(dir=SCR) as temp:
            path=Path(temp)
            write(path/"facts.json",{k:dict(value=v,text=format_fact(k,v),source="independent reconstruction") for k,v in facts.items()})
            write(path/"charts.json",charts)
            gen_h1.run_hankel(path,path)
    except (ValueError,KeyError,TypeError) as e:
        check("facts","sentence checks completed",False,error=str(e))
    finally:
        gen_h1.claim=original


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
    srcpaths={"results.json":AN/"results.json","embeddings.npz":AN/"embeddings.npz","probe.json":PROBE,
              **{u+".npz":AN/(u+".npz") for u in UNITS}}
    sources={k:sha(v) for k,v in srcpaths.items()}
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
    check("facts","full fact key list",set(facts)==set(own),missing=sorted(set(own)-set(facts)),extra=sorted(set(facts)-set(own)))
    for k in sorted(facts.keys()&own.keys()):
        fact=facts[k]
        match("facts",k+"/independent",fact["value"],own[k])
        match("facts",k+"/published precision",fact["value"],exact[k],rtol=1e-12,atol=1e-13)
        expected=format_fact(k,exact[k])
        check("facts",k+"/display",fact["text"]==expected and bool(fact["source"]),**({} if fact["text"]==expected else {"expected":expected,"actual":fact["text"]}))
    charts=read(PACK/"charts.json")
    # The exact product uses source values checked above against D. This second path
    # distinguishes a packing error from unavoidable binary16 display rounding.
    chart_expect=chart_data(published,results["cross"])
    extra_charts(chart_expect,published,results["cross"])
    compare_charts(charts,chart_expect)
    owncharts=chart_data(measurements,owncross)
    extra_charts(owncharts,measurements,owncross)
    numeric_chart_points(charts,owncharts,"figures")
    sentence_checks(own,charts)
    for page in PAGES:
        if not page.endswith(".html"):
            continue
        manuscript=(site/page).read_text()
        cited=set(re.findall(r"\{\{fact:x\.hk\.([^}]+)\}\}",manuscript))
        figs=set(re.findall(r'h1-layer-states\.json#([A-Za-z0-9_]+)',manuscript))
        check("facts",page+"/fact references",cited<=set(facts),missing=sorted(cited-set(facts)))
        check("charts",page+"/figure references",figs<=set(charts),missing=sorted(figs-set(charts)))
    check("inputs","pack and page files stable throughout report",inv=={f"{PACK.name}/{p.relative_to(PACK)}":sha(p) for p in PACK.rglob("*") if p.is_file()} and
          page_hashes=={k:sha(site/k) for k in PAGES} and sources=={k:sha(v) for k,v in srcpaths.items()})
    counts={g:{"checks":sum(c["group"]==g for c in CHECKS),"failed":sum(c["group"]==g and not c["passed"] for c in CHECKS)} for g in ("inputs","measures","embeddings","rows_tokens","charts","facts")}
    output=dict(passed=all(c["passed"] for c in CHECKS),checks=CHECKS,counts=counts,
                auditor="GPT-6.2 Astra independent numpy implementation",frozen_protocol_sha256=FROZEN_SPEC_SHA256,script_sha256=sha(Path(__file__)),cache_index_sha256=sha(SCR/"cache_index.json"),
                sources=sources,presentation_sha256=digest(page_hashes),presentation_files=page_hashes,pack_meta_sha256=inv[PACK.name+"/meta.json"],
                excluded_units=excluded,ledger_sha256=ledger_hash,inventory=dict(algorithm="sha256",files=inv,digest=digest(inv,True)),
                audit_scope="Reproduction and accurate disclosure of the study as run, including SPEC_HANKEL section 9; frozen-protocol coverage is recorded independently below.",
                frozen_protocol_checks=FROZEN_COVERAGE,frozen_protocol_coverage_passed=all(c["passed"] for c in FROZEN_COVERAGE),
                binary16_vs_original_count_checks=BINARY16_COUNTS,binary16_vs_original_counts_passed=all(c["passed"] for c in BINARY16_COUNTS),
                precision_control_sha256=sha(SCR/"precision_counts.json"),threshold_count_diagnostics=null_diagnostics,protocol_departures=[dict(gate="G3",status="partial coverage",required="Approximately every twelfth eligible row (frozen section 4)",actual="Every twelfth eligible balanced row. 126/1512 balanced, 0/448 locality-only. At the same stride over the entire eligible design the count would be 164/1960.",affected="M4 is the only measure using the extra rows.",as_run_documentation="SPEC_HANKEL.md section 9")],
                method="25 full blocks, every response and both banks. Relative Frobenius tolerance 0.002 on binary16-derived Grams (frozen G4 scale, about twice the worst ordinary scalar-product roundoff from two 2^-11 perturbations). Endpoint tolerance 2e-7 for recorded fp32 Grams. M6 uses exactly 1000 seed-0 document permutations and 100 subsequent arbitrary row permutations. Coordinates aligned one sign per column. Numeric comparison uses 0.002 relative plus 1e-5 absolute, with exact integer/flag checks. All 3000 M6 exceedance counts are independently recomputed exactly from the original-precision stored Grams; every float16 count is also recorded, and every draw margin is checked against the projector perturbation bound. Display values checked against independently aggregated full-precision source numbers.",
                limitations=["No new model execution. Intact/replay, shift, permuted replay and pre-storage G4 decisions use run records; G2 saved oracle tensors compared independently allowing only bounded binary16 rounding in D.","Random-weight seed zero is in the source, not the manifests. Probe seed reproduced exactly. Manifest provenance does not independently identify a weight tensor, model runtime, tokenizer execution or donor activation.","Independent derivation of article facts and current generator predicates; a hash binds additional prose and presentation. Ledger estimates are not an external billing statement."])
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
    else:
        PACK=cfg.pack
        AN=cfg.analysis or Path(read(PACK/"meta.json")["source_dir"])
        sys.exit(0 if report() else 1)
