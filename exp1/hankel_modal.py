"""Modal runner for SPEC_HANKEL.md. `launch` is the only command that spends; it refuses beyond the caps.

  uv run ... modal deploy hankel_modal.py
  uv run ... python hankel_modal.py launch pilot            # spawns one L4 call per unit, records it in the ledger
  uv run ... python hankel_modal.py status
  modal volume get tm-exp1 hankel/pilot/<attempt> <fresh dir>/   # fetch
"""
from __future__ import annotations

import fcntl
import json
import sys
import time
import uuid
from contextlib import contextmanager
from pathlib import Path

import modal

HERE = Path(__file__).resolve().parent
APP, VOLUME, ROOT = 'tm-hankel', 'tm-exp1', Path('/vol')
GPU, CPU, GIB, STARTUP = 'L4', 4, 16, 120
RATE = 0.000222 + CPU * 0.0000131 + GIB * 0.00000222  # USD per second; L4 taken as $0.80/h (above the repo's recorded 0.000164, to reserve on the safe side; not a bill)
CAPS = dict(pilot=2.0, total=15.0)  # pilot cap raised from $1: the first attempt never started work but keeps its $0.95 reservation
# Full-stage limits per checkpoint, from the pilot receipts (20261129T2120..Z: 117 s, 293 s, 765 s for 704 rows x 64
# probes; the full stage is 1,984 rows x 128 probes = 5.6 times the replay work), with about 1.6x headroom.
TIMEOUT = dict(pilot=900, full_pythia=1500, full_mamba=4200, full_olmo=9600)
LEDGER = HERE / 'runs' / 'hankel_ledger.json'
PROBE = Path('/data/tm_acts/probe/probe.json')

image = (modal.Image.debian_slim(python_version='3.12')
         .pip_install('numpy==2.1.3', 'transformers==4.57.6', 'huggingface_hub==0.36.0', 'tokenizers==0.22.2',
                      'safetensors==0.6.2', 'torch==2.5.1')
         .env({'PYTHONPATH': '/opt/tm_exp1', 'TOKENIZERS_PARALLELISM': 'false', 'HF_HOME': '/vol/hf',
               'HF_HUB_DISABLE_IMPLICIT_TOKEN': '1', 'HF_HUB_DISABLE_TELEMETRY': '1', 'HF_HUB_DISABLE_XET': '1'})
         .add_local_file(str(HERE / 'hankel.py'), '/opt/tm_exp1/hankel.py')
         .add_local_file(str(HERE / 'hankel_modal.py'), '/opt/tm_exp1/hankel_modal.py'))
app = modal.App(APP, include_source=False)
volume = modal.Volume.from_name(VOLUME, create_if_missing=False)


def unit(stage, key, weights, documents, attempt, blocks=None):
    import numpy as np
    import torch
    import transformers
    import hankel
    assert torch.cuda.is_available()
    started = time.monotonic()
    meta = hankel.CHECKPOINTS[key]
    plan = hankel.design(stage)
    out = ROOT / 'hankel' / stage / attempt / f'{key}_{weights}'  # one directory per attempt: nothing is overwritten
    if out.exists():
        raise RuntimeError(f'{out} exists: this attempt already ran (a restarted call is not resumed)')
    out.mkdir(parents=True)
    docs = {int(d['id']): d for d in documents}
    hankel.check_tokens(meta, [dict(d, token_ids=d['token_ids'][:plan['length']]) for d in docs.values()],
                        cache_dir=str(ROOT / 'hf'))
    model = hankel.load(meta, weights, cache_dir=str(ROOT / 'hf'))
    cfg = model.config
    assert (cfg.num_hidden_layers, cfg.hidden_size) == meta['shape'], (cfg.num_hidden_layers, cfg.hidden_size)
    loaded = time.monotonic() - started

    def save(name, arrays):
        np.savez(out / f'{name}.npz', **arrays)

    def reload(name):
        return np.load(out / f'{name}.npz')
    manifest = hankel.run_unit(model, meta, {d: v['token_ids'] for d, v in docs.items()}, plan, save=save,
                               reload=reload, blocks=blocks, after_block=volume.commit)
    manifest.update(stage=stage, checkpoint=key, weights=weights, attempt=attempt, model_id=meta['id'],
                    revision=meta['revision'], plan=plan, tolerances=hankel.TOL, load_seconds=loaded,
                    gpu=torch.cuda.get_device_name(0), torch=torch.__version__, transformers=transformers.__version__)
    (out / 'manifest.json').write_text(json.dumps(manifest, indent=1))
    volume.commit()
    seconds = time.monotonic() - started  # through the last commit; container start is allowed for separately
    receipt = dict(passed=manifest['passed'], seconds=seconds, estimated_usd=(seconds + STARTUP) * RATE,
                   checkpoint=key, weights=weights, attempt=attempt,
                   longest_row_seconds={b: v['longest_row_seconds'] for b, v in manifest['blocks'].items()},
                   replay_seconds={b: v['replay_seconds'] for b, v in manifest['blocks'].items()},
                   cuda_peak_bytes=max(v['cuda_peak_bytes'] for v in manifest['blocks'].values()))
    (out / 'receipt.json').write_text(json.dumps(receipt))
    volume.commit()
    return receipt


_hw = dict(image=image, gpu=GPU, cpu=(CPU, CPU), memory=(GIB * 1024, GIB * 1024), startup_timeout=STARTUP,
           volumes={str(ROOT): volume}, retries=0, max_containers=6)


@app.function(timeout=TIMEOUT['pilot'], **_hw)
def unit_pilot(*args, **kwargs):
    return unit(*args, **kwargs)


@app.function(timeout=TIMEOUT['full_pythia'], **_hw)
def unit_full_pythia(*args, **kwargs):
    return unit(*args, **kwargs)


@app.function(timeout=TIMEOUT['full_mamba'], **_hw)
def unit_full_mamba(*args, **kwargs):
    return unit(*args, **kwargs)


@app.function(timeout=TIMEOUT['full_olmo'], **_hw)
def unit_full_olmo(*args, **kwargs):
    return unit(*args, **kwargs)


@contextmanager
def locked_ledger():
    """One writer at a time on this machine; the ledger lives in the repo (exp1/runs) and is the only record of
    reservations, so a launch from a checkout without it is refused unless the ledger is explicitly started."""
    LEDGER.parent.mkdir(exist_ok=True)
    with open(LEDGER.with_suffix('.lock'), 'w') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if not LEDGER.exists():
            raise SystemExit(f'refusing: {LEDGER} is missing; reservations cannot be accounted for')
        led = json.loads(LEDGER.read_text())
        yield led
        tmp = LEDGER.with_suffix('.tmp')
        tmp.write_text(json.dumps(led, indent=1))
        tmp.replace(LEDGER)


def held(c):
    """What a call holds against the caps: its estimate once a receipt is in, otherwise its whole reservation."""
    return c['result']['estimated_usd'] if 'result' in c else c['reserved_usd']


def launch(stage, only=None, retry=False):
    sys.path.insert(0, str(HERE))
    import hankel
    plan = hankel.design(stage)
    need = sorted({d for d, _ in plan['rows']} | {d for d, _ in plan['probes']})
    pool = {c['id']: c for c in json.loads(PROBE.read_text())['contexts'] if c['kind'] == 'pool'}
    documents = [dict(id=d, token_ids=pool[d]['token_ids'], text=pool[d]['text']) for d in need]
    units = [f'{k}_{w}' for k in hankel.CHECKPOINTS for w in hankel.STAGES[stage]['weights']
             if only is None or f'{k}_{w}' in only]
    for name in units:
        key = stage if stage == 'pilot' else f"{stage}_{name.split('_')[0]}"
        fn = modal.Function.from_name(APP, f'unit_{key}')
        each = (TIMEOUT[key] + STARTUP) * RATE
        attempt = time.strftime('%Y%m%dT%H%M%SZ', time.gmtime())
        with locked_ledger() as led:  # reserve durably, then spawn; an uncertain spawn keeps its reservation
            # a unit is launched once; an attempt whose outcome is an error or unknown is only repeated on request
            live = [c for c in led['calls'] if c['stage'] == stage and c['unit'] == name and c.get('result', {}).get('passed')]
            live += [c for c in led['calls'] if c['stage'] == stage and c['unit'] == name and 'result' not in c
                     and not (retry and 'error' in c)]
            if live:
                print('skipping', name, ': already launched or done', live[-1].get('call_id'))
                continue
            if stage == 'full':
                ok = {c['unit'].split('_')[0] for c in led['calls']
                      if c['stage'] == 'pilot' and c.get('result', {}).get('passed')}
                if name.split('_')[0] not in ok:
                    raise SystemExit(f'refusing: no passing pilot receipt for {name}')
            if stage == 'pilot' and sum(held(c) for c in led['calls'] if c['stage'] == 'pilot') + each > CAPS['pilot']:
                raise SystemExit(f"refusing {name}: pilot reservations would exceed ${CAPS['pilot']}")
            if sum(held(c) for c in led['calls']) + each > CAPS['total']:
                raise SystemExit(f"refusing {name}: total reservations would exceed ${CAPS['total']}")
            rid = uuid.uuid4().hex
            entry = dict(id=rid, stage=stage, unit=name, attempt=f'{attempt}-{rid[:6]}', reserved_usd=each, call_id=None,
                         launched=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()))
            led['calls'].append(entry)
        call = fn.spawn(stage, *name.split('_'), documents, entry['attempt'])
        with locked_ledger() as led:
            next(c for c in led['calls'] if c.get('id') == rid)['call_id'] = call.object_id
        print('spawned', name, call.object_id, f'reserved ${each:.2f}')


def status():
    with locked_ledger() as led:
        for c in led['calls']:
            if 'result' in c or 'error' in c or not c['call_id']:
                continue
            try:
                c['result'] = modal.FunctionCall.from_id(c['call_id']).get(timeout=0)
            except TimeoutError:
                pass
            except Exception as e:  # recorded; the call keeps its whole reservation and is never relaunched unasked
                c['error' if isinstance(e, (modal.exception.FunctionTimeoutError, modal.exception.RemoteError,
                                            modal.exception.ExecutionError)) else 'last_status_problem'] = \
                    f'{type(e).__name__}: {e}'[:2000]
        for c in led['calls']:
            r = c.get('result')
            print(c['stage'], c['unit'], c['attempt'],
                  (f"passed={r['passed']} {r['seconds']:.0f}s ${r['estimated_usd']:.2f}" if r else c.get('error') or 'running'),
                  c.get('last_status_problem', ''))
        print(f'held against the caps: ${sum(held(c) for c in led["calls"]):.2f} of ${CAPS["total"]}')


if __name__ == '__main__':
    cmd = sys.argv[1] if len(sys.argv) > 1 else ''
    if cmd == 'launch':
        args = [a for a in sys.argv[3:] if a != '--retry']
        launch(sys.argv[2], set(args) or None, retry='--retry' in sys.argv)
    elif cmd == 'status':
        status()
    else:
        raise SystemExit(__doc__)
