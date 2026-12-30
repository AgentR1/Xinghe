"""Extract only aggregate metrics from the private veRL archive. Write JSON to stdout."""
from pathlib import Path
import hashlib
import json
import math
import re
import sys

from tokenizers import Tokenizer

ROOT = Path(sys.argv[1])
tokenizer_file = Path(sys.argv[2])
tokenizer = Tokenizer.from_file(str(tokenizer_file))
tokenizer_sha = hashlib.sha256(tokenizer_file.read_bytes()).hexdigest()
LOGS = ROOT / 'logs'
SKE = 'sciknoweval-paper-'
WORLD = 'scienceworld-easy-full-grpo-20261013'
RUNS = {
    'grpo': [(SKE+'grpo-perf-20260921-130920', 1, 101),
             (SKE+'grpo-continue-2epoch-20260925', 102, 303)],
    'ppo': [(SKE+'ppo-perf-20260922-150103', 1, 101)],
    'cge-grpo': [('sciknoweval-grpo-efficiency-ramp-200-from101-20261005', 0, 200)],
    # Resume is authoritative for updates after the last complete checkpoint.
    'scienceworld': [(WORLD, 0, 100), (WORLD+'-resume100-20261014', 101, 449)],
    'joint': [(f'base-mixed-budget-{end}-20261028', start, end)
              for start, end in [(0, 200), (201, 400), (401, 509)]],
}
TRAIN = {'train_score': 'critic/score/mean', 'response_length': 'response_length/mean'}
QA = {'ske_reward': 'val-aux/sciknoweval/choice/reward/mean@16'}
SW = {f'world_{k}': f'val-aux/scienceworld/interactive/scienceworld_{k}/mean@1'
      for k in ['success', 'score', 'steps', 'invalid_actions', 'assistant_tokens']}
JOINT = dict(SW, ske_accuracy='val-aux/sciknoweval/ske_correctness/mean@1')
STEP = re.compile(r'\bstep:(\d+) - ')
FIELD = re.compile(r'(\S+):(?:np\.\w+\()?([-+0-9.eE]+)\)?(?=\s|$)')
sources = []


def read(path, run, span=None):
    data = path.read_bytes()
    item = dict(file=path.relative_to(ROOT).as_posix(), run=run,
                sha256=hashlib.sha256(data).hexdigest())
    if span:
        item['steps_inclusive'] = span
    sources.append(item)
    return data.decode(errors='replace')


def select(fields, keys):
    values = {name: float(fields[key]) for name, key in keys.items()}
    if not all(math.isfinite(v) for v in values.values()):
        raise ValueError('Non-finite metric')
    return values


def extract(run, files):
    validation = {'joint': JOINT, 'scienceworld': SW}.get(run, QA)
    interval = 10 if validation is QA else 25
    last = files[-1][2]
    rows = []
    for name, lo, hi in files:
        expected = lo
        for line in read(LOGS / (name+'.log'), run, [lo, hi]).splitlines():
            m = STEP.search(line)
            if not m:
                continue
            step = int(m[1])
            if not lo <= step <= hi:
                continue
            if step != expected:
                raise ValueError((name, step, expected))
            fields = dict(FIELD.findall(line))
            row = {'step': step}
            if step:
                row.update(select(fields, TRAIN))
            monitored = step % interval == 0 or step == last or (run == 'grpo' and step == 101)
            if monitored != any(key in fields for key in validation.values()):
                raise ValueError((name, step, 'unexpected monitor schedule'))
            if monitored:
                row.update(select(fields, validation))
            rows.append(row)
            expected += 1
        if expected != hi + 1:
            raise ValueError((name, 'incomplete'))
    return rows


runs = {name: extract(name, files) for name, files in RUNS.items()}
world_eval = []
for suffix, model, split, count in [('baseline-full-test', 'SFT 20', 'test', 1819),
                                    ('best-full-dev', 'GRPO 425', 'dev', 1796),
                                    ('best-full-test', 'GRPO 425', 'test', 1819)]:
    log = read(LOGS / f'{WORLD}-{suffix}.log', suffix)
    if f'val dataset size: {count}' not in log:
        raise ValueError(suffix)
    line, = [line for line in log.splitlines() if STEP.search(line) and SW['world_success'] in line]
    world_eval.append(dict(model=model, split=split, episodes=count, **select(dict(FIELD.findall(line)), SW)))

qa_eval = {}
for algo in ['grpo', 'ppo']:
    run = algo+'101'
    path = ROOT / 'eval/runs' / f'{algo}-step101-sciknoweval-paper-20260924' / 'summary.json'
    data = json.loads(read(path, run))
    qa_eval[run] = {key: data[key] for key in ['accuracy', 'majority_vote_accuracy', 'format_failures',
                                                'total_generations', 'counts', 'data_sha256', 'generation']}
    digest = hashlib.sha256()
    lengths = []
    with path.with_name('samples.jsonl').open('rb') as fp:
        for line in fp:
            digest.update(line)
            answers = json.loads(line)['responses']
            lengths.extend(len(t.ids) for t in tokenizer.encode_batch(answers, add_special_tokens=False))
    if len(lengths) != data['total_generations']:
        raise ValueError(run)
    qa_eval[run].update(samples_sha256=digest.hexdigest(), tokenizer_sha256=tokenizer_sha,
                        text_tokens_mean=sum(lengths)/len(lengths))
print(json.dumps(dict(runs=runs, world_eval=world_eval, qa_eval=qa_eval, sources=sources), allow_nan=False))
