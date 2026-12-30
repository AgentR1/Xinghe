"""Import sanitized veRL aggregates, or rebuild evaluation tables from public snapshots."""
import csv
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / 'experiments/rl'


def write_table(name, rows):
    keys = list(dict.fromkeys(key for row in rows for key in row))
    with (OUT / f'{name}.csv').open('w', newline='', encoding='utf-8') as fp:
        writer = csv.DictWriter(fp, keys, lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)


def snapshot(name):
    return json.loads((ROOT / f'data/{name}.json').read_text())


def build():
    OUT.mkdir(parents=True, exist_ok=True)
    manifest = OUT / 'sources.json'
    if len(sys.argv) > 1:
        archive = json.loads(Path(sys.argv[1]).read_text())
        for run, series in archive.pop('runs').items():
            write_table(run, series)
        manifest.write_text(json.dumps(archive, indent=2) + '\n')
    else:
        archive = json.loads(manifest.read_text())

    study = snapshot('training-experiments')
    protocol = study['efficiency']['protocol']
    profiles = study['efficiency']['profiles']
    for run, row in archive['qa_eval'].items():
        key = 'sciknoweval_l3_mcq_holdout'
        if (row['tokenizer_sha256'] != study['efficiency']['tokenizer_sha256']
                or row['data_sha256'][key] != protocol['dataset_sha256']
                or row['counts'][key] != protocol['questions']
                or row['total_generations'] != protocol['total_generations']
                or row['generation']['num_rollouts'] != protocol['samples_per_question']
                or any(row['generation'][k] != protocol[k] for k in
                       ['temperature', 'top_p', 'max_tokens', 'max_model_len', 'thinking'])):
            raise ValueError(f'{run} uses a different protocol')
        profiles[run] = dict(row, format_failure_rate=row['format_failures']/row['total_generations'])
    metrics = ['accuracy', 'majority_vote_accuracy', 'format_failure_rate', 'text_tokens_mean']
    write_table('sciknoweval-holdout', [
        dict(model=name, **{k: profiles[key].get(k) for k in metrics})
        for key, name in [('base', 'Qwen3.5-4B'), ('ppo101', 'PPO 101'), ('grpo101', 'GRPO 101'),
                          ('grpo303', 'GRPO 303'), ('eff100', 'CGE-GRPO 100'), ('eff200', 'CGE-GRPO 200')]
    ])
    write_table('scienceworld-evaluation', archive['world_eval'])
    columns = ['id', 'label', 'ske_accuracy', 'world_success', 'world_raw_score', 'ske_text_tokens_mean']
    write_table('development', [{key: row.get(key) for key in columns} for row in study['fusion']['rows']])
    final, = [m for m in snapshot('evaluation')['models'] if m['name'] == 'Xinghe-X1-4B']
    ske, world = final['sciknoweval'], final['scienceworld']
    write_table('release-test', [dict(model=final['name'], revision=final['revision'],
        ske_correct=ske['correct'], ske_questions=ske['count'], ske_accuracy=ske['accuracy'],
        world_successes=world['successes'], world_episodes=world['count'],
        world_success=world['success_rate'], world_raw_score=world['mean_score_raw'])])


if __name__ == '__main__':
    build()
