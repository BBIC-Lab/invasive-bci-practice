"""运行单个方法的训练或最终评估。"""
import argparse
from pathlib import Path
import sys

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
import numpy as np
import torch
import common as c
from training import bootstrap


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('action', choices=['train', 'evaluate'])
    parser.add_argument('--method', required=True, choices=['CycleGAN', 'PDA', 'NoMAD', 'FDA'])
    parser.add_argument('--subsets', required=True)
    parser.add_argument('--checkpoints', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--smoke', action='store_true')
    args = parser.parse_args()
    seeds = list(map(int, args.subsets.split(',')))
    directory = args.output / args.method
    device = bootstrap('Cycle-GAN' if args.method == 'CycleGAN' else args.method)
    import pipeline

    sources = args.output / 'sources'
    if args.action == 'train':
        source_directory = sources / args.method
        source_directory.mkdir(parents=True, exist_ok=True)
        c.write_json(source_directory / 'config.json', dict(experiment=c.SETTINGS, smoke=args.smoke))
        kwargs = {'subset_seeds': seeds} if args.method == 'PDA' else {}
        pipeline.prepare_source(source_directory, args.smoke, **kwargs)

    records = []
    for seed in seeds:
        output = directory / f'subset_{seed}'
        output.mkdir(parents=True, exist_ok=True)
        c.seed_all()
        if args.action == 'train':
            result = pipeline.train(seed, output, sources, args.smoke)
            score, step = result['final_r2'], result['fixed_endpoint']
            config = result
            path = output / 'final_model.pth'
        else:
            path = args.checkpoints / args.method / f'subset_{seed}/final_model.pth'
            saved = torch.load(path, map_location=device, weights_only=False)
            config = saved['config']
            c.configure(config['experiment'])
            c.seed_all()
            prediction = pipeline.evaluate(saved)
            step = saved['step']
            score = c.save_predictions(output / 'final_predictions.npz', prediction, step)
            c.write_json(output / 'result.json', dict(**config, final_r2=score, fixed_endpoint=step))
            print('FINAL', args.method, score, flush=True)
        records.append(dict(method=args.method, subset_seed=seed, r2=score,
            checkpoint_step=step, smoke=config['smoke'], checkpoint=str(path)))
    c.write_json(directory / 'summary.json', dict(
        method=args.method, records=records, experiment=c.SETTINGS,
        mean=float(np.mean([r['r2'] for r in records])),
        std=float(np.std([r['r2'] for r in records], ddof=1)) if len(records) > 1 else None))


if __name__ == '__main__':
    main()
