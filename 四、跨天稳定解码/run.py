"""四种跨天解码方法的训练与最终评估。"""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
METHODS = ['CycleGAN', 'NoMAD', 'PDA', 'FDA']


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=['train', 'evaluate'])
    parser.add_argument('--method', choices=METHODS + ['all'], default='all')
    parser.add_argument('--config', type=Path, default=ROOT / 'configs/experiment.json')
    parser.add_argument('--subsets', help='适配子集种子，以逗号分隔；默认读取配置')
    parser.add_argument('--checkpoints', type=Path, help='评估已训练实验的目录，默认与--output相同')
    parser.add_argument('--output', type=Path, help='实验目录，默认outputs/experiment')
    parser.add_argument('--smoke', action='store_true', help='在真实数据上各训练2步，默认写入outputs/smoke')
    args = parser.parse_args()
    os.environ['BCI_CONFIG_PATH'] = str(args.config.resolve())
    settings = json.loads(args.config.read_text(encoding='utf-8'))
    output = (args.output or ROOT / 'outputs' / ('smoke' if args.smoke else 'experiment')).resolve()
    checkpoints = (args.checkpoints or output).resolve()
    methods = METHODS if args.method == 'all' else [args.method]
    defaults = settings['subset_seeds']
    if args.action == 'evaluate' and args.subsets is None:
        summary = json.loads((checkpoints / methods[0] / 'summary.json').read_text(encoding='utf-8'))
        defaults = [record['subset_seed'] for record in summary['records']]
    seeds = list(map(int, args.subsets.split(','))) if args.subsets is not None else defaults
    output.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ, OMP_NUM_THREADS='2', OPENBLAS_NUM_THREADS='2', MKL_NUM_THREADS='2',
               MPLBACKEND='Agg', MPLCONFIGDIR=str(output / '.mplconfig'))
    for method in methods:
        command = [sys.executable, '-u', '-B', '-I', str(ROOT / '_worker.py'), args.action,
                   '--method', method, '--subsets', ','.join(map(str, seeds)),
                   '--checkpoints', str(checkpoints), '--output', str(output)]
        if args.smoke:
            command.append('--smoke')
        subprocess.run(command, env=env, check=True)
    if args.method == 'all':
        from results import save_comparison
        save_comparison(output)


if __name__ == '__main__':
    main()
