"""固定更新次数，训练结束后仅计算一次测试成绩并保存最终权重。"""
import os
from pathlib import Path
import sys
import time
import torch
import common as c

def bootstrap(method):
    project = Path(__file__).resolve().parent / method
    os.chdir(project)
    for path in (project / 'lfads', project):
        if path.is_dir():
            sys.path.insert(0, str(path))
    c.seed_all()
    print(f'使用设备: {c.DEVICE}', flush=True)
    return c.DEVICE

class Tracker:
    def __init__(self, directory, config, predict, snapshot):
        config = dict(source_date=c.SOURCE, target_date=c.TARGET, training_seed=c.SEED,
            experiment=c.SETTINGS, **config)
        self.directory, self.config, self.predict, self.snapshot = directory, config, predict, snapshot
        self.start = time.monotonic()
        directory.mkdir(parents=True, exist_ok=True)
        c.write_json(directory / 'config.json', config)

    def finish(self, step, **extra):
        prediction = self.predict()
        score = c.save_predictions(self.directory / 'final_predictions.npz', prediction, step)
        state = dict(**self.snapshot(), config=self.config, step=int(step), r2=score)
        torch.save(state, self.directory / 'final_model.pth')
        result = dict(**self.config, final_r2=score, fixed_endpoint=state['step'],
            seconds=time.monotonic()-self.start, **extra)
        c.write_json(self.directory / 'result.json', result)
        print('FINAL', self.config['method'], score, flush=True)
        return result
