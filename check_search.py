"""Exercise both search loops with dummy scores in a temporary directory."""
import contextlib
import copy
import csv
import io
import os
from pathlib import Path
import tempfile


def check():
    with tempfile.TemporaryDirectory() as output:
        os.environ['RESULTS_BASE_DIR'] = output
        import main_sl_medmnist_val as launcher
        import EA_medmnist_val as daop
        import EA_medmnist_val_RandomSearch as rs

        for engine in (daop, rs):
            calls = []

            def evaluate(individual, config):
                calls.append(config['generation'])
                return 0.5, 0.5, dict(val_auc=0.6, test_acc=0.4, test_auc=0.7)

            config = copy.deepcopy(launcher.config_base.config)
            launcher.reset_config(config)
            directory = Path(output) / engine.__name__
            config.update(random_search=engine is rs, stop_gen=2,
                          individual_evaluation_func=evaluate, output_csv_folder=str(directory))
            with contextlib.redirect_stdout(io.StringIO()):
                engine.ea(config)
            if calls != [1] * 5 + [2] * 5:
                raise RuntimeError(f'Unexpected evaluations: {calls}')
            path = next(p for p in directory.glob('*.csv') if not p.name.endswith('_backup.csv'))
            with path.open() as stream:
                rows = list(csv.DictReader(stream, delimiter=';'))
            if [r['generation'] for r in rows] != ['1', '2']:
                raise RuntimeError('Unexpected CSV generations')
            print(engine.__name__, 'OK: 10 dummy evaluations and 2 CSV rows')


if __name__ == '__main__':
    check()
