"""분석 2: 최종 시험(2025-01~2026-11). 한 번만 실행한다.

  python src/m2_final.py freeze   규칙·코드·입력 자료의 지문을 남긴다
  python src/m2_final.py          지문이 그대로이고 결과가 아직 없을 때만 실행한다
  python src/m2_final.py verify   저장된 결과가 다시 나오는지만 확인한다. 결과 파일은 바꾸지 않는다

최종 시험은 2026-12-26에 마쳤다. 그 뒤 읽기 쉽게 코드를 정리했으므로 지금 코드의 지문은
results/final_lock.json과 다르다. 시험 당시의 기록이라 지문을 새로 만들지 않았고,
verify로 입력 자료가 당시와 같고 결과도 같다는 것을 확인한다.
"""
import datetime
import hashlib
import json
import sys

import numpy as np
import pandas as pd

from backtest import boot_sharpe_diff
from common import Data
from config import RES, ROOT, TEST, VALID, WORK
from experiment import EQUAL_NAME, FACTOR_NAME, MARKET_NAME, MODELS, Experiment, show
from ml import walk_forward
from storage import load_json, save_csv, save_json

LOCK_FILE, DECISION_FILE, SUMMARY_FILE = 'final_lock.json', 'final_decision.json', 'final_summary.csv'
ML_TEST_YEARS = [2025, 2026]
TOLERANCE = 1e-9

CODE_FILES = [ROOT / 'src' / name for name in (
    'config.py', 'backtest.py', 'common.py', 'experiment.py', 'ml.py',
    's1_panel.py', 's2_candidates.py', 's3_factors.py', 'm2_final.py')]
INPUT_FILES = [WORK / 'factors.parquet', WORK / 'tret.parquet', WORK / 'vol.parquet', RES / 'valid_decision.json']


def fingerprint(paths):
    return {path.name: hashlib.sha256(path.read_bytes()).hexdigest() for path in paths}


def run_test():
    data = Data(*TEST)
    experiment = Experiment(data)
    experiment.add_factor_comparison()
    predictions, trials = walk_forward(Data(VALID[0], TEST[1]), ML_TEST_YEARS)
    for name, column in MODELS.items():
        experiment.add(name, data.top(column, predictions))
    return experiment, trials


def judge(experiment):
    """기획안에 미리 정한 채택 기준을 적용한다."""
    summary, monthly = experiment.summary(), experiment.monthly
    valid = load_json('valid_decision.json')

    beats = experiment.beats_benchmarks(FACTOR_NAME)
    small_drawdown = bool(summary.최대낙폭[FACTOR_NAME] >= summary.최대낙폭[MARKET_NAME])
    factor = dict(검증=valid['팩터검증통과'], 최종샤프=beats, 최종낙폭=small_drawdown,
                  채택=valid['팩터검증통과'] and beats and small_drawdown)

    models = {}
    for name in MODELS:
        better = bool(summary.샤프[name] > summary.샤프[FACTOR_NAME])
        models[name] = dict(검증=valid['ML'][name], 최종=better, 채택=valid['ML'][name] and better)

    pairs = [(FACTOR_NAME, MARKET_NAME), (FACTOR_NAME, EQUAL_NAME)] + [(name, FACTOR_NAME) for name in MODELS]
    intervals = {f'{a} - {b}': boot_sharpe_diff(monthly[a], monthly[b], experiment.data.risk_free) for a, b in pairs}
    return dict(팩터=factor, ML=models, 신뢰구간=intervals)


def freeze():
    if (RES / DECISION_FILE).exists():
        sys.exit('이미 최종 시험을 마쳤습니다. 지문을 새로 만들지 않습니다.')
    now = datetime.datetime.now().isoformat(timespec='seconds')
    save_json(dict(시각=now, 지문=fingerprint(CODE_FILES + INPUT_FILES)), LOCK_FILE)
    print('규칙을 고정했습니다.')


def final_test():
    if (RES / DECISION_FILE).exists():
        sys.exit('최종 시험은 이미 한 번 실행했습니다.')
    if not (RES / LOCK_FILE).exists() or load_json(LOCK_FILE)['지문'] != fingerprint(CODE_FILES + INPUT_FILES):
        sys.exit('고정된 규칙과 다릅니다. 실행하지 않습니다.')
    experiment, trials = run_test()
    decision = judge(experiment)
    experiment.save('final')
    save_csv(trials, 'final_ml_trials.csv', index=False)
    save_json(decision, DECISION_FILE)
    show(experiment.summary())
    print(json.dumps(decision, ensure_ascii=False, indent=1))


def verify():
    locked = load_json(LOCK_FILE)['지문']
    changed = [name for name, value in fingerprint(INPUT_FILES).items() if locked[name] != value]
    if changed:
        sys.exit(f'입력 자료가 최종 시험 때와 다릅니다: {changed}')

    experiment, _ = run_test()
    saved = pd.read_csv(RES / SUMMARY_FILE, index_col=0)
    difference = np.nanmax(np.abs(saved - experiment.summary().astype(float)).values)
    same_decision = json.loads(json.dumps(judge(experiment))) == load_json(DECISION_FILE)
    print(f'입력 자료 동일, 성과 지표의 최대 차이 {difference:.1e}, 판정과 신뢰구간 동일 {same_decision}')
    if not (difference < TOLERANCE and same_decision):
        sys.exit('저장된 최종 시험 결과와 다릅니다.')


if __name__ == '__main__':
    commands = {(): final_test, ('freeze',): freeze, ('verify',): verify}
    command = commands.get(tuple(sys.argv[1:]))
    if command is None:
        sys.exit(__doc__)
    command()
