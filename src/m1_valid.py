"""분석 1: 검증 구간만 사용한다. 비교 기준 → 단순 팩터 → 릿지·LightGBM.

최종 시험 구간의 수익률은 읽지 않는다.
"""
import json

import pandas as pd

from backtest import boot_sharpe_diff, stats
from common import Data
from config import FACTORS, ML_MARGIN, ML_VALID_YEARS, VALID
from experiment import EQUAL_NAME, FACTOR_NAME, MARKET_NAME, MODELS, Experiment, show
from ml import monthly_ic, walk_forward
from storage import save_csv, save_json

ML_FIRST_MONTH = f'{ML_VALID_YEARS[0]}-01'


def ic_summary(history):
    """팩터와 다음 달 수익률의 순위상관(IC)."""
    ic = pd.DataFrame({factor: monthly_ic(history, factor, 'fwd') for factor in FACTORS + ['score']})
    return pd.DataFrame({
        '평균IC': ic.mean(),
        't값': ic.mean() / ic.std() * len(ic) ** .5,
        '양수비율': (ic > 0).mean(),
    })


def compare_models(data, experiment, predictions):
    """단순 합산과 머신러닝을 같은 24개월로 비교한다. 결과: 성과 지표, 월 수익률."""
    table, monthly_returns = {}, {}
    strategies = {FACTOR_NAME: ('score', data.factors),
                  **{name: (column, predictions) for name, column in MODELS.items()}}
    for name, (column, source) in strategies.items():
        targets = {trade_day: codes for trade_day, codes in data.top(column, source).items()
                   if trade_day >= ML_FIRST_MONTH.replace('-', '')}
        monthly, nav, log = data.run(targets)
        table[name] = stats(monthly, data.risk_free, nav, log)
        monthly_returns[name] = monthly
    for name in (MARKET_NAME, EQUAL_NAME):
        monthly = experiment.monthly[name]
        table[name] = stats(monthly[monthly.index >= ML_FIRST_MONTH], data.risk_free)
    return pd.DataFrame(table).T, monthly_returns


def main():
    data = Data(*VALID)
    experiment = Experiment(data)
    experiment.add_factor_comparison()
    experiment.add(f'{FACTOR_NAME} (비용 전)', data.top(), costs=False)

    history = data.with_next_return()
    ic_table = ic_summary(history)

    predictions, trials = walk_forward(data, ML_VALID_YEARS)
    ml_table, ml_monthly = compare_models(data, experiment, predictions)
    predicted = predictions.merge(history[['basDt', 'code', 'fwd']], on=['basDt', 'code'])
    ml_ic = {column: float(monthly_ic(predicted, column, 'fwd').mean()) for column in MODELS.values()}

    intervals = {}
    for benchmark in (MARKET_NAME, EQUAL_NAME):
        intervals[f'{FACTOR_NAME} - {benchmark}'] = boot_sharpe_diff(
            experiment.monthly[FACTOR_NAME], experiment.monthly[benchmark], data.risk_free)
    for name in MODELS:
        intervals[f'{name} - {FACTOR_NAME}'] = boot_sharpe_diff(
            ml_monthly[name], ml_monthly[FACTOR_NAME], data.risk_free)

    required = ml_table.샤프[FACTOR_NAME] + ML_MARGIN
    decision = dict(
        팩터검증통과=experiment.beats_benchmarks(FACTOR_NAME),
        ML={name: bool(ml_table.샤프[name] >= required) for name in MODELS},
        신뢰구간=intervals,
        ML_IC=ml_ic,
    )

    experiment.monthly.update({f'ML구간 {name}': monthly for name, monthly in ml_monthly.items()})
    experiment.save('valid')
    save_csv(ml_table, 'valid_ml.csv')
    save_csv(ic_table, 'valid_ic.csv')
    save_csv(trials, 'ml_trials.csv', index=False)
    save_json(decision, 'valid_decision.json')

    show(experiment.summary(), ic_table, ml_table, trials[trials.선택])
    print(json.dumps(decision, ensure_ascii=False, indent=1))


if __name__ == '__main__':
    main()
