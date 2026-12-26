"""머신러닝: 다섯 팩터의 순위로 다음 달 수익률 순위를 예측한다.

- 평가하는 해마다 그 전까지의 자료로만 다시 학습한다.
- 설정은 학습 구간의 마지막 6개월(안쪽 검증)에서 순위상관만 보고 고르고, 고른 뒤 학습 구간 전체로 다시 학습한다.
- 평가 해의 첫 신호일 뒤에 끝나는 수익률은 학습에 쓰지 않는다.
"""
import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor
from scipy.stats import spearmanr
from sklearn.linear_model import Ridge

from config import FACTORS, SEED

INNER_MONTHS = 6                 # 안쪽 검증 개월 수
GAP_MONTHS = 1                   # 안쪽 학습과 안쪽 검증 사이에 비우는 개월 수

LGBM_FIXED = dict(min_child_samples=200, learning_rate=.03, subsample=.8, subsample_freq=1, colsample_bytree=.8)
SETTINGS = {
    'ridge': [dict(alpha=alpha) for alpha in (1, 10, 100, 1000)],
    'lgbm': [dict(num_leaves=leaves, n_estimators=trees, **LGBM_FIXED) for leaves in (4, 8) for trees in (100, 300)],
}


def make_model(name, setting):
    if name == 'ridge':
        return Ridge(**setting)
    return LGBMRegressor(**setting, random_state=SEED, n_jobs=4, deterministic=True, force_row_wise=True, verbose=-1)


def monthly_ic(table, prediction, outcome):
    """달마다 구한 예측과 결과의 순위상관."""
    return table.groupby('basDt').apply(lambda month: spearmanr(month[prediction], month[outcome])[0],
                                        include_groups=False)


def add_target(table):
    """학습 목표: 달마다 매긴 다음 달 수익률의 순위(-0.5~0.5)."""
    return table.assign(target=table.groupby('basDt').fwd.rank(pct=True) - .5)


def inner_score(name, setting, fit_part, check_part):
    model = make_model(name, setting).fit(fit_part[FACTORS], fit_part.target)
    predicted = check_part.assign(prediction=model.predict(check_part[FACTORS]))
    return monthly_ic(predicted, 'prediction', 'target').mean()


def fit_predict(train, test, year):
    """모델마다 설정을 고르고 test를 예측한다. 결과: 예측값, 시도한 설정 기록."""
    train = add_target(train)
    months = sorted(train.basDt.unique())
    fit_part = train[train.basDt.isin(months[:-INNER_MONTHS - GAP_MONTHS])]
    check_part = train[train.basDt.isin(months[-INNER_MONTHS:])]

    predictions, trials = test[['basDt', 'code']].copy(), []
    for name, settings in SETTINGS.items():
        scores = [inner_score(name, setting, fit_part, check_part) for setting in settings]
        best = int(np.argmax(scores))
        for i, (setting, score) in enumerate(zip(settings, scores)):
            trials.append(dict(구간=year, 모델=name, 설정=str(setting), 안쪽IC=score, 선택=i == best, 학습월=len(months)))
        model = make_model(name, settings[best]).fit(train[FACTORS], train.target)
        predictions[name] = model.predict(test[FACTORS])
    return predictions, trials


def walk_forward(data, years):
    """해마다 다시 학습해 그해의 종목별 예측값을 만든다."""
    history = data.with_next_return()
    predictions, trials = [], []
    for year in years:
        test_days = [day for day, month in zip(data.signal_days, data.months) if month[:4] == str(year)]
        train_days = [day for day, return_end in zip(data.signal_days, data.boundaries[1:])
                      if return_end <= test_days[0]]
        predicted, tried = fit_predict(history[history.basDt.isin(train_days)],
                                       data.scored[data.scored.basDt.isin(test_days)], year)
        predictions.append(predicted)
        trials += tried
    return pd.concat(predictions), pd.DataFrame(trials)
