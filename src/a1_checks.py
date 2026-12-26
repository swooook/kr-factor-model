"""계산 점검. 검증 구간만 쓰고 규칙은 바꾸지 않는다.

  1. 백테스트 엔진과 단순 평균 수익률의 비교
  2. 미래 정보 시험: 어느 날 이후의 자료를 지우고 다시 계산해도 그날의 팩터가 같은가
  3. 무작위로 고른 50종목의 성과
  4. 릿지가 팩터마다 준 가중치
"""
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge

from backtest import sharpe
from common import Data
from config import FACTORS, N_HOLD, SEED, VALID, WORK
from ml import add_target
from s1_panel import month_ends
from s3_factors import VOLATILITY_DAYS, load_reports, reports_as_of

CHECK_DAY = '20230531'
N_RANDOM = 20


def check_engine(data, history):
    monthly, _, _ = data.run(data.top(), costs=False)
    simple = [month.nlargest(N_HOLD, 'score').fwd.mean() for _, month in history.groupby('basDt')]
    difference = monthly - pd.Series(simple, index=data.months)
    print(f'1. 비용 전 월수익률, 엔진 - 단순 평균: 최대 차이 {difference.abs().max():.4%}, '
          f'평균 차이 {difference.mean():.4%}')


def check_no_future(data):
    saved = data.factors[data.factors.basDt == CHECK_DAY].set_index('code')
    scored = saved.index[saved.ok]

    reports = load_reports()
    columns = ['rcept_no', 'op']
    with_all = reports_as_of(reports, CHECK_DAY).reindex(saved.index)[columns]
    with_past = reports_as_of(reports[reports.rcept < CHECK_DAY], CHECK_DAY).reindex(saved.index)[columns]

    all_returns = pd.read_parquet(WORK / 'ret.parquet')
    returns = all_returns.loc[:CHECK_DAY]
    volumes = pd.read_parquet(WORK / 'vol.parquet').loc[:CHECK_DAY]
    months = [day for day in month_ends(list(all_returns.index)) if day <= CHECK_DAY]
    price_index = (1 + returns.fillna(0)).cumprod()
    momentum = price_index.loc[months[-2]] / price_index.loc[months[-13]] - 1
    volatility = returns.where(volumes > 0).iloc[-VOLATILITY_DAYS:].std()

    print(f'2. {CHECK_DAY} 이후 자료를 지우고 다시 계산: 재무 동일 {with_all.equals(with_past)}, '
          f'모멘텀 최대 차이 {(momentum[scored] - saved.mom[scored]).abs().max():.1e}, '
          f'변동성 최대 차이 {(volatility[scored] - saved.vol[scored]).abs().max():.1e}')


def check_random(data):
    rng = np.random.default_rng(SEED)
    ratios = []
    for _ in range(N_RANDOM):
        factors = data.factors.assign(random=rng.random(len(data.factors)))
        factors['random'] = factors.random.where(factors.ok)
        monthly, _, _ = data.run(data.top('random', factors))
        ratios.append(sharpe(monthly, data.risk_free))
    print(f'3. 무작위 {N_HOLD}종목 {N_RANDOM}회의 샤프비율: 평균 {np.mean(ratios):.3f}, '
          f'범위 {min(ratios):.3f}~{max(ratios):.3f}')


def show_ridge_weights(data, history):
    for n_months in (22, 34, 46):
        train = add_target(history[history.basDt.isin(data.signal_days[:n_months])])
        weights = Ridge(alpha=10).fit(train[FACTORS], train.target).coef_
        print(f'4. 릿지 가중치(학습 {n_months}개월):',
              ', '.join(f'{factor} {weight:.3f}' for factor, weight in zip(FACTORS, weights)))


def main():
    data = Data(*VALID)
    history = data.with_next_return()
    check_engine(data, history)
    check_no_future(data)
    check_random(data)
    show_ridge_weights(data, history)


if __name__ == '__main__':
    main()
