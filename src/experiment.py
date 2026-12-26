"""검증과 최종 시험에서 똑같이 쓰는 비교 묶음."""
import pandas as pd

from backtest import stats
from config import FACTORS, SLIPPAGE, SLIPPAGE_GRID
from storage import save_csv

MARKET_NAME = '시장(KODEX 200)'
EQUAL_NAME = '동일비중 500'
FACTOR_NAME = '팩터 합산'
MODELS = {'릿지': 'ridge', 'LightGBM': 'lgbm'}       # 표에 쓰는 이름: 예측값 열 이름


class Experiment:
    """전략 이름마다 성과 지표, 월 수익률, 일별 순자산을 모은다."""

    def __init__(self, data):
        self.data = data
        self.stats, self.monthly, self.navs = {}, {}, {}

    def add_market(self):
        monthly, nav = self.data.market()
        self._store(MARKET_NAME, monthly, nav)

    def add(self, name, targets, **options):
        monthly, nav, log = self.data.run(targets, **options)
        self._store(name, monthly, nav, log)

    def _store(self, name, monthly, nav, log=None):
        self.stats[name] = stats(monthly, self.data.risk_free, nav, log)
        self.monthly[name] = monthly
        self.navs[name] = nav

    def add_factor_comparison(self):
        """비교 기준, 팩터 합산, 단일 팩터, 슬리피지 민감도."""
        data = self.data
        self.add_market()
        self.add(EQUAL_NAME, data.universe())
        self.add(FACTOR_NAME, data.top())
        self.add('참고: 팩터 있는 종목 동일비중', data.universe(scored_only=True))
        for factor in FACTORS:
            self.add(f'단일: {factor}', data.top(factor, data.scored))
        for slippage in SLIPPAGE_GRID:
            if slippage != SLIPPAGE:
                self.add(f'{FACTOR_NAME} (슬리피지 {slippage:.2%})', data.top(), slip=slippage)
                self.add(f'{EQUAL_NAME} (슬리피지 {slippage:.2%})', data.universe(), slip=slippage)

    def summary(self):
        return pd.DataFrame(self.stats).T

    def beats_benchmarks(self, name):
        """샤프비율이 두 비교 기준보다 모두 높은가."""
        ratios = self.summary().샤프
        return bool(ratios[name] > ratios[MARKET_NAME] and ratios[name] > ratios[EQUAL_NAME])

    def save(self, prefix):
        save_csv(self.summary(), f'{prefix}_summary.csv')
        save_csv(pd.DataFrame(self.monthly), f'{prefix}_monthly.csv')
        save_csv(pd.DataFrame(self.navs), f'{prefix}_nav.csv')


def show(*tables):
    """한글 열 너비에 맞춰 표를 출력한다."""
    pd.set_option('display.width', 200)
    pd.set_option('display.unicode.east_asian_width', True)
    for table in tables:
        print(table.round(3).to_string(), '\n')
