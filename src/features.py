# AI use: written by Claude (Anthropic), 9 Dec 2026.
# My request: purchasing power, relative prices, FPPR and ranks.
# Details: docs/AI_USE.txt.
"""Feature engineering for my household purchasing-power comparison."""
import numpy as np
import pandas as pd

SCENARIOS = ['single', 'family_one', 'family_two']

# Modified OECD scale: 1.0 first adult, 0.5 second adult,
# 0.3 per child under 14.
EQUIVALENCE = {
    'single': 1.0,
    'family_one': 1.0 + 0.5 + 0.3 + 0.3,
    'family_two': 1.0 + 0.5 + 0.3 + 0.3,
}
CATEGORIES = ['food', 'housing', 'transport']
PRICE_FEATURES = ['rel_price_' + c for c in CATEGORIES]


def rank_desc(values):
    """Rank 1 = highest value; ties share the best rank."""
    return values.rank(ascending=False, method='min').astype(int)


def build_features(master):
    """Return one row per country with the variables used in my analysis."""
    data = master.sort_values('country_code').reset_index(drop=True)
    keep = ['country_code', 'country', 'year', 'income_source', 'currency']
    out = data[keep].copy()

    for s in SCENARIOS:
        net = data['net_' + s]
        out['equivalence_' + s] = EQUIVALENCE[s]
        # Exchange rate and PPP are both national currency per USD.
        out['nominal_usd_' + s] = net / data['exchange_rate']
        out['nominal_eq_usd_' + s] = out['nominal_usd_' + s] / EQUIVALENCE[s]
        out['pp_' + s] = net / data['ppp_consumption'] / EQUIVALENCE[s]

    for c in CATEGORIES:
        # Same reference base (USA = 100) as the PPP; not a budget share.
        category_price = data['price_' + c + '_usa']
        out['rel_price_' + c] = category_price / data['price_overall_usa']

    out['price_level_usa'] = data['price_overall_usa']
    earner_ratio = data['net_family_two'] / data['net_family_one']
    out['second_earner_gain_pct'] = 100 * (earner_ratio - 1)
    out['fppr_one'] = out['pp_family_one'] / out['pp_single']
    out['fppr_two'] = out['pp_family_two'] / out['pp_single']

    for s in SCENARIOS:
        out['rank_nominal_' + s] = rank_desc(out['nominal_eq_usd_' + s])
        out['rank_pp_' + s] = rank_desc(out['pp_' + s])
        # Positive = the country moves up once living costs are
        # taken into account.
        out['rank_change_prices_' + s] = (
            out['rank_nominal_' + s] - out['rank_pp_' + s]
        )

    # Positive = the country ranks better for the second household
    # type than for the first.
    out['rank_change_single_to_one'] = (
        out['rank_pp_single'] - out['rank_pp_family_one']
    )
    out['rank_change_single_to_two'] = (
        out['rank_pp_single'] - out['rank_pp_family_two']
    )
    out['rank_change_one_to_two'] = (
        out['rank_pp_family_one'] - out['rank_pp_family_two']
    )
    return out


def check_features(features, master):
    """Independent checks; returns a table and raises if any check fails."""
    m = master.sort_values('country_code').reset_index(drop=True)
    f = features
    checks = []

    def add(name, passed, detail=''):
        checks.append({'check': name, 'passed': bool(passed),
                       'detail': detail})

    add('One row per country (36)', len(f) == 36 and f.country_code.is_unique)
    numeric = f.select_dtypes('number')
    add('All numeric features finite', np.isfinite(numeric).all().all())
    money = f.filter(regex='^(pp_|nominal_)')
    add('Purchasing power and income positive', (money > 0).all().all())

    # Route 2: purchasing power = nominal USD / implied price level
    # (USA = 100).
    implied_pli = 100 * m['ppp_consumption'] / m['exchange_rate']
    route2 = f['nominal_eq_usd_single'] / (implied_pli / 100)
    add('PP equals nominal USD / implied price level',
        np.allclose(f['pp_single'], route2, rtol=1e-12))

    published = f['nominal_eq_usd_single'] / (m['price_overall_usa'] / 100)
    gap = (f['pp_single'] / published - 1).abs().max()
    add('PP within 1% of route via published price level', gap < 0.01,
        f'max gap {100 * gap:.3f}%')

    usa = f.country_code.eq('USA')
    usa_pp = f.loc[usa, 'pp_single'].iloc[0]
    usa_nominal = f.loc[usa, 'nominal_usd_single'].iloc[0]
    add('USA: PP equals nominal USD', np.isclose(usa_pp, usa_nominal))

    for k in ['one', 'two']:
        direct = m['net_family_' + k] / (2.1 * m['net_single'])
        add(f'FPPR_{k} equals family net / (2.1 x single net)',
            np.allclose(f['fppr_' + k], direct, rtol=1e-12))

    # Base invariance: OECD-based relative prices are a constant
    # multiple of the USA-based ones.
    for c in CATEGORIES:
        oecd_relative = m[f'price_{c}_oecd'] / m['price_overall_oecd']
        ratio = oecd_relative / f['rel_price_' + c]
        spread = ratio.max() / ratio.min() - 1
        # Published indices are rounded, so I allow a small spread and
        # require near-identical ordering (Spearman correlation).
        rho = oecd_relative.rank().corr(f['rel_price_' + c].rank())
        add(f'Relative {c} price: OECD and USA bases agree up to a '
            'constant',
            spread < 0.02 and rho > 0.99,
            f'spread {100 * spread:.2f}%, Spearman {rho:.4f}')

    for s in SCENARIOS:
        add(f'Ranks {s} are 1..36',
            sorted(f['rank_pp_' + s]) == list(range(1, 37)))

    change_columns = [c for c in f.columns if c.startswith('rank_change')]
    add('Rank changes sum to zero',
        all(f[c].sum() == 0 for c in change_columns))

    table = pd.DataFrame(checks)
    if not table.passed.all():
        failed = table[~table.passed].to_string()
        raise ValueError('Feature checks failed:\n' + failed)
    return table


def dictionary_rows():
    """Definitions of every column in analysis_dataset.csv."""
    rows = [
        ('country_code', 'ISO3', 'My harmonised country identifier.'),
        ('country', 'text', 'My harmonised country name.'),
        ('year', 'year', 'Observation year, 2023.'),
        ('income_source', 'text',
         'OECD for 31 countries; Eurostat for BGR/HRV/CYP/MLT/ROU.'),
        ('currency', 'currency code',
         'Currency of the income, exchange-rate and PPP series.'),
        ('price_level_usa', 'USA=100',
         'Price level of household final consumption expenditure '
         '(E011).'),
        ('second_earner_gain_pct', '%',
         '100 * (net family_two / net family_one - 1); modelled gain, '
         'not a causal effect of employment.'),
        ('fppr_one', 'ratio',
         'Family Purchasing Power Ratio: pp_family_one / pp_single = '
         'net family_one / (2.1 * net single).'),
        ('fppr_two', 'ratio',
         'Family Purchasing Power Ratio: pp_family_two / pp_single = '
         'net family_two / (2.1 * net single).'),
        ('rank_change_single_to_one', 'rank places',
         'rank_pp_single - rank_pp_family_one; positive = better rank '
         'for the one-earner family.'),
        ('rank_change_single_to_two', 'rank places',
         'rank_pp_single - rank_pp_family_two; positive = better rank '
         'for the two-earner family.'),
        ('rank_change_one_to_two', 'rank places',
         'rank_pp_family_one - rank_pp_family_two; positive = better '
         'rank with two earners.'),
    ]
    for s in SCENARIOS:
        rows += [
            ('equivalence_' + s, 'equivalent adults',
             f'Modified OECD equivalence factor for {s} (1.0 or 2.1).'),
            ('nominal_usd_' + s, 'USD/year',
             f'Annual net household income for {s} / annual average '
             'exchange rate.'),
            ('nominal_eq_usd_' + s, 'USD/year per equivalent adult',
             f'nominal_usd_{s} / equivalence factor.'),
            ('pp_' + s, 'PPP USD/year per equivalent adult (US prices)',
             f'Purchasing power: net income for {s} / household '
             'consumption PPP / equivalence factor.'),
            ('rank_nominal_' + s, 'rank (1 = highest)',
             f'Rank of nominal_eq_usd_{s}.'),
            ('rank_pp_' + s, 'rank (1 = highest)', f'Rank of pp_{s}.'),
            ('rank_change_prices_' + s, 'rank places',
             f'rank_nominal_{s} - rank_pp_{s}; positive = moves up once '
             'living costs are taken into account.'),
        ]
    for c in CATEGORIES:
        rows.append((
            'rel_price_' + c, 'ratio',
            f'{c.capitalize()} price level / overall consumption price '
            'level (both USA=100); relative price structure, not a '
            'budget share.',
        ))
    table = pd.DataFrame(rows, columns=['variable', 'unit', 'description'])
    return table.assign(table='analysis')
