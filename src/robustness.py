# AI use: written by Claude (Anthropic), 9 and 26 Dec 2026.
# My request: one-at-a-time robustness tests, and the Swiss and Dutch
# compulsory payments test.
# Details: docs/AI_USE.txt.
"""Functions I reuse in my robustness notebook (08).

Each robustness test changes one decision in the data, rebuilds the
features with the same code as notebook 04 and compares the result
with my main analysis.
"""
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.metrics import adjusted_rand_score
from sklearn.preprocessing import RobustScaler, StandardScaler

from clustering import kmeans, number_by, ward
from features import PRICE_FEATURES, SCENARIOS, build_features
from prediction import loo_predict, loo_statistic, scores

K = 3          # number of clusters I chose in notebook 06
FAMILIES = ['family_one', 'family_two']
FPPR = {'family_one': 'fppr_one', 'family_two': 'fppr_two'}


def replace_column(master, column, new_values):
    """Copy of the master data with new values for some countries.

    new_values is a Series indexed by country code. Countries that are
    not in it keep their original value.
    """
    out = master.copy()
    codes = out['country_code']
    changed = codes.isin(new_values.index)
    out.loc[changed, column] = codes[changed].map(new_values)
    return out


def features_for(master, countries=None):
    """Features (as in notebook 04), optionally for fewer countries."""
    if countries is not None:
        master = master[master['country_code'].isin(countries)]
    return build_features(master).set_index('country_code')


def main_clusters(features, scenario, pp_weight=1):
    """My main clustering: standardised PP and prices, K-means, k = 3.

    With pp_weight = sqrt(3), purchasing power gets as much weight as
    the three relative prices together (a robustness test).
    """
    columns = ['pp_' + scenario] + PRICE_FEATURES
    Z = StandardScaler().fit_transform(features[columns])
    Z[:, 0] = Z[:, 0] * pp_weight
    labels = kmeans(Z, K)
    labels = number_by(labels, features['pp_' + scenario])
    return pd.Series(labels, index=features.index)


def compare_ranks(base, alt, scenario):
    """How much the PP ranking moves between two versions of the data.

    I only compare the countries that are in both versions and rank
    them again inside that common set.
    """
    common = base.index.intersection(alt.index)
    column = 'pp_' + scenario
    rank_base = base.loc[common, column].rank(ascending=False)
    rank_alt = alt.loc[common, column].rank(ascending=False)
    change = (rank_base - rank_alt).abs()
    # Largest moves first; ties in alphabetical order of country code,
    # so that the list is the same in every run.
    movers = change[change > 0].sort_index()
    movers = movers.sort_values(ascending=False, kind='stable')
    return {
        'rank_spearman': rank_base.corr(rank_alt),
        'max_rank_change': change.max(),
        'countries_moving': int((change > 0).sum()),
        'biggest_movers': ', '.join(movers.index[:3]) or '-',
    }


def compare_clusters(base_labels, alt_labels):
    """ARI and the countries that end up in another cluster.

    Both sets of labels are numbered by PP (1 = highest), so the same
    number means the same group.
    """
    common = base_labels.index.intersection(alt_labels.index)
    a = base_labels[common]
    b = alt_labels[common]
    moved = list(common[a != b])
    return {
        'cluster_ari': adjusted_rand_score(a, b),
        'countries_switching': len(moved),
        'which_switch': ', '.join(moved) or '-',
    }


def prediction_check(features):
    """Leave-one-out R2 of model 1 and its error relative to the median.

    Model 1 is the simple regression of the family target on single PP
    (notebook 07). Benchmark 0C predicts the median FPPR of the other
    countries.
    """
    X = features[['pp_single']]
    row = {}
    for family in FAMILIES:
        pp = features['pp_' + family]
        fppr = features[FPPR[family]]
        pp_hat = loo_predict(LinearRegression(), X, pp)
        fppr_hat = loo_predict(LinearRegression(), X, fppr)
        fppr_median = loo_statistic(fppr, 'median')
        error_model = scores(fppr, fppr_hat)['RMSE']
        error_median = scores(fppr, fppr_median)['RMSE']
        row['r2_pp_' + family] = scores(pp, pp_hat)['R2_out_of_sample']
        row['r2_fppr_' + family] = scores(fppr, fppr_hat)[
            'R2_out_of_sample']
        row['rmse_ratio_fppr_' + family] = error_model / error_median
    return row


def price_value_check(features):
    """Does adding the relative prices help? (model 2 against model 1)

    For each target: the leave-one-out RMSE of both models and the
    change in % when the three relative prices are added to single PP.
    Negative change = prices help.
    """
    targets = ['pp_family_one', 'pp_family_two', 'fppr_one', 'fppr_two']
    row = {}
    for target in targets:
        y = features[target]
        hat_1 = loo_predict(LinearRegression(), features[['pp_single']], y)
        hat_2 = loo_predict(LinearRegression(),
                            features[['pp_single'] + PRICE_FEATURES], y)
        rmse_1 = scores(y, hat_1)['RMSE']
        rmse_2 = scores(y, hat_2)['RMSE']
        row['rmse_model1_' + target] = rmse_1
        row['rmse_model2_' + target] = rmse_2
        row['rmse_change_pct_' + target] = 100 * (rmse_2 / rmse_1 - 1)
    return row


def compare_variant(name, base, alt, compare_values=True):
    """One row per scenario comparing an alternative with my main data.

    When an alternative only drops countries, the PP values of the other
    countries do not change and their ranking cannot change either. In
    that case I leave the rank columns empty (compare_values=False),
    because a perfect rank correlation would be mechanical.
    """
    rows = []
    for s in SCENARIOS:
        row = {'variant': name, 'scenario': s,
               'countries': len(alt)}
        if compare_values:
            row.update(compare_ranks(base, alt, s))
        else:
            row.update({'rank_spearman': np.nan,
                        'max_rank_change': np.nan,
                        'countries_moving': np.nan,
                        'biggest_movers': 'same values'})
        row.update(compare_clusters(main_clusters(base, s),
                                    main_clusters(alt, s)))
        rows.append(row)
    return rows


def alternative_clusterings(features, scenario):
    """Labels from other reasonable clustering choices, numbered by PP.

    Each entry changes one choice of my main clustering (notebook 06).
    """
    pp = features['pp_' + scenario]
    columns = ['pp_' + scenario] + PRICE_FEATURES
    standard = StandardScaler().fit_transform(features[columns])
    robust = RobustScaler().fit_transform(features[columns])
    prices = StandardScaler().fit_transform(features[PRICE_FEATURES])

    labels = {
        'Other random seeds (0-19)': None,       # filled in below
        'RobustScaler': kmeans(robust, K),
        'Ward instead of K-means': ward(standard, K),
        'k = 2': kmeans(standard, 2),
        'k = 4': kmeans(standard, 4),
        'Prices only': kmeans(prices, K),
        'PP only': kmeans(standard[:, [0]], K),
    }
    main = main_clusters(features, scenario)

    # With 20 other seeds I keep the run that differs most from my
    # main solution, so the table shows the worst case.
    worst = None
    for seed in range(20):
        run = number_by(kmeans(standard, K, seed), pp)
        ari = adjusted_rand_score(main, run)
        if worst is None or ari < worst[0]:
            worst = (ari, run)
    labels['Other random seeds (0-19)'] = worst[1]

    out = {}
    for name, values in labels.items():
        out[name] = pd.Series(number_by(values, pp), index=features.index)
    return out


# Non-tax compulsory payments (NTCPs). OECD Taxing Wages does not
# subtract payments to private funds from take-home pay. For
# Switzerland and the Netherlands these payments are large. The
# parameters come from the country chapters of Taxing Wages 2024:
# Switzerland, section 5.3 and the model parameters; Netherlands,
# section 2.1 and the model parameters.
CHE_PENSION_RATE = 0.0789     # employee rate, occupational pension
CHE_AHV_MAX = 29400           # maximum old-age pension in the formula
CHE_HEALTH_ADULT = 6171.60    # national average premium 2022, CHF
CHE_HEALTH_CHILD = 1460.40
NLD_PENSION_RATE = 0.0810     # employee rate, pension fund
NLD_FRANCHISE = 15859         # earnings without pension contribution
NLD_PENSION_MAX = 128810      # earnings ceiling
NLD_HEALTH_ADULT = 1657       # average basic premium, EUR (children free)
NLD_BENEFIT_BASE = 1889       # health care benefit per adult
NLD_BENEFIT_THRESHOLD = 25070
NLD_BENEFIT_RATE = 0.1364

# earners, adults, children
HOUSEHOLDS = {'single': (1, 1, 0), 'family_one': (1, 2, 2),
              'family_two': (2, 2, 2)}


def che_payments(wages, adults, children):
    """Swiss pension-fund and health insurance payments per year.

    I use the national average premiums and ignore premium reductions,
    so for families this is rather an upper bound.
    """
    pension = 0.0
    for wage in wages:
        if wage > 0.75 * CHE_AHV_MAX:
            insured = max(0.125 * CHE_AHV_MAX, wage - 0.875 * CHE_AHV_MAX)
            pension += CHE_PENSION_RATE * insured
    health = adults * CHE_HEALTH_ADULT + children * CHE_HEALTH_CHILD
    return pension + health


def nld_payments(wages, adults, children):
    """Dutch pension-fund and basic health insurance payments per year.

    The health care benefit is subtracted. As taxable income I use the
    gross wage minus the pension payment (an approximation).
    """
    pension = 0.0
    for wage in wages:
        insured = min(wage, NLD_PENSION_MAX) - NLD_FRANCHISE
        pension += NLD_PENSION_RATE * max(insured, 0)
    taxable = sum(wages) - pension
    if adults == 1:
        start = NLD_BENEFIT_BASE - 0.00123 * NLD_BENEFIT_THRESHOLD
    else:
        start = adults * NLD_BENEFIT_BASE - 0.023795 * NLD_BENEFIT_THRESHOLD
    benefit = start - NLD_BENEFIT_RATE * (taxable - NLD_BENEFIT_THRESHOLD)
    return pension + adults * NLD_HEALTH_ADULT - max(benefit, 0)


def subtract_payments(master):
    """Master data with Swiss and Dutch NTCPs subtracted from net income.

    Returns the changed master data and a table with the payments.
    """
    out = master.set_index('country_code')
    rules = {'CHE': che_payments, 'NLD': nld_payments}
    rows = []
    for code, rule in rules.items():
        wage = out.loc[code, 'gross_single']   # average wage per earner
        for s, (earners, adults, children) in HOUSEHOLDS.items():
            amount = rule([wage] * earners, adults, children)
            net = out.loc[code, 'net_' + s]
            rows.append({'country': code, 'scenario': s,
                         'payments': amount, 'share_of_net': amount / net})
            out.loc[code, 'net_' + s] = net - amount
    return out.reset_index(), pd.DataFrame(rows)
