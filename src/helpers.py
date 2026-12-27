# AI use: written by OpenAI Codex (8 Dec 2026) and Claude (Anthropic,
# from 9 Dec 2026).
# My request: functions to load, clean and merge my five data files.
# Details: docs/AI_USE.txt.
"""Shared data preparation functions.

I keep the raw inputs unchanged and record each selection explicitly.
"""
from pathlib import Path
import hashlib
import json

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]

# My 36 countries (ISO3 codes).
TARGET = [
    'AUT', 'BEL', 'BGR', 'HRV', 'CYP', 'CZE', 'DNK', 'EST', 'FIN',
    'FRA', 'DEU', 'GRC', 'HUN', 'IRL', 'ITA', 'LVA', 'LTU', 'LUX',
    'MLT', 'NLD', 'POL', 'PRT', 'ROU', 'SVK', 'SVN', 'ESP', 'SWE',
    'CHE', 'NOR', 'ISL', 'USA', 'CAN', 'JPN', 'KOR', 'AUS', 'NZL',
]

# Eurostat uses two-letter codes, in the same order as TARGET.
ISO2_CODES = [
    'AT', 'BE', 'BG', 'HR', 'CY', 'CZ', 'DK', 'EE', 'FI',
    'FR', 'DE', 'EL', 'HU', 'IE', 'IT', 'LV', 'LT', 'LU',
    'MT', 'NL', 'PL', 'PT', 'RO', 'SK', 'SI', 'ES', 'SE',
    'CH', 'NO', 'IS', 'US', 'CA', 'JP', 'KR', 'AU', 'NZ',
]
ISO2 = dict(zip(ISO2_CODES, TARGET))

COUNTRY_NAMES = [
    'Austria', 'Belgium', 'Bulgaria', 'Croatia', 'Cyprus', 'Czechia',
    'Denmark', 'Estonia', 'Finland', 'France', 'Germany', 'Greece',
    'Hungary', 'Ireland', 'Italy', 'Latvia', 'Lithuania', 'Luxembourg',
    'Malta', 'Netherlands', 'Poland', 'Portugal', 'Romania', 'Slovakia',
    'Slovenia', 'Spain', 'Sweden', 'Switzerland', 'Norway', 'Iceland',
    'United States', 'Canada', 'Japan', 'South Korea', 'Australia',
    'New Zealand',
]
NAMES = dict(zip(TARGET, COUNTRY_NAMES))

# Countries not in the OECD tax-wage data: I take their income from Eurostat.
SUPPLEMENT = {'BGR', 'HRV', 'CYP', 'MLT', 'ROU'}

# OECD household type, spouse income, civil status, and Eurostat case.
SCENARIOS = {
    'single': ('S_C0', '_Z', '_Z', 'P1_NCH_AW100'),
    'family_one': ('C_C2', 'NOEARN_UNEMP', 'M', 'CPL_CH2_AW100'),
    'family_two': ('C_C2', 'AW100', 'M', 'CPL_CH2_AW100_100'),
}

CATEGORIES = {
    'E011': 'overall',
    'A0101': 'food',
    'A0104': 'housing',
    'A0107': 'transport',
}


def check(condition, message):
    """Stop with a clear message when a check fails."""
    if not condition:
        raise ValueError(message)


def verify_raw():
    """Compare the raw files with the hashes saved when I downloaded them."""
    manifest_file = ROOT / 'reports/audit/manifest.json'
    manifest = json.loads(manifest_file.read_text())
    check(len(manifest) == 5, 'I expected five raw files.')
    for item in manifest:
        path = ROOT / 'data/raw' / item['file']
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        check(digest == item['sha256'], 'Raw file changed: ' + path.name)


def load_raw(pattern):
    """Read one raw CSV as text and keep only the 2023 rows."""
    files = list((ROOT / 'data/raw').glob(pattern))
    check(len(files) == 1, 'I expected one input for ' + pattern)
    data = pd.read_csv(files[0], dtype=str, keep_default_na=False)

    # Empty "Unnamed" columns come from trailing commas in the files.
    unnamed = [c for c in data.columns if c.startswith('Unnamed:')]
    for column in unnamed:
        check(data[column].eq('').all(), 'An unnamed column contains data.')
    data = data.drop(columns=unnamed)

    data = data[data['TIME_PERIOD'].eq('2023')].copy()
    freq = 'freq' if 'freq' in data else 'FREQ'
    check(data[freq].eq('A').all(), 'I expected annual observations.')
    if 'UNIT_MULT' in data:
        check(data['UNIT_MULT'].eq('0').all(), 'Unit scaling needs review.')

    data['value'] = pd.to_numeric(data['OBS_VALUE'], errors='raise')
    check(np.isfinite(data['value']).all(), 'I found a non-finite value.')
    data['source_file'] = files[0].name
    return data


def unique(frame, keys, label):
    """Stop if the key columns contain duplicates."""
    check(not frame.duplicated(keys).any(), label + ' has duplicate keys.')


def save_csv(frame, name, directory='cleaned'):
    path = ROOT / 'data' / directory / name
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(path, index=False)


def exchange_rates(rates):
    """Exchange rates and the TABLE4 consumption PPP, one row per country."""
    in_target = rates.REF_AREA.isin(TARGET)
    fx = rates[in_target & rates.TRANSACTION.eq('EXC_A')].copy()
    primary_ppp = rates[in_target & rates.TRANSACTION.eq('PPP_P31S14')]
    primary_ppp = primary_ppp.copy()
    for data, label in [(fx, 'FX'), (primary_ppp, 'HFCE PPP')]:
        check(data.UNIT_MEASURE.eq('XDC_USD').all(), label + ' unit differs.')
        unique(data, ['REF_AREA'], label)
        check(set(data.REF_AREA) == set(TARGET),
              label + ' country coverage differs.')
        check(data.value.gt(0).all(), label + ' must be positive.')

    keep = ['REF_AREA', 'value', 'CURRENCY', 'OBS_STATUS', 'source_file']
    country = fx[keep].rename(columns={
        'REF_AREA': 'country_code',
        'value': 'exchange_rate',
        'CURRENCY': 'currency',
        'OBS_STATUS': 'fx_status',
        'source_file': 'fx_source_file',
    })
    table4 = primary_ppp[keep].rename(columns={
        'REF_AREA': 'country_code',
        'value': 'ppp_table4',
        'CURRENCY': 'ppp_currency',
        'OBS_STATUS': 'ppp_status',
        'source_file': 'ppp_table4_source_file',
    })
    country = country.merge(table4, on='country_code',
                            validate='one_to_one')
    check(country.currency.eq(country.ppp_currency).all(),
          'PPP and FX currencies differ.')
    country['year'] = 2023
    country['country'] = country.country_code.map(NAMES)
    country['ppp_transaction'] = 'E011'
    country['ppp_base'] = 'USA'
    country['fx_transaction'] = 'EXC_A'
    return country


def oecd_income(tax, scenario, codes):
    """OECD net and gross income for 31 countries and one scenario.

    Returns the wide table and the rows for the income and balance
    tables.
    """
    household, spouse, civil, ecase = codes
    tx = tax[
        tax.HOUSEHOLD_TYPE.eq(household)
        & tax.INCOME_SPOUSE.eq(spouse)
        & tax.CIVIL_STATUS.eq(civil)
        & tax.INCOME_PRINCIPAL.eq('AW100')
        & tax.UNIT_MEASURE.eq('XDC')
    ]
    tx = tx[tx.MEASURE.isin(['GEBT', 'THP', 'TPGG', 'CTGG'])]
    unique(tx, ['REF_AREA', 'MEASURE'], 'OECD income')
    wide = tx.pivot(index='REF_AREA', columns='MEASURE', values='value')
    check(set(wide.index) == set(TARGET) - SUPPLEMENT,
          'OECD income coverage differs.')
    check(not wide.isna().any().any(),
          'OECD income components are missing.')
    # Net = gross - taxes and contributions + cash transfers.
    residual = wide.GEBT - wide.TPGG + wide.CTGG - wide.THP
    check(residual.abs().le(0.00001).all(),
          'OECD income balance failed.')

    income = []
    balances = []
    for c, row in wide.iterrows():
        source = tx[tx.REF_AREA.eq(c)]
        income.append(dict(
            country_code=c,
            year=2023,
            scenario=scenario,
            net_income=row.THP,
            gross_income=row.GEBT,
            income_source='OECD',
            income_source_file=source.source_file.iloc[0],
            income_unit_raw='XDC',
            income_status='|'.join(sorted(set(source.OBS_STATUS))),
        ))
        balances.append(dict(
            country_code=c,
            scenario=scenario,
            source='OECD',
            residual=residual[c],
            tolerance=0.00001,
        ))
    return wide, income, balances


def compare_sources(wide, ew, scenario):
    """Net income in OECD and Eurostat for the 27 countries in both."""
    rows = []
    for c in sorted(set(wide.index) & set(ew.index)):
        oecd, eurostat = wide.loc[c, 'THP'], ew.loc[c, 'NET']
        rows.append(dict(
            country=c,
            scenario=scenario,
            OECD=oecd,
            Eurostat=eurostat,
            difference=oecd - eurostat,
            difference_pct_of_Eurostat=100 * (oecd / eurostat - 1),
        ))
    return rows


def check_eurostat_currency(euro, country, ew, ecase):
    """For euro countries, the national-currency series must equal EUR."""
    is_eur = country.currency.eq('EUR')
    euro_countries = set(country.loc[is_eur, 'country_code'])
    euro_countries = sorted(euro_countries & set(ew.index))
    eur = euro[
        euro.currency.eq('EUR')
        & euro.ecase.eq(ecase)
        & euro.estruct.isin(['GRS', 'NET'])
    ]
    unique(eur, ['country_code', 'estruct'], 'Eurostat EUR cross-check')
    eur = eur.pivot(index='country_code', columns='estruct',
                    values='value')
    nac_values = ew.loc[euro_countries, ['GRS', 'NET']]
    eur_values = eur.loc[euro_countries, ['GRS', 'NET']]
    check(np.allclose(nac_values, eur_values, atol=0.005, rtol=0),
          'NAC is not EUR for an expected euro series.')


def eurostat_income(euro, country, wide, scenario, ecase):
    """Eurostat income for BGR, CYP, HRV, MLT and ROU, one scenario.

    Also compares the 27 countries that are in both sources. Returns the
    rows for the income, balance and comparison tables.
    """
    # Eurostat income in national currency (NAC).
    eu = euro[
        euro.currency.eq('NAC')
        & euro.ecase.eq(ecase)
        & euro.estruct.isin(['GRS', 'NET', 'TAX', 'SOC', 'FAM'])
    ]
    unique(eu, ['country_code', 'estruct'], 'Eurostat income')
    ew = eu.pivot(index='country_code', columns='estruct',
                  values='value')
    check(SUPPLEMENT <= set(ew.index),
          'Eurostat supplementary income is missing.')
    check(not ew.isna().any().any(),
          'Eurostat income components are missing.')
    comparisons = compare_sources(wide, ew, scenario)

    residual = ew.GRS - ew.TAX - ew.SOC + ew.FAM - ew.NET
    # Eurostat values are rounded to cents, so I allow 3 cents.
    check(residual.loc[sorted(SUPPLEMENT)].abs().le(0.030001).all(),
          'Eurostat supplementary income balance failed '
          '(cent rounding).')
    # I keep the residuals of the overlap countries as diagnostics.
    balances = []
    for c in ew.index:
        balances.append(dict(
            country_code=c,
            scenario=scenario,
            source='Eurostat comparison',
            residual=residual[c],
            tolerance=0.03,
        ))

    check_eurostat_currency(euro, country, ew, ecase)

    income = []
    for c in sorted(SUPPLEMENT):
        source = eu[eu.country_code.eq(c)]
        income.append(dict(
            country_code=c,
            year=2023,
            scenario=scenario,
            net_income=ew.loc[c, 'NET'],
            gross_income=ew.loc[c, 'GRS'],
            income_source='Eurostat',
            income_source_file=source.source_file.iloc[0],
            income_unit_raw='NAC',
            income_status='|'.join(sorted(set(source.OBS_FLAG))),
        ))
        balances.append(dict(
            country_code=c,
            scenario=scenario,
            source='Eurostat',
            residual=residual[c],
            tolerance=0.03,
        ))
    return income, balances, comparisons


def add_price_levels(country, prices):
    """Add the overall, food, housing and transport price levels.

    I keep both index bases: USA is used for the PPP identity, OECD is
    for presentation.
    """
    pl = prices[
        prices.REF_AREA.isin(TARGET)
        & prices.ANALYTICAL_CATEGORIES.isin(CATEGORIES)
        & prices.BASE_REF_AREA.isin(['USA', 'OECD'])
        & prices.UNIT_MEASURE.eq('IX')
        & prices.MEASURE.eq('PL')
    ].copy()
    unique(pl, ['REF_AREA', 'ANALYTICAL_CATEGORIES', 'BASE_REF_AREA'],
           'Price indices')
    check(len(pl) == 288 and pl.value.gt(0).all(),
          'Price coverage differs.')
    category = pl.ANALYTICAL_CATEGORIES.map(CATEGORIES)
    base = pl.BASE_REF_AREA.str.lower()
    pl['variable'] = 'price_' + category + '_' + base
    pw = pl.pivot(index='REF_AREA', columns='variable', values='value')
    pw = pw.rename_axis('country_code').reset_index()
    country = country.merge(pw, on='country_code', validate='one_to_one')
    country['price_source_file'] = pl.source_file.iloc[0]
    country['price_status'] = '|'.join(sorted(set(pl.OBS_STATUS)))
    return country


def add_detailed_ppp(country, detailed):
    """Add the detailed consumption PPP (same database as the prices)."""
    dp = detailed[
        detailed.REF_AREA.isin(TARGET)
        & detailed.ANALYTICAL_CATEGORIES.eq('E011')
        & detailed.BASE_REF_AREA.eq('USA')
        & detailed.UNIT_MEASURE.eq('XDC_USD')
    ].copy()
    unique(dp, ['REF_AREA'], 'Detailed HFCE PPP')
    check(len(dp) == 36, 'Detailed PPP coverage differs.')
    dp = dp[['REF_AREA', 'value', 'source_file']].rename(columns={
        'REF_AREA': 'country_code',
        'value': 'ppp_detailed_raw',
        'source_file': 'ppp_detailed_source_file',
    })
    return country.merge(dp, on='country_code', validate='one_to_one')


def choose_ppp(country):
    """Choose the PPP I use: detailed PPP, TABLE4 for Bulgaria.

    The detailed Bulgarian PPP is most likely in leva, while my income is
    in euro. I only use the leva conversion (1 EUR = 1.95583 BGN) as a
    diagnostic.
    """
    country = country.copy()
    bgr = country.country_code.eq('BGR')
    country['detailed_ppp_diagnostic_divisor'] = np.where(bgr, 1.95583, 1.0)
    country['ppp_detailed_diagnostic'] = (
        country.ppp_detailed_raw / country.detailed_ppp_diagnostic_divisor
    )
    country['detailed_ppp_currency_note'] = np.where(
        bgr,
        'BGN inferred from cross-source identity; diagnostic only',
        'Compared with explicit currency in TABLE4',
    )
    country['ppp_cross_source_difference_pct'] = 100 * (
        country.ppp_detailed_diagnostic / country.ppp_table4 - 1
    )
    country['ppp_revision_difference_flag'] = (
        country.ppp_cross_source_difference_pct.abs().gt(1)
    )

    country['ppp_consumption'] = np.where(
        bgr, country.ppp_table4, country.ppp_detailed_raw
    )
    country['ppp_source_file'] = np.where(
        bgr, country.ppp_table4_source_file, country.ppp_detailed_source_file
    )
    country.loc[bgr, 'ppp_transaction'] = 'PPP_P31S14'
    country['ppp_selection_reason'] = np.where(
        bgr,
        'Explicit EUR currency; detailed BGR currency is unresolved',
        'Detailed PPP from the same database as price indices',
    )
    country['ppp_source'] = 'OECD detailed PPP'
    country.loc[bgr, 'ppp_source'] = 'OECD TABLE4'
    country['ppp_status'] = np.where(bgr, country.ppp_status, '')
    return country


def check_price_identity(country):
    """Check that price level = 100 * PPP / exchange rate.

    The published values have 3 significant digits, so I allow for
    rounding and stop only if a gap is above 1%.
    """
    country = country.copy()
    bgr = country.country_code.eq('BGR')
    country['pli_implied_by_primary_ppp'] = (
        100 * country.ppp_consumption / country.exchange_rate
    )
    country['pli_identity_residual'] = (
        country.pli_implied_by_primary_ppp - country.price_overall_usa
    )
    pli_digits = np.floor(np.log10(country.price_overall_usa))
    country['pli_rounding_bound'] = 0.5 * 10.0 ** (pli_digits - 2)
    ppp_digits = np.floor(np.log10(country.ppp_consumption))
    ppp_half_quantum = np.where(bgr, 0.0000005,
                                0.5 * 10.0 ** (ppp_digits - 2))
    country['pli_rounding_bound'] += (
        100 * ppp_half_quantum / country.exchange_rate
    )
    country['pli_within_display_bound'] = (
        country.pli_identity_residual.abs()
        .le(country.pli_rounding_bound + 0.0002)
    )
    relative_gap = (
        country.pli_identity_residual.abs() / country.price_overall_usa
    )
    check(relative_gap.lt(0.01).all(),
          'PPP/PLI differ materially (over 1%); review required.')
    country['currency_basis'] = (
        'Currency of the downloaded series; may be retrospectively converted'
    )
    return country


def clean_data():
    """Select my 2023 inputs and save the two cleaned tables."""
    verify_raw()
    tax = load_raw('*TAX_WAGES*')
    euro = load_raw('earn_*')
    prices = load_raw('*PPP_CPL*')
    detailed = load_raw('*PPP_PPP*')
    rates = load_raw('*NAMAIN10*')

    tax = tax[tax.REF_AREA.isin(TARGET)]
    euro['country_code'] = euro.geo.map(ISO2)
    euro = euro[euro.country_code.isin(TARGET)]

    country = exchange_rates(rates)

    # Net and gross income for each household scenario.
    income = []
    balances = []
    comparisons = []
    for scenario, codes in SCENARIOS.items():
        wide, rows, checks = oecd_income(tax, scenario, codes)
        income += rows
        balances += checks
        rows, checks, compared = eurostat_income(euro, country, wide,
                                                 scenario, codes[3])
        income += rows
        balances += checks
        comparisons += compared

    comparisons = pd.DataFrame(comparisons)
    check(len(comparisons) == 3 * 27, 'I expected 27 countries in both.')
    comparisons.to_csv(ROOT / 'reports/audit/income_source_comparison.csv',
                       index=False)

    income = pd.DataFrame(income)
    unique(income, ['country_code', 'year', 'scenario'], 'Combined income')
    positive = income[['net_income', 'gross_income']].gt(0).all().all()
    check(len(income) == 108 and positive, 'Income completeness failed.')

    country = add_price_levels(country, prices)
    country = add_detailed_ppp(country, detailed)
    country = choose_ppp(country)
    country = check_price_identity(country)

    save_csv(income, 'income_long_2023.csv')
    save_csv(country, 'country_inputs_2023.csv')
    b = pd.DataFrame(balances)
    b.to_csv(ROOT / 'reports/audit/income_balance_checks.csv', index=False)
    verify_raw()
    return income, country


def merge_data():
    """Merge the cleaned tables into my master dataset."""
    verify_raw()
    inc = pd.read_csv(ROOT / 'data/cleaned/income_long_2023.csv',
                      keep_default_na=False)
    country = pd.read_csv(ROOT / 'data/cleaned/country_inputs_2023.csv',
                          keep_default_na=False)
    unique(inc, ['country_code', 'year', 'scenario'], 'Cleaned income')
    unique(country, ['country_code', 'year'], 'Cleaned country inputs')

    # Long table: I start from the full grid of 36 countries x 3
    # scenarios, so a missing record stops the merge.
    grid = pd.MultiIndex.from_product(
        [TARGET, [2023], list(SCENARIOS)],
        names=['country_code', 'year', 'scenario'],
    ).to_frame(index=False)
    long = grid.merge(inc, on=['country_code', 'year', 'scenario'],
                      how='left', validate='one_to_one', indicator=True)
    check(long['_merge'].eq('both').all(),
          'A country/scenario has no income match.')
    long = long.drop(columns='_merge')
    long = long.merge(country, on=['country_code', 'year'], how='left',
                      validate='many_to_one', indicator=True)
    check(long['_merge'].eq('both').all(),
          'A country has no price/PPP/FX match.')
    long = long.drop(columns='_merge')
    check(len(long) == 108 and not long.isna().any().any(),
          'Long master failed completeness checks.')

    # Wide table: one row per country, one income column per scenario.
    wide = inc.pivot(index=['country_code', 'year'], columns='scenario',
                     values=['net_income', 'gross_income'])
    new_columns = []
    for measure, scenario in wide.columns:
        prefix = 'net_' if measure == 'net_income' else 'gross_'
        new_columns.append(prefix + scenario)
    wide.columns = new_columns
    wide = wide.reset_index()

    provenance = inc[['country_code', 'year', 'income_source',
                      'income_source_file', 'income_unit_raw',
                      'income_status']].drop_duplicates()
    unique(provenance, ['country_code', 'year'], 'Income provenance')
    master = country.merge(wide, on=['country_code', 'year'],
                           validate='one_to_one')
    master = master.merge(provenance, on=['country_code', 'year'],
                          validate='one_to_one')
    master = master.sort_values('country_code').reset_index(drop=True)
    check(len(master) == 36 and set(master.country_code) == set(TARGET),
          'Wide master has incorrect countries.')
    check(not master.isna().any().any(),
          'Wide master contains missing cells.')

    save_csv(master, 'master_dataset.csv', 'processed')
    long = long.sort_values(['country_code', 'scenario'])
    save_csv(long, 'master_dataset_long.csv', 'processed')

    diagnostics = master[[
        'country_code', 'currency', 'ppp_consumption', 'ppp_detailed_raw',
        'detailed_ppp_diagnostic_divisor',
        'ppp_cross_source_difference_pct', 'price_overall_usa',
        'pli_implied_by_primary_ppp', 'pli_identity_residual',
        'pli_rounding_bound',
    ]]
    diagnostics.to_csv(ROOT / 'reports/audit/final_ppp_checks.csv',
                       index=False)

    # A short summary of the preparation, saved as JSON.
    outside_bound = ~master.pli_within_display_bound
    revision_flag = master.ppp_revision_difference_flag
    if str(ROOT).startswith('/files/'):
        location = 'Nuvolos workspace'
    else:
        location = 'local machine'
    result = {
        'countries': len(master),
        'country_scenario_rows': len(long),
        'raw_hashes_verified': True,
        'income_balance_checks': 108,
        'primary_ppp': (
            'Detailed E011 for 35 countries; TABLE4 PPP_P31S14 with '
            'explicit EUR currency for BGR'
        ),
        'primary_ppp_currency_matches_fx': bool(
            master.currency.eq(master.ppp_currency).all()
        ),
        'max_primary_pli_residual': float(
            master.pli_identity_residual.abs().max()
        ),
        'pli_display_bound_exceptions': (
            master.loc[outside_bound, 'country_code'].tolist()
        ),
        'table4_revision_difference_flags': (
            master.loc[revision_flag, 'country_code'].tolist()
        ),
        'max_detailed_ppp_difference_pct': float(
            master.ppp_cross_source_difference_pct.abs().max()
        ),
        'execution_location': location,
        'limitations': [
            'OECD and Eurostat income revisions differ; source '
            'sensitivity remains necessary.',
            'Detailed BGR PPP currency is inferred for diagnostics only; '
            'primary BGR PPP has explicit EUR metadata.',
            'CHE TABLE4 PPP differs from detailed PPP; I retain the '
            'detailed version with its matching price database.',
            'SWE PPP/FX/PLI residual is slightly outside the '
            'display-rounding bound and is retained as a diagnostic.',
            'No purchasing-power ranking or modelling has been performed.',
        ],
    }
    result_file = ROOT / 'reports/audit/preparation_result.json'
    result_file.write_text(json.dumps(result, indent=2))
    verify_raw()
    return master, long, result
