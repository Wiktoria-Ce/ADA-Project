# High incomes, high prices: where does money go further?

Wiktoria Cichowska, Advanced Data Analytics, HEC Lausanne, Autumn 2026

I compare the purchasing power of modelled households in **36 countries**
in **2023**. I look at three households: a single adult at the
average wage, a one-earner couple with two children and a two-earner
couple with two children.

## Research questions

1. **RQ1:** How much do living costs change the ranking of countries by
   income?
2. **RQ2:** Does the ranking depend on the type of household?
3. **RQ3:** Which countries share similar financial profiles when both
   purchasing power and relative prices (food, housing, transport) are
   considered?
4. **RQ4:** Can the purchasing power of a single person predict the
   purchasing power of families in the same country? **RQ4a:** Do
   relative prices improve this prediction?

## Main results

- High incomes mostly come with high prices (r = 0.94). Taking prices
  into account narrows the gaps between countries and moves some
  countries by up to seven places for singles (RQ1).
- Rankings are very similar for the three households; the few changes
  come from differences in modelled net income (RQ2).
- The countries can be divided into three broad profiles (the cluster
  structure is weak): high purchasing power
  with a US-like price structure; middle purchasing power with
  relatively expensive transport; lower purchasing power with
  relatively cheap housing and relatively expensive food (RQ3). The
  profiles are the same for all households with my main weighting, but
  not when purchasing power gets as much weight as the three prices.
- Single purchasing power predicts family purchasing power very well
  out of sample (R² 0.93 and 0.985), but a simple rule (median ratio
  times single purchasing power) does just as well. The family-to-single
  ratio (FPPR) is hardly predictable, and relative prices give no
  consistent improvement (RQ4, RQ4a).
- The rankings and the RQ4 answer are robust to the income series and
  the PPP choice. The OECD and Eurostat income series for 2023 both
  come from OECD models, so comparing them is not an independent
  validation. The borders between clusters and
  any comparison between households depend more on my choices
  (notebook 08). Swiss and Dutch purchasing power is overstated, because
  OECD take-home pay does not subtract compulsory pension-fund and
  health insurance payments (an approximate test is in notebook 08).
- Extension (notebook 10): in the 29 countries with Eurostat data,
  more purchasing power goes with less severe material and social
  deprivation, but the link is moderate (Spearman rho -0.43 for
  singles, -0.39 and -0.42 for families). Poland, for example, ranks
  below Spain and Italy in purchasing power but has less deprivation.

## Project map

| Folder | What I keep here |
| :--- | :--- |
| `notebooks/` | The nine numbered stages of my analysis and a small extension (10) |
| `src/` | Functions I reuse in the notebooks |
| `data/raw/` | The five original CSV files, unchanged; `extension/` has the deprivation file for notebook 10 |
| `data/cleaned/` | Harmonised income and country-input tables |
| `data/processed/` | Master dataset, analysis dataset and clusters |
| `reports/audit/` | File hashes and my data checks |
| `docs/` | Data dictionary, source decisions and my AI use record |
| `outputs/figures/` | All figures (PNG and PDF); `report/` has Figures 1–9 |
| `outputs/tables/` | All result tables (CSV) |
| `report/` | Paper (`ADA_Project_Report_Wiktoria_Cichowska.pdf`), LaTeX source, bibliography, figures and the tables written by notebook 09 |
| `presentation/` | Recorded presentation of the project (`ADA_Project_Video_Wiktoria_Cichowska.mp4`, 13 minutes) |

## Workflow

| Notebook | What it does |
| :--- | :--- |
| `01_data_inspection` | Looks at the raw files: size, years, coverage |
| `02_data_cleaning` | Harmonises country codes, scenarios and units |
| `03_data_merging` | Builds and verifies the master dataset |
| `04_feature_engineering` | Purchasing power, relative prices, FPPR, ranks |
| `05_exploratory_analysis` | Distributions, rankings, correlations (RQ1, RQ2) |
| `06_clustering` | K-means, Ward and PCA (RQ3) |
| `07_prediction` | Leave-one-out prediction (RQ4, RQ4a) |
| `08_robustness` | One-at-a-time robustness tests |
| `09_report_figures` | Report figures (PDFs also copied to `report/figures/`) and the four report tables |
| `10_extension_deprivation` | Extension: purchasing power against severe deprivation (29 countries, Figure 10) |

## How to run it

1. Install the packages in `requirements.txt` (Nuvolos already has them).
2. Open the notebooks from `notebooks/` and run them in order, each from
   top to bottom in a fresh kernel. Every notebook finds the project
   folder by itself; apart from the raw data, each one reads only files
   written by the earlier notebooks.
3. Or, from the `notebooks/` folder:
   `jupyter nbconvert --to notebook --execute --inplace 0*.ipynb 10*.ipynb`

K-means uses a fixed seed (42), so the results are the same on every
run; other seeds are tested in notebook 08.

## Run on Nuvolos

On 26 December 2026 notebooks 01–09 were run on Nuvolos one after the
other, each in a fresh kernel
(Python 3.12.12, 1 CU instance), starting with empty `report/figures`
and `report/tables`. All of them finished without errors. The report
tables were byte-identical to my local run, and all other result
tables were the same up to floating-point rounding (largest relative
difference 1e-8).

| Notebook | Time (s) |
| :--- | ---: |
| 01_data_inspection | 6.5 |
| 02_data_cleaning | 5.8 |
| 03_data_merging | 3.6 |
| 04_feature_engineering | 3.7 |
| 05_exploratory_analysis | 11.7 |
| 06_clustering | 12.0 |
| 07_prediction | 9.7 |
| 08_robustness | 14.1 |
| 09_report_figures | 4.0 |
| **Total** | **71.0** |

The times include starting the kernel. No resource beyond the course
workspace is needed. Notebook 10 (the extension) was added after this
run and takes a few seconds.

On 27 December 2026 the setup cells and some texts were shortened, with
no change to the methods. All ten notebooks were then run again from
start to end in a clean Python 3.12 environment with the package
versions in `requirements.txt` (not on Nuvolos). The report tables were
byte-identical and all other numbers were the same up to floating-point
rounding.

## Data sources

| Data | Source |
| :--- | :--- |
| Net and gross income of the three households | OECD Taxing Wages (31 countries); Eurostat `earn_nt_net` (BGR, CYP, HRV, MLT, ROU) |
| Consumption PPP and price levels | OECD Purchasing Power Parities |
| Exchange rates and second PPP series | OECD National Accounts, Table 4 (exchange rates from IMF International Financial Statistics) |
| Severe material and social deprivation rate, 2023 (extension only) | Eurostat `ilc_mdsd11` (29 countries), downloaded 26 December 2026 |

Links (OECD Data Explorer and Eurostat data browser):
- OECD Taxing Wages, country tables (`DSD_TAX_WAGES_COU@DF_TW_COU`):
  https://data-explorer.oecd.org/vis?df[ds]=dsDisseminateFinalDMZ&df[id]=DSD_TAX_WAGES_COU%40DF_TW_COU&df[ag]=OECD.CTP.TPS
- OECD price levels (`DSD_PPP@DF_PPP_CPL`):
  https://data-explorer.oecd.org/vis?df[ds]=dsDisseminateFinalDMZ&df[id]=DSD_PPP%40DF_PPP_CPL&df[ag]=OECD.SDD.TPS
- OECD detailed PPPs (`DSD_PPP@DF_PPP_PPP`):
  https://data-explorer.oecd.org/vis?df[ds]=dsDisseminateFinalDMZ&df[id]=DSD_PPP%40DF_PPP_PPP&df[ag]=OECD.SDD.TPS
- OECD National Accounts Table 4 (`DSD_NAMAIN10@DF_TABLE4`):
  https://data-explorer.oecd.org/vis?df[ds]=dsDisseminateFinalDMZ&df[id]=DSD_NAMAIN10%40DF_TABLE4&df[ag]=OECD.SDD.NAD
- Eurostat net earnings (`earn_nt_net`):
  https://ec.europa.eu/eurostat/databrowser/view/earn_nt_net/default/table
- Eurostat severe material and social deprivation (`ilc_mdsd11`):
  https://ec.europa.eu/eurostat/databrowser/view/ilc_mdsd11/default/table

The parameters for the Swiss and Dutch compulsory payments test
(notebook 08) are typed into `src/robustness.py` from the country
chapters of OECD, *Taxing Wages 2024* (Switzerland, section 5.3;
Netherlands, section 2.1); no extra data file is used.

The file names and SHA-256 hashes of the downloads are in
`reports/audit/manifest.json`. My source decisions (Bulgarian PPP,
Swiss PPP revision, OECD vs Eurostat income) are in
`docs/SOURCE_DECISIONS.txt`.

**Reuse terms.** Eurostat: reuse of statistical data is authorised
provided the source is acknowledged, unless an individual notice says
otherwise (https://ec.europa.eu/eurostat/help/copyright-notice). OECD:
data may be reused with attribution unless other terms or third-party
rights apply (https://www.oecd.org/en/about/terms-conditions.html). The
exchange rates come from the IMF via OECD. IMF statistical data may be
reused with attribution, unaltered, and with any transformation stated
(https://www.imf.org/en/About/copyright-and-terms): Source:
International Monetary Fund, International Financial Statistics (via
OECD National Accounts Table 4); I only divide incomes by them. Source: OECD,
Eurostat and IMF (exchange rates), data downloaded on 8 December 2026
(2023 values; later releases may be revised).

**Materials in the project video.** Flags: flag-icons 7.10.0 (MIT).
Map: world-atlas 2.0.2, based on Natural Earth (public domain), drawn
with d3-geo, d3-array and topojson-client (ISC). Font: Archivo (SIL
Open Font License). The background sound is generated by code, without
samples.

## AI use

I used AI tools (ChatGPT, OpenAI Codex, Claude and NotebookLM, and for the
video sound Chatterbox TTS, DeepFilterNet3 and Whisper) and declare
them in `docs/AI_USE.txt`. Most of the code was written by AI at my
request, and Claude drafted the texts in the notebooks and this README.
ChatGPT also audited the project in December 2026. Each code file starts
with a short note that names the tool and my request, and `docs/ai_usage_log.md` lists
every task with its date, the checks made and my decisions.

## Limitations

The households are modelled at the average wage, so they are not real
families. One consumption PPP is used for all households. Compulsory
payments to private funds are not subtracted, except in the Swiss and
Dutch test. With 36
countries, all results are descriptive and not causal.
