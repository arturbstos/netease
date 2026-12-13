# Predicting Active Users from Early Behavior: Evidence from NetEase Cloud Music

Code for an MSc thesis in Business Analytics at Nova School of Business and Economics. The thesis studies one month of
the content feed of NetEase Cloud Music (Zhang et al. 2020) and answers three questions:

1. What are the characteristics and preferences of active users?
2. How can the platform predict whether a user will be active or inactive from early actions such as clicks, likes and shares?
3. How can the recommender be designed to maximize the number of active users?

Authors: Artur Bastos, Benedikt Kasior, Lu Gan and Luca Illies. Supervisor: Yufei Shen. Work Project, December 2026. This is the version submitted with the thesis on December 13, 2026 (tag
`submission-2026-12-13`).

Every number and chart in the thesis is produced by the notebooks in `notebooks/`. Each notebook shows the results of
the last run on all users, so it can be read without the data.

## Main results

| Result | Value | Notebook | Result file |
|---|---|---|---|
| Return in the next 7 days, AUC on unseen test users (LightGBM) | 0.819 | `02_rq2_prediction` | `10_panel_models.json` |
| Same, scorecard on ten counts | 0.815 | `02_rq2_prediction` | `10_panel_models.json` |
| Clicks in the next 7 days, AUC (LightGBM) | 0.812 | `02_rq2_prediction` | `10_panel_models.json` |
| Users labeled inactive against the others: next-week return | 56.4% against 56.6% | `02_rq2_prediction` | `19_inactive_label.json` |
| Users labeled inactive against the others: next-week clicks per user | 0.14 against 1.33 | `02_rq2_prediction` | `19_inactive_label.json` |
| Gain in clicks from re-ordering each page, observed (platform click rate / pulled toward the creator's record) | +4.3% / +5.7% | `03_rq3_recommender` | `21_observed_rerank.json` |
| Same, estimated with the click model | +2.5% | `03_rq3_recommender` | `21_rerank.json` |
| Share of inactive users with re-ordering and a better first page (cutoff 10%) | 8.72% | `03_rq3_recommender` | `24_policy.json` |

## Contents

| Path | Content |
|---|---|
| `notebooks/` | the eight notebooks of the analysis, run in the order below |
| `src/thesis/` | shared code: paths and settings, the snapshot panel, statistics, the click model and the slow steps |
| `outputs/` | saved results as JSON and CSV, and the charts in `outputs/figures/` |
| `run_all.sh` | runs every notebook from top to bottom |
| `run_heavy.py` | runs the slow steps without the notebooks |

## Notebooks

| Notebook | What it does |
|---|---|
| `01_data` | converts the raw files, audits them, puts the feed position on one scale, explores the data and builds the panel of snapshots |
| `E1_exploration` | checks missing values in every field, the distributions and extreme values of the counts, the numbering of the feed position and which user fields were recorded after the month |
| `02_rq2_prediction` | predicts return and clicks, checks calibration, tests what early actions add, builds and evaluates the inactive label |
| `03_rq3_recommender` | fits the click model, measures the gain from re-ordering cards within a page, relates first-page content to return and simulates the policies |
| `04_rq1_active_users` | describes active users by what they do the following week, their characteristics and their preferences |
| `A1_model_checks` | compares learners and tests user weights, creator features, variety features and a 14-day outcome |
| `A2_segmentation` | clusters users by how they use the feed |
| `05_figures` | draws every chart of the thesis from the saved results |

The notebooks run in the order 01, E1, 02, 03, 04, A1, A2, 05. E1 brings together the exploration behind the decisions of notebook 01, first done in separate scripts during the project, so that each decision can be checked against its evidence. A snapshot is one user on one day the user visited the feed,
with the user's behavior up to that day and what the user did in the seven days after it.

## Where each figure and table of the thesis comes from

The charts are drawn in `05_figures` from the saved results; the file names in `outputs/figures/` follow the chapter
of the thesis. The diagrams (Figures 1.1 and 4.1 to 4.4) are drawn in the thesis document itself.

| Thesis | Computed in | Result file |
|---|---|---|
| Figure 3.1 | `01_data` | `02_daily_activity.csv` |
| Figure 3.2 | `01_data` | `02_first_seen_day.csv` |
| Figure 3.3 | `01_data` | `03_time_to_next_visit.csv` |
| Figure 3.4 | `01_data` | `02_click_rate_by_position.csv` |
| Figure 3.5 | `01_data` | `02_click_rate_by_position_scroll.csv`, `02_scroll_groups.csv` |
| Figure 3.6 | `01_data` | `02_outcome_exposure.csv` |
| Figure 5.1 | `02_rq2_prediction` | `13_roc_curves.csv` |
| Figure 5.2 | `02_rq2_prediction` | `10_panel_models.json` |
| Figure 5.3 | `02_rq2_prediction` | `10_scorecard_correlations.csv` |
| Figure 5.4 | `02_rq2_prediction` | `13_calibration_curve.csv` |
| Figure 5.5 | `02_rq2_prediction` | `18_rq2_robustness.json` |
| Figure 5.6 | `02_rq2_prediction` | `26_history_curve.csv` |
| Figure 5.7 | `02_rq2_prediction` | `19_inactive_label.json` |
| Figure 5.8 | `04_rq1_active_users` | `25_rq1_differences.csv` |
| Figure 5.9 | `A2_segmentation` | `20_cluster_profiles.csv` |
| Figure 5.10 | `03_rq3_recommender` | `21_rerank.json` |
| Figure 5.11 | `03_rq3_recommender` | `23_content_mix.json` |
| Figure 5.12 | `03_rq3_recommender` | `24_policy.json` |
| Table 3.1 | `01_data` | `01_audit.json` |
| Table 3.2 | `01_data` | `01_profile_missingness.csv` |
| Table 4.2 | `02_rq2_prediction` | `10_panel_models.json` (rows of each set) |
| Table 4.3 | `src/thesis/panel.py` | the feature groups (`FEATURE_GROUPS`) |
| Table 4.4 | `02_rq2_prediction` | `10_tuning.json` |
| Table 5.1 | `02_rq2_prediction` | `10_panel_models.json`, `14_bgnbd.json` |
| Table 5.2 | `02_rq2_prediction` | `13_calibration_by_history.csv` |
| Table 5.3 | `02_rq2_prediction` | `19_inactive_label.json` |
| Table 5.4 | `04_rq1_active_users` | `25_rq1_profiles.csv` |
| Table 5.5 | `04_rq1_active_users` | `25_rq1_relative_click_rates.csv` |
| Table 5.6 | `03_rq3_recommender` | `21_observed_rerank.json`, `21_rerank.json` |
| Table 5.7 | `03_rq3_recommender` | `21_observed_rerank.json` |
| Table 5.8 | `03_rq3_recommender` | `24_policy.json` |
| Table 5.9 | `03_rq3_recommender` | `24_policy.json` |

The checks reported in the text are in `A1_model_checks` (learners, user weights, creator and variety features, the
14-day outcome: `11_compare_*.json`, `12_*.json`) and in `03_rq3_recommender` (pages shown sorted or reversed by
chance: `21_reorder_validation.json`). The comparison of the observed and click-model gains on pages whose cards the
click model had all seen is the step `03.gain_gap` of `run_heavy.py` (`21_gain_gap.json`). The correction of return by length of history is the step `02.recalibration_history`
(`13_recalibration_history.json`).

Tables 2.1, 4.1 and 6.1 summarize the literature, the research design and the recommendations, and are not computed.

The extra clicks at the scale of the whole feed and the size of an online test are computed in the last section of
`03_rq3_recommender` (`27_business_case.json`). The thesis applies the gains of test users, 5.65% observed and 2.52%
from the click model (`21_gain_gap.json`), to the 1,966,445 clicks a day of the whole feed on days 16 to 30, which
gives about 111,000 and 50,000 extra clicks a day. The values 114,053 and 87,900 in `27_business_case.json` apply the
gains measured on all users of the data instead.

## Data

The data is not included. It was released for research by NetEase Cloud Music and the Revenue Management and Pricing
(RMP) Section of INFORMS and is subject to the provider's terms, so it is not redistributed here. Members of
the INFORMS RMP Section can download it from the data hosting website of the section, as one compressed file with six
CSV tables (about 6.3 GB unpacked). It covers November 1 to 30, 2019: more than 57 million impressions of content
cards shown to a random sample of 2,085,533 users, with the users' clicks, likes and other actions, and the
characteristics of the users, the cards and their creators. The data is described in

Zhang, Dennis J., Ming Hu, Xiaofei Liu, Yuxiang Wu, and Yong Li. 2020. "NetEase Cloud Music Data." SSRN Working
Paper 3554826. https://doi.org/10.2139/ssrn.3554826

Place the six CSV files, unchanged, in

    data/csv_data/   impression_data.csv, user_demographics.csv, mlog_demographics.csv, mlog_stats.csv,
                     creator_demographics.csv, creator_stats.csv

or point `THESIS_DATA` to any folder that contains `csv_data/`. Derived tables are written to `parquet/` in the same folder.

The raw feed position mixes three ways of numbering the first page. Notebook 01 therefore writes a copy of the
impressions with each card's place counted from 0 on every page (`src/thesis/positions.py`), and every later step
reads that copy.

## Running

Python 3.10 or newer is required, and on macOS `brew install libomp` for LightGBM.

    ./run_all.sh                  # creates .venv, installs the requirements and runs every notebook
    ./run_all.sh --from 03        # starts at a notebook (earlier results must exist)
    ./run_all.sh --only A1        # runs one notebook
    ./run_all.sh --sample 10      # quick test on 10% of users (results get the suffix _s10)

A full run takes about an hour and a half on a laptop. On a Mac, `caffeinate -i ./run_all.sh` keeps it awake.
The results in the thesis come from a full run on a MacBook Air (13-inch, 2025) with an Apple M4 chip and 16 GB of
memory, on macOS with Python 3.13.9 and the package versions in `requirements.txt`. The raw CSV files take about 6.3 GB and the derived tables in `parquet/` about 2.7 GB, so about
10 GB of free disk space is needed.
`THESIS_MEM` (default 8GB) and `THESIS_THREADS` (default 8) set the resources of DuckDB.

The slow steps (model fits, resampling, scans of the impressions) are functions in `src/thesis/heavy/`. A notebook asks
for a step with `ensure("02.models")`, which reads the step's saved results from `outputs/` and runs the step only when
a result is missing. A notebook therefore reruns in seconds once its results exist. The large result files are not in
this repository, so the first run computes them.

    python run_heavy.py                   # every step whose results are missing
    python run_heavy.py --force 02.label  # recomputes a step even if its results are saved
    python run_heavy.py --list            # every step and whether its results are saved

Results are not recomputed when the code or the data changes. Use `--force` after a change, also for the steps that
read the changed results.

## Reproducibility

Users are assigned to the training, validation and test sets by an md5 hash of the user id. Every random step has a
fixed seed, ties in every ordering are broken by a row id, and every query that feeds a model has a full `ORDER BY`.
Package versions are pinned in `requirements.txt`.

## License

The code is released under the MIT License (see `LICENSE`). The data is not covered by it and remains subject to the
provider's terms.

## Citation

Bastos, A., Kasior, B., Gan, L., and Illies, L. (2026). Predicting Active Users from Early Behavior: Evidence from
NetEase Cloud Music. Work Project, Master's in Business Analytics, Nova School of Business and Economics.
https://github.com/arturbstos/netease

## Reference

Zhang, D. J., Hu, M., Liu, X., Wu, Y., and Li, Y. (2020). NetEase Cloud Music Data. Available at SSRN 3554826.
