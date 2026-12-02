# FraudDex: Smart Healthcare Insurance Fraud Detection

FraudDex is a hybrid fraud detection system for health insurance claims. It combines a library of editable rules with a blend of machine-learning models, explains every result in plain language, and provides a web application in which analysts score claims, maintain patient records and record decisions.

**Institution:** Gokaraju Rangaraju Institute of Engineering and Technology (GRIET), Hyderabad. Major project, Batch A9 (Group GR22).
**Team:** Ankur Sai Teja, Rajashekar Jadi, S Aditya, Veeraj Thota.
**Guide:** V Lakshmi.

## Project status

| Phase | Scope | Status |
|---|---|---|
| 1 | Models, rules, training on the files in `data/`, terminal demonstration with tables and charts | Complete |
| 2 | SQLite database, sign-in with Analyst and Administrator roles, web application, patient records, analyst decisions, claim reports, history rules, rule editor, audit log | Complete |
| 3 | Reading of zip, PDF and scanned files | Planned |
| 4 | AI image check, RAG-based explanations, rule proposals approved by an analyst | Planned |

### What works today

- **Training.** A contest of 14 machine-learning models and 4 anomaly detectors on claim-level and provider-level data. The strongest models are blended into a single champion for each level.
- **Rules.** 69 rules in three sets (provider, claim and history), each readable on its own. An Administrator can edit, disable and restore them, and every save keeps a backup.
- **Scoring.** A claim can be entered manually or uploaded as a CSV file. Each result carries a risk score, a flag decision and the reasons behind it.
- **Records.** Scored claims are saved against a patient. History rules compare each new claim with the claims already saved, for example to detect duplicates or a patient claiming at many providers in a short period.
- **Review.** Analysts record decisions on flagged claims and download a claim report or a patient CSV. An audit log records administrative actions.

### Not yet built

Reading of zip, PDF and scanned files, the AI image check, RAG-based explanations and analyst-approved rule proposals (Phases 3 and 4).

## How it works

### System architecture

![FraudDex system architecture](docs/FraudDex_System_Architecture.png)

### Process flow of one claim

![FraudDex process flow of one claim](docs/_FraudDex_Process_Logic.png)

*These diagrams show the full target design. Document reading, scanned files, the AI image check and RAG-based explanations belong to Phases 3 and 4 and are not part of the current build.*

### Scoring in the current build

```
claim (entered manually, or uploaded as CSV)
   |
   +--> features ------> ML models (blend of the best from a 14-model contest) --> probability
   |
   +--> rules  --------> claim rules + provider rules + history rules ----------> rule score
   |
   +--> risk score = (1 - rule weight) x probability + rule weight x rule score
                          |
                          +--> flag decision, with the reasons (rules fired, features that raised the score)
                                    |
                                    +--> analyst review, recorded decision, downloadable report
```

1. **Rules.** Fraud patterns are written as plain conditions (for example `amt_sum > p95`) and can be changed without editing code. The library contains 69 rules in three sets:
   - *Provider rules (45):* patterns in one provider's claims taken together.
   - *Claim rules (12):* patterns within a single claim.
   - *History rules (12, of which 11 are switched on):* a claim compared with the claims already saved, such as duplicates, repeated claims by one patient, or a provider billing well above its usual level.
2. **Models.** Fourteen machine-learning models from the surveyed literature and four anomaly detectors are compared on cases withheld from training. The strongest five are blended into the champion model.
3. **Fusion.** The model probability and the rule score are combined into one risk score. History rules contribute only to the rule score; the models never receive them as input.
4. **Leakage control.** Fields that are decided after review (approved amount, claim status) are removed from the model inputs, because they would reveal the outcome.

## The web application

Start the application with `python run.py app`. On first use, the application asks for the first Administrator account. All later users sign in with the accounts that an Administrator creates.

| Page | Available to | Purpose |
|---|---|---|
| Overview, Model results | Analyst, Administrator | Performance of the models and rules |
| Rules | Analyst, Administrator | Every rule (provider, claim and history) with its measured performance |
| Case explorer | Analyst, Administrator | Held-out cases and the reasons each one was flagged |
| Score a claim | Analyst, Administrator | Manual entry or CSV upload. When a Patient ID or Provider ID is supplied, the history rules also run and the claim can be saved |
| Patient records | Analyst, Administrator | Patient search, past claims, decisions, patient CSV and claim report downloads |
| Rule editor | Administrator | Edit, add, disable or restore rules, with a backup on every save |
| Models & training | Administrator | Train models and choose the active model |
| Users, Audit log | Administrator | Account management and a record of administrative actions |

### Security and privacy

- Accounts are protected by hashed passwords, a minimum password length, a lock-out after repeated failed sign-ins and an automatic session timeout. The limits are set in `config/settings.json`.
- The audit log never contains patient names or free-text reasons.
- CSV exports neutralise spreadsheet formula injection, and the HTML claim report escapes all entered text.
- Patient data is stored in a local SQLite file under `test/` and is excluded from version control.

## Installation and usage

Requirements: Python 3.10 or later. The commands below are for Windows PowerShell.

```
python -m pip install -r requirements.txt
python make_folders.py
```

Place the training files in `data/` (see `data/README.md`), then run:

```
python run.py check              list the installed libraries
python run.py scan               list what was found in data/
python run.py train --quick      train (a few minutes); omit --quick for the full run
python run.py demo --pause       step through how the models and rules work
python run.py initdb             create the claims database and list its tables
python run.py app                start the web application
```

A report with every table and chart is written to `models/registry/<name>/report.html`.

After any change to a file in `src/`, stop the application (Ctrl+C) and start it again. Reloading the browser page does not reload the model code.

## Testing

The test scripts use temporary databases and do not modify project data. Each ends with `ALL ... PASSED` when every check succeeds.

```
python scripts\selftest.py
python scripts\selftest_db.py
python scripts\selftest_records.py
python scripts\selftest_lookup.py
python scripts\selftest_decisions.py
python scripts\selftest_admin.py
python scripts\selftest_app.py
python scripts\selftest_history.py
python scripts\selftest_history_scoring.py
python scripts\selftest_history_rules.py
python scripts\selftest_reports.py
python scripts\selftest_demo_seed.py
```

### Demonstration data for the history rules

```
python scripts\seed_demo_history.py --user USERNAME            add about 60 labelled demonstration claims
python scripts\seed_demo_history.py --user USERNAME --remove   delete them
```

The script writes to the test database only. Every demonstration ID begins with `DEMO-`. The script `scripts\calibrate_history.py` reproduces the evidence behind the history rule weights.

## Data

The datasets are not included in this repository. Download them separately and follow their terms of use:

- *Healthcare Provider Fraud Detection Analysis* (Kaggle): place the `Train` and `Train_*` files in `data/provider/`.
- *Healthcare Fraud Detection Dataset*, claim level (Kaggle): place `healthcare_fraud_detection.csv` in `data/claims/`.

## Results

Measured on held-out cases that the models never saw during training.

| Model | Precision | Recall | False alarm rate | F2 | AUC |
|---|---|---|---|---|---|
| Claim model | 0.400 | 0.886 | 0.106 | 0.713 | 0.968 |
| Provider model | 0.464 | 0.874 | 0.104 | 0.743 | 0.949 |

## Limitations

- The claim-level dataset is synthetic, and one feature (days between service and claim) accounts for much of its predictive power. The provider-level result is the more realistic of the two.
- Precision is between 0.4 and 0.5, so an analyst must still review flagged claims. FraudDex supports decisions; it does not accept or reject claims automatically.
- Neither dataset records patient or policy identifiers on its claims, so the history rules could not be trained on them. Their weights are based on tests with public data, in part using provider-level labels as a stand-in, and should be reviewed before any real-world use.
- Two history rules (policy age) require a policy start date that the application does not yet collect. One rule (submission before service) is switched off.
- The application is a single-machine prototype and has not been load-tested.
- Real patient data must not be used with this project without permission and appropriate safeguards.

## Repository layout

```
frauddex-main/
├── app.py            web application entry point
├── run.py            command-line entry point
├── config/           settings and editable rules (history rules included)
├── data/             training files (not in Git)
├── src/
│   ├── features/     conversion of claims and provider files into model inputs
│   ├── rules/        rule engine and default rules
│   ├── modeling/     model contest, blending and scoring
│   ├── training/     training on the files in data/
│   ├── reporting/    terminal demonstration, charts, HTML reports
│   ├── db/           SQLite schema
│   └── services/     sign-in, records, history, reports and rule editing
├── ui/               web application pages, menu and styling
├── models/           trained models (model files not in Git; reports and charts are)
├── test/             database, analyst uploads and outputs (database not in Git)
└── scripts/          environment check, self-tests and demonstration data
```

## Licence

No licence has been chosen yet. Until one is added, all rights remain with the authors.
