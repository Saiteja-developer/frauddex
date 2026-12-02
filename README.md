# FraudDex: Smart Healthcare Insurance Fraud Detection

A hybrid fraud detection system for health insurance claims. Editable rules and a contest of machine-learning models work together, every result comes with a plain-language reason, and a web app lets analysts score claims, keep patient records and record decisions.

Major project, GRIET (Gokaraju Rangaraju Institute of Engineering and Technology), Hyderabad, Batch A9 (Group GR22).
Team: Ankur Sai Teja, Rajashekar Jadi, S Aditya, Veeraj Thota. Guide: V Lakshmi.

## Status

| Phase | What it adds | State |
|---|---|---|
| 1 | Models, rules, training on the files in `data/`, terminal demo with tables and graphs | Done |
| 2 | SQLite database, sign-in with Analyst and Administrator roles, web app, patient records, analyst decisions, claim reports, history rules, rule editor, audit log | Done |
| 3 | Reading zip, PDF and scanned files | Planned |
| 4 | AI image check, RAG explanations, rule proposals approved by an analyst | Planned |

## How it works

### System architecture

![FraudDex system architecture](docs/FraudDex_System_Architecture.png)

### Process flow of one claim

![FraudDex process flow of one claim](docs/_FraudDex_Process_Logic.png)

*These diagrams show the full target design. Document reading, scanned files, the AI image check and RAG explanations are Phase 3 and 4 and are not built yet (see Status above).*

```
claim (typed in, or a CSV file)
   |
   +--> features ------> ML models (blend of the best from a 14-model contest) --> probability
   |
   +--> rules  --------> claim rules + provider rules + history rules ----------> rule score
   |
   +--> risk score = (1 - rule weight) x probability + rule weight x rule score
                          |
                          +--> flagged or not, with the reasons (rules that fired, features that pushed the score)
                                    |
                                    +--> analyst reviews, records a decision, downloads a report
```

1. Fraud patterns are written as plain rules (for example `amt_sum > p95`) and can be edited without touching code. There are 69 rules in three sets:
   - **Provider rules (45):** one provider's pattern across all its claims.
   - **Claim rules (12):** one claim on its own.
   - **History rules (12, 11 switched on):** a claim compared with the claims already saved, such as a duplicate, a patient with many claims at many providers, or a provider billing far above its usual.
2. Fourteen machine-learning models from the surveyed papers, plus four anomaly detectors, are compared on cases they never saw. The best are blended into a champion.
3. The model probability and the rule score are combined into one risk score. History rules only add to the rule score; the model never sees them.
4. Fields decided after review (approved amount, claim status) are removed from the inputs, because they would leak the answer.

## The web app

Start it with `python run.py app`. The first time, you create the first Administrator account. After that everyone signs in.

| Page | Who | What it does |
|---|---|---|
| Overview, Model results | Analyst, Administrator | How the models and rules performed |
| Rules | Analyst, Administrator | Read every rule (provider, claim and history) and how it performed |
| Case explorer | Analyst, Administrator | Look through held-out cases and why each was flagged |
| Score a claim | Analyst, Administrator | Type in a claim or upload a CSV. With a Patient ID or Provider ID, history rules also run, and the claim can be saved |
| Patient records | Analyst, Administrator | Search patients, see past claims, record decisions, download a patient CSV or a claim report |
| Rule editor | Administrator | Change, add, switch off or restore rules, with a backup on every save |
| Models & training | Administrator | Train and choose models |
| Users, Audit log | Administrator | Manage accounts and see who did what (patient names are never written to the log) |

Patient data lives in a local SQLite file under `test/` and is never committed to Git.

## Quick start (Windows PowerShell)

```
python -m pip install -r requirements.txt
python make_folders.py
```

Put your own training files in `data/` (see `data/README.md`), then:

```
python run.py check              what is installed
python run.py scan               what the system found in data/
python run.py train --quick      train (a few minutes); drop --quick for the full run
python run.py demo --pause       walk through how the models and rules work
python run.py initdb             create the claims database and list its tables
python run.py app                open the web app
```

Reports with every table and chart are saved to `models/registry/<name>/report.html`.

After you edit any file in `src/`, stop the app completely (Ctrl+C) and start it again. A browser refresh is not enough.

## Checking that everything works

Each script uses throw-away files, so none of them touches your real data:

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

Each one ends with `ALL ... PASSED`.

## Demo data for the history rules

```
python scripts\seed_demo_history.py --user YOUR_USERNAME            add about 60 labelled DEMO claims
python scripts\seed_demo_history.py --user YOUR_USERNAME --remove   delete them again
```

This writes to the test database only. Every demo ID starts with `DEMO-`. `scripts\calibrate_history.py` shows the evidence behind the history rule weights.

## Data

The datasets are not in this repository. Download them yourself and follow their terms of use:

- Healthcare Provider Fraud Detection Analysis (Kaggle): the Train and Train_* files go in `data/provider/`.
- Healthcare Fraud Detection Dataset, claim-level (Kaggle): `healthcare_fraud_detection.csv` goes in `data/claims/`.

## Results (held-out cases the model never saw)

| Model | Precision | Recall | False alarm rate | F2 | AUC |
|---|---|---|---|---|---|
| Claim model | 0.400 | 0.886 | 0.106 | 0.713 | 0.968 |
| Provider model | 0.464 | 0.874 | 0.104 | 0.743 | 0.949 |

## Limitations

- The claim-level dataset is synthetic and one feature (days between service and claim) does most of the work. The provider model is the more realistic result.
- Precision is around 0.4 to 0.5, so an analyst still reviews the flagged cases. This is a decision-support tool, not an automatic accept or reject system.
- Neither dataset has patient or policy IDs on the claims, so the history rules could not be trained on them. Their weights come from tests on public data (some with provider-level labels used as a stand-in), and they should be reviewed before real use.
- Two history rules (policy age) need a policy start date field that is not built yet, and one (submitted before service) is switched off.
- The web app has not been load-tested. It is a single-machine prototype.
- Do not use real patient data with this project unless you have permission and appropriate safeguards.

## Project layout

```
frauddex-main/
├── app.py            web app entry point
├── run.py            the one command you use
├── config/           settings and editable rules (history rules included)
├── data/             your training files (not in Git)
├── src/
│   ├── features/     turn claims and provider files into model inputs
│   ├── rules/        the rule engine and the default rules
│   ├── modeling/     model contest, blending, scoring
│   ├── training/     training on the files in data/
│   ├── reporting/    terminal demo, charts, HTML reports
│   ├── db/           SQLite tables
│   └── services/     sign-in, records, history, reports, rule editing
├── ui/               web app pages, menu and styling
├── models/           trained models (files not in Git; reports and charts are)
├── test/             database, analyst uploads, outputs (database not in Git)
└── scripts/          environment check, self-tests, demo data
```

## Licence

No licence has been chosen yet. Until one is added, all rights stay with the authors.
