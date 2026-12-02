**Generated:** 12/2/2026, 7:16:28 PM
**Root Path:** `c:\Users\HP\Downloads\frauddex2`

```
└── 📁 frauddex-main
    ├── 📁 .streamlit
    │   └── ⚙️ config.toml
    ├── 📁 catboost_info
    │   ├── 📁 learn
    │   │   └── 📄 events.out.tfevents
    │   ├── ⚙️ catboost_training.json
    │   ├── 📄 learn_error.tsv
    │   └── 📄 time_left.tsv
    ├── 📁 config
    │   └── ⚙️ settings.json
    ├── 📁 data
    │   ├── 📁 claims
    │   │   └── 📄 healthcare_fraud_detection.csv
    │   ├── 📁 provider
    │   │   ├── 📄 Train-1542865627584.csv
    │   │   ├── 📄 Train_Beneficiarydata-1542865627584.csv
    │   │   ├── 📄 Train_Inpatientdata-1542865627584.csv
    │   │   └── 📄 Train_Outpatientdata-1542865627584.csv
    │   ├── ⚙️ .gitkeep
    │   └── 📝 README.md
    ├── 📁 models
    │   ├── 📁 ocr
    │   ├── 📁 rag
    │   └── 📁 registry
    │       ├── 📁 claim_default
    │       │   ├── 📁 figures
    │       │   │   ├── 🖼️ 01_leaderboard.png
    │       │   │   ├── 🖼️ 02_curves.png
    │       │   │   ├── 🖼️ 03_confusion.png
    │       │   │   ├── 🖼️ 04_threshold.png
    │       │   │   ├── 🖼️ 05_score_distribution.png
    │       │   │   ├── 🖼️ 06_calibration.png
    │       │   │   ├── 🖼️ 07_importance.png
    │       │   │   └── 🖼️ 08_rule_lift.png
    │       │   ├── 📦 discovery_sample.csv.gz
    │       │   ├── 📄 feature_importance.csv
    │       │   ├── 📄 leaderboard.csv
    │       │   ├── ⚙️ meta.json
    │       │   ├── 📄 model.joblib
    │       │   ├── 🌐 report.html
    │       │   ├── 📄 rule_stats.csv
    │       │   └── 📄 test_predictions.csv
    │       ├── 📁 provider_default
    │       │   ├── 📁 figures
    │       │   │   ├── 🖼️ 01_leaderboard.png
    │       │   │   ├── 🖼️ 02_curves.png
    │       │   │   ├── 🖼️ 03_confusion.png
    │       │   │   ├── 🖼️ 04_threshold.png
    │       │   │   ├── 🖼️ 05_score_distribution.png
    │       │   │   ├── 🖼️ 06_calibration.png
    │       │   │   ├── 🖼️ 07_importance.png
    │       │   │   └── 🖼️ 08_rule_lift.png
    │       │   ├── 📦 discovery_sample.csv.gz
    │       │   ├── 📄 feature_importance.csv
    │       │   ├── 📄 leaderboard.csv
    │       │   ├── ⚙️ meta.json
    │       │   ├── 📄 model.joblib
    │       │   ├── 🌐 report.html
    │       │   ├── 📄 rule_stats.csv
    │       │   └── 📄 test_predictions.csv
    │       ├── ⚙️ .gitkeep
    │       └── ⚙️ active.json
    ├── 📁 scripts
    │   ├── 🐍 calibrate_history.py
    │   ├── 🐍 check_env.py
    │   ├── 🐍 seed_demo_history.py
    │   ├── 🐍 selftest.py
    │   ├── 🐍 selftest_admin.py
    │   ├── 🐍 selftest_app.py
    │   ├── 🐍 selftest_db.py
    │   ├── 🐍 selftest_decisions.py
    │   ├── 🐍 selftest_demo_seed.py
    │   ├── 🐍 selftest_history.py
    │   ├── 🐍 selftest_history_rules.py
    │   ├── 🐍 selftest_history_scoring.py
    │   ├── 🐍 selftest_lookup.py
    │   ├── 🐍 selftest_records.py
    │   ├── 🐍 selftest_reports.py
    │   ├── 🐍 show_decisions.py
    │   └── 🐍 train_job.py
    ├── 📁 src
    │   ├── 📁 db
    │   │   ├── 🐍 __init__.py
    │   │   ├── 🐍 connection.py
    │   │   └── 📄 schema.sql
    │   ├── 📁 features
    │   │   ├── 🐍 __init__.py
    │   │   ├── 🐍 claim_features.py
    │   │   ├── 🐍 prep.py
    │   │   └── 🐍 provider_features.py
    │   ├── 📁 modeling
    │   │   ├── 🐍 __init__.py
    │   │   ├── 🐍 anomaly.py
    │   │   ├── 🐍 imbalance.py
    │   │   ├── 🐍 model_zoo.py
    │   │   ├── 🐍 pipeline.py
    │   │   ├── 🐍 registry.py
    │   │   └── 🐍 trainer.py
    │   ├── 📁 reporting
    │   │   ├── 🐍 __init__.py
    │   │   ├── 🐍 demo.py
    │   │   ├── 🐍 report.py
    │   │   ├── 🐍 terminal.py
    │   │   └── 🐍 viz.py
    │   ├── 📁 rules
    │   │   ├── 🐍 __init__.py
    │   │   ├── 🐍 default_rules.py
    │   │   └── 🐍 engine.py
    │   ├── 📁 services
    │   │   ├── 🐍 __init__.py
    │   │   ├── 🐍 audit.py
    │   │   ├── 🐍 auth.py
    │   │   ├── 🐍 cases.py
    │   │   ├── 🐍 catalog.py
    │   │   ├── 🐍 explain.py
    │   │   ├── 🐍 history.py
    │   │   ├── 🐍 modelmgr.py
    │   │   ├── 🐍 records.py
    │   │   ├── 🐍 reports.py
    │   │   ├── 🐍 rulebook.py
    │   │   ├── 🐍 ruleedit.py
    │   │   ├── 🐍 scoring.py
    │   │   ├── 🐍 store.py
    │   │   └── 🐍 training.py
    │   ├── 📁 training
    │   │   ├── 🐍 __init__.py
    │   │   ├── 🐍 datasets.py
    │   │   ├── 🐍 train_claim.py
    │   │   ├── 🐍 train_custom.py
    │   │   └── 🐍 train_provider.py
    │   ├── 🐍 __init__.py
    │   └── 🐍 config.py
    ├── 📁 test
    │   ├── 📁 cases
    │   ├── 📁 outputs
    │   │   ├── 📁 demo
    │   │   │   ├── 🖼️ claim_1_class_balance.png
    │   │   │   ├── 🖼️ claim_2_rule_lift.png
    │   │   │   ├── 🖼️ claim_3_model_contest.png
    │   │   │   ├── 🖼️ claim_4_confusion.png
    │   │   │   ├── 🖼️ claim_4_curves.png
    │   │   │   ├── 🖼️ claim_4_score_split.png
    │   │   │   ├── 🖼️ claim_4_threshold.png
    │   │   │   ├── 🖼️ claim_5_importance.png
    │   │   │   ├── 🖼️ claim_6_case1_why.png
    │   │   │   ├── 🖼️ provider_1_class_balance.png
    │   │   │   ├── 🖼️ provider_2_rule_lift.png
    │   │   │   ├── 🖼️ provider_3_model_contest.png
    │   │   │   ├── 🖼️ provider_4_confusion.png
    │   │   │   ├── 🖼️ provider_4_curves.png
    │   │   │   ├── 🖼️ provider_4_score_split.png
    │   │   │   ├── 🖼️ provider_4_threshold.png
    │   │   │   ├── 🖼️ provider_5_importance.png
    │   │   │   └── 🖼️ provider_6_case1_why.png
    │   │   ├── 📁 forensics
    │   │   ├── ⚙️ .gitkeep
    │   │   ├── 📄 history_calibration.csv
    │   │   ├── ⚙️ train_job.json
    │   │   └── 📄 train_log.txt
    │   ├── 📁 processed
    │   │   └── ⚙️ .gitkeep
    │   ├── 📁 retrieval
    │   ├── 📁 samples
    │   ├── 📄 frauddex.db
    │   └── 📄 frauddex_users.db
    ├── 📁 ui
    │   ├── 📁 assets
    │   │   └── 🖼️ logo.svg
    │   ├── 📁 pages
    │   │   ├── 🐍 account.py
    │   │   ├── 🐍 audit_log.py
    │   │   ├── 🐍 case_explorer.py
    │   │   ├── 🐍 model_results.py
    │   │   ├── 🐍 models_training.py
    │   │   ├── 🐍 overview.py
    │   │   ├── 🐍 patient_records.py
    │   │   ├── 🐍 rule_editor.py
    │   │   ├── 🐍 rules_view.py
    │   │   ├── 🐍 score_claim.py
    │   │   └── 🐍 users.py
    │   ├── 🐍 __init__.py
    │   ├── 🐍 nav.py
    │   ├── 🐍 session.py
    │   └── 🐍 styles.py
    ├── ⚙️ .gitattributes
    ├── ⚙️ .gitignore
    ├── 📝 README.md
    ├── 🐍 app.py
    ├── 🐍 make_folders.py
    ├── 🐍 make_ui_folders.py
    ├── 📄 requirements.txt
    └── 🐍 run.py
```

---

_Generated by FileTree Pro Extension_
