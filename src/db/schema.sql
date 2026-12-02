-- FraudDex claims database (test/frauddex.db).  11 tables.
-- Logins and the audit log are NOT here: they live in test/frauddex_users.db (src/services/store.py).
-- Columns named username / submitted_by / created_by hold plain text copied from that file,
-- because two separate database files cannot share a foreign key.
-- Nothing here stores training data, datasets or model files.

CREATE TABLE IF NOT EXISTS patients (
    patient_id     TEXT PRIMARY KEY,
    name           TEXT NOT NULL,
    policy_number  TEXT NOT NULL UNIQUE,
    created_by     TEXT,
    created_at     TEXT NOT NULL DEFAULT (datetime('now', 'localtime'))
);

CREATE TABLE IF NOT EXISTS providers (
    provider_id  TEXT PRIMARY KEY,
    name         TEXT,
    specialty    TEXT
);

CREATE TABLE IF NOT EXISTS claims (
    claim_id         TEXT PRIMARY KEY,
    patient_id       TEXT NOT NULL REFERENCES patients(patient_id),
    provider_id      TEXT REFERENCES providers(provider_id),
    submission_date  TEXT,
    claim_amount     REAL,
    diagnosis_code   TEXT,
    procedure_code   TEXT,
    input_json       TEXT NOT NULL,            -- every value entered on the form, exactly as scored
    submitted_by     TEXT,
    created_at       TEXT NOT NULL DEFAULT (datetime('now', 'localtime'))
);

CREATE TABLE IF NOT EXISTS uploaded_files (   -- used from Phase 3
    file_id    INTEGER PRIMARY KEY AUTOINCREMENT,
    claim_id   TEXT NOT NULL REFERENCES claims(claim_id),
    file_type  TEXT,
    file_path  TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS image_findings (   -- used from Phase 4
    finding_id  INTEGER PRIMARY KEY AUTOINCREMENT,
    file_id     INTEGER NOT NULL REFERENCES uploaded_files(file_id),
    finding     TEXT,
    confidence  REAL
);

CREATE TABLE IF NOT EXISTS rules (            -- used in Phase 4 for analyst-proposed rules; the live rules stay in config/
    rule_id      TEXT PRIMARY KEY,
    rule_name    TEXT NOT NULL,
    scope        TEXT,
    status       TEXT NOT NULL DEFAULT 'proposed',
    proposed_by  TEXT,
    approved_by  TEXT,
    updated_at   TEXT NOT NULL DEFAULT (datetime('now', 'localtime'))
);

CREATE TABLE IF NOT EXISTS predictions (
    prediction_id   INTEGER PRIMARY KEY AUTOINCREMENT,
    claim_id        TEXT NOT NULL REFERENCES claims(claim_id),
    model_version   TEXT,
    ml_probability  REAL,
    rule_score      REAL,
    final_risk      REAL,
    threshold       REAL,
    flagged         INTEGER NOT NULL DEFAULT 0,
    hard_stop       INTEGER NOT NULL DEFAULT 0,
    created_by      TEXT,
    created_at      TEXT NOT NULL DEFAULT (datetime('now', 'localtime'))
);

CREATE TABLE IF NOT EXISTS rule_flags (       -- rule id and name are copied, because rules are editable and change over time
    prediction_id  INTEGER NOT NULL REFERENCES predictions(prediction_id),
    rule_id        TEXT NOT NULL,
    rule_name      TEXT,
    PRIMARY KEY (prediction_id, rule_id)
);

CREATE TABLE IF NOT EXISTS feature_effects (  -- the model's explanation (occlusion effect), top inputs per prediction
    prediction_id  INTEGER NOT NULL REFERENCES predictions(prediction_id),
    feature_name   TEXT NOT NULL,
    feature_value  REAL,
    effect         REAL,
    PRIMARY KEY (prediction_id, feature_name)
);

CREATE TABLE IF NOT EXISTS explanations (     -- written explanation text, used from Phase 4 (RAG)
    prediction_id     INTEGER PRIMARY KEY REFERENCES predictions(prediction_id),
    explanation_text  TEXT
);

CREATE TABLE IF NOT EXISTS analyst_actions (
    action_id      INTEGER PRIMARY KEY AUTOINCREMENT,
    prediction_id  INTEGER NOT NULL REFERENCES predictions(prediction_id),
    username       TEXT NOT NULL,
    decision       TEXT NOT NULL,
    remarks        TEXT,
    action_date    TEXT NOT NULL DEFAULT (datetime('now', 'localtime'))
);

CREATE INDEX IF NOT EXISTS idx_patients_name     ON patients(name);
CREATE INDEX IF NOT EXISTS idx_claims_patient    ON claims(patient_id);
CREATE INDEX IF NOT EXISTS idx_predictions_claim ON predictions(claim_id);
CREATE INDEX IF NOT EXISTS idx_files_claim       ON uploaded_files(claim_id);
CREATE INDEX IF NOT EXISTS idx_actions_pred      ON analyst_actions(prediction_id);