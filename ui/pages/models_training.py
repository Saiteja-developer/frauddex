"""Models & training: see the training data, train in the background, choose the active model, delete models.  Administrators only."""
from datetime import datetime

import streamlit as st

from src.modeling import registry
from src.services import catalog, modelmgr, training
from ui import session, styles

user = session.require("admin")

st.title("Models & training")

# ---------------------------------------------------------------- 1. data
st.subheader("1. Training data")
srcs = training.sources()
if not srcs:
    st.warning("The data folder is empty. Put the Kaggle files in the data folder (see data/README.md), then reload this page.")
else:
    st.dataframe([{"Kind": s.kind, "Name": s.name, "Files": len(s.files), "Label column": s.label or "-", "Note": s.note} for s in srcs], hide_index=True)
    st.caption("Only provider, claim and custom files can be trained now. Documents and images are for a later phase.")

# ---------------------------------------------------------------- 2. train
st.subheader("2. Train")
st.write("Training runs in the background, so you can keep using the other pages. It uses the current rules. "
         "A quick run takes about a minute per dataset; a full run takes several minutes.")
st.warning("A run replaces the models with the same names (claim_default, provider_default). "
           "A quick run gives weaker trial models, so use Full unless you are only testing.")
RUN_TYPES = {"quick": ":material/bolt:  Quick (fewer trees, for a trial)", "full": ":material/workspace_premium:  Full (best results)"}
quick = st.radio("Run type", list(RUN_TYPES), format_func=RUN_TYPES.get, horizontal=True) == "quick"
status = training.status()
running = status["state"] == "running"
can_train = any(s.kind in training.TRAINABLE for s in srcs)
if st.button("Start training", disabled=running or not can_train):
    try:
        training.start(user, quick)
    except ValueError as e:
        st.error(str(e))
    else:
        st.rerun()


@st.fragment(run_every=3 if running else None)
def live():
    s = training.status()
    started = datetime.fromisoformat(s["started"]) if s.get("started") else None
    mins = (datetime.now() - started).total_seconds() / 60 if started else 0
    if s["state"] == "running":
        st.info(f"Training is running ({mins:.1f} minutes so far, started by {s.get('by', '?')}). This updates by itself.")
    elif s["state"] == "finished":
        st.success("Last run finished: " + ", ".join(s.get("trained", [])) + f"  (finished {s.get('ended', '')})")
    elif s["state"] == "failed":
        st.error("The last run failed. The log below shows why.")
    elif s["state"] == "stalled":
        st.warning("The last run stopped unexpectedly (the app may have been closed). You can start a new run.")
    if s["state"] != "idle":
        with st.expander("Training log", expanded=s["state"] in ("running", "failed")):
            st.code(training.log_tail(30) or "(no output yet)")
    if running and s["state"] != "running":
        st.rerun()


live()

# ---------------------------------------------------------------- 3. models
st.subheader("3. Trained models")
models = registry.list_models()
if models.empty:
    st.info("No trained model yet.")
    st.stop()
active = registry.active()
show = models.copy()
show.insert(0, "active", [active.get(l) == n for l, n in zip(show["level"], show["name"])])
st.dataframe(show.drop(columns=["champion"]).round(3), hide_index=True)

c1, c2 = st.columns(2)
with c1:
    st.markdown("**Choose the active model**")
    st.caption("The active model is the one used on Overview, Case explorer and Score a claim.")
    for level in catalog.LEVELS:
        names = models[models["level"] == level]["name"].tolist()
        if not names:
            continue
        cur = catalog.active_name(level)
        pick = st.selectbox(catalog.LEVEL_LABEL[level], names, index=names.index(cur) if cur in names else 0, key=f"act_{level}")
        if pick != cur and st.button(f"Use {pick}", key=f"use_{level}"):
            try:
                modelmgr.set_active(user, level, pick)
            except (ValueError, PermissionError) as e:
                st.error(str(e))
            else:
                st.rerun()
with c2:
    st.markdown("**Delete a model**")
    victim = st.selectbox("Model", models["name"].tolist(), key="del_pick")
    typed = st.text_input("Type the model name to confirm", key="del_confirm")
    if st.button("Delete model", disabled=typed != victim):
        try:
            modelmgr.delete(user, victim)
        except (ValueError, PermissionError) as e:
            st.error(str(e))
        else:
            st.rerun()
styles.disclaimer()