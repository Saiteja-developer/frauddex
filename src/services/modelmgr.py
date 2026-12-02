"""Choosing and deleting trained models (Administrators only)."""
from ..modeling import registry
from . import audit, auth


def set_active(actor, level, name):
    admin = auth.require_admin(actor)
    t = registry.list_models()
    if t.empty or not ((t["name"] == name) & (t["level"] == level)).any():
        raise ValueError("That model does not exist for this level.")
    registry.set_active(level, name)
    audit.log(admin["username"], "model_activated", f"{level}: {name}")


def delete(actor, name):
    admin = auth.require_admin(actor)
    if name in registry.active().values():
        raise ValueError("This model is in use. Choose another active model first.")
    t = registry.list_models()
    if t.empty or name not in set(t["name"]):
        raise ValueError("That model does not exist.")
    registry.delete(name)
    audit.log(admin["username"], "model_deleted", name)