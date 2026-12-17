"""Service layer for SignalPolicy CRUD operations.

Domain logic that doesn't depend on HTTP concerns. Raises typed exceptions that
the router (or any other caller) maps to its own error format.

Only output codes and response actions can be updated: a policy's ladder cannot be edited in place.
Renaming or dropping a tier would leave every existing signal naming a level the
policy no longer defines, breaking the invariant that `Signal.level` is always
one of its policy's level names. Changing the ladder requires a new policy.
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Any

from pydantic import ValidationError
from sqlalchemy.exc import IntegrityError
from sqlmodel import Session, select

from chap_core.database.base_tables import utc_now
from chap_core.database.signal_tables import Signal, SignalLevel, SignalPolicy, SignalPolicyBase
from chap_core.database.tables import Prediction, PredictionSetup

if TYPE_CHECKING:
    from collections.abc import Sequence

logger = logging.getLogger(__name__)


class SignalPolicyServiceError(Exception):
    """Base exception for SignalPolicy service errors."""


class SignalPolicyNotFoundError(SignalPolicyServiceError):
    """Raised when the referenced SignalPolicy does not exist."""


class InvalidSignalPolicyError(SignalPolicyServiceError):
    """Raised when input fails validation (empty name, no levels, duplicate level names)."""


class SignalPolicyInUseError(SignalPolicyServiceError):
    """Raised when deleting a policy that a setup, prediction or signal still points at."""


def _validate_levels(levels: Sequence[SignalLevel]) -> None:
    """Check that a policy has tiers with distinct, non-empty names."""
    if not levels:
        raise InvalidSignalPolicyError("A signal policy needs at least one level")
    names = [level.name for level in levels]
    if not all(name.strip() for name in names):
        raise InvalidSignalPolicyError("Every signal level needs a name")
    padded = [name for name in names if name != name.strip()]
    if padded:
        raise InvalidSignalPolicyError(f"Signal level names cannot start or end with whitespace, got {padded}")
    duplicates = sorted({name for name in names if names.count(name) > 1})
    if duplicates:
        raise InvalidSignalPolicyError(
            f"Signal level names must be unique within a policy, got duplicates: {duplicates}"
        )


def _validate_output_codes(levels: Sequence[SignalLevel], no_signal_output_code: str) -> None:
    codes = [no_signal_output_code, *(level.output_code for level in levels)]
    if any(not code or code != code.strip() for code in codes):
        raise InvalidSignalPolicyError("Output codes must be non-empty and cannot start or end with whitespace")
    if len(set(codes)) != len(codes):
        raise InvalidSignalPolicyError("Output codes must be unique within a policy, including the no-signal code")


def create_signal_policy(
    session: Session,
    name: str,
    levels: Sequence[SignalLevel | dict[str, Any]],
    no_signal_output_code: str = "0",
) -> SignalPolicy:
    """Create a new SignalPolicy.

    Raises:
        InvalidSignalPolicyError: name or levels fail validation.
    """
    if not name or not name.strip():
        raise InvalidSignalPolicyError("name is required")

    try:
        validated = SignalPolicyBase.model_validate(
            {"name": name, "levels": levels, "no_signal_output_code": no_signal_output_code}
        )
    except ValidationError as e:
        raise InvalidSignalPolicyError(f"Invalid signal policy: {e}") from e
    _validate_levels(validated.levels)
    _validate_output_codes(validated.levels, validated.no_signal_output_code)

    policy = SignalPolicy(
        name=validated.name,
        levels=validated.levels,
        no_signal_output_code=validated.no_signal_output_code,
        created=utc_now(),
    )
    session.add(policy)
    session.commit()
    session.refresh(policy)
    return policy


def get_signal_policy(session: Session, policy_id: int) -> SignalPolicy:
    """Fetch a SignalPolicy by id. Raises SignalPolicyNotFoundError if missing."""
    policy = session.get(SignalPolicy, policy_id)
    if policy is None:
        raise SignalPolicyNotFoundError(f"SignalPolicy {policy_id} not found")
    return policy


def list_signal_policies(session: Session) -> list[SignalPolicy]:
    return list(session.exec(select(SignalPolicy)).all())


def update_signal_policy_codes(
    session: Session,
    policy_id: int,
    level_output_codes: dict[str, str],
    level_response_actions: dict[str, str | None],
    no_signal_output_code: str | None = None,
) -> SignalPolicy:
    """Update codes and actions by level name, validating the complete mapping before saving."""
    policy = get_signal_policy(session, policy_id)
    unknown = (set(level_output_codes) | set(level_response_actions)) - {level.name for level in policy.levels}
    if unknown:
        raise InvalidSignalPolicyError(f"Unknown signal levels: {sorted(unknown)}")
    levels = [
        level.model_copy(
            update={
                "output_code": level_output_codes.get(level.name, level.output_code),
                "response_action": level_response_actions.get(level.name, level.response_action),
            }
        )
        for level in policy.levels
    ]
    no_signal_code = policy.no_signal_output_code if no_signal_output_code is None else no_signal_output_code
    _validate_output_codes(levels, no_signal_code)
    policy.levels = levels
    policy.no_signal_output_code = no_signal_code
    session.add(policy)
    session.commit()
    session.refresh(policy)
    return policy


def delete_signal_policy(session: Session, policy_id: int) -> None:
    """Delete a SignalPolicy.

    Raises:
        SignalPolicyNotFoundError: policy does not exist.
        SignalPolicyInUseError: a setup, prediction or signal still points at the
            policy. A signal's level name only means something against its policy,
            so deleting the policy would leave the signal unreadable.
    """
    policy = get_signal_policy(session, policy_id)

    setup_id = session.exec(select(PredictionSetup.id).where(PredictionSetup.signal_policy_id == policy_id)).first()
    if setup_id is not None:
        raise SignalPolicyInUseError(f"SignalPolicy {policy_id} is still used by prediction setup {setup_id}")

    prediction_id = session.exec(select(Prediction.id).where(Prediction.signal_policy_id == policy_id)).first()
    if prediction_id is not None:
        raise SignalPolicyInUseError(f"SignalPolicy {policy_id} is still used by prediction {prediction_id}")

    signal_id = session.exec(select(Signal.id).where(Signal.signal_policy_id == policy_id)).first()
    if signal_id is not None:
        raise SignalPolicyInUseError(f"SignalPolicy {policy_id} still has signals raised against it, e.g. {signal_id}")

    session.delete(policy)
    try:
        session.commit()
    except IntegrityError as e:
        session.rollback()
        raise SignalPolicyInUseError(f"SignalPolicy {policy_id} is still in use") from e
