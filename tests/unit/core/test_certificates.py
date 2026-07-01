"""Unit tests for representation certificates (``core/certificates.py``).

A certificate is a trust/provenance record, not an ``is_linear`` flag. Its job:
hold typed block mappings and gate capabilities honestly — non-structural
capabilities are always allowed when listed, structural ones require a verified
or asserted status.
"""

from pyoptexplain.core.certificates import RepresentationCertificate, RepresentationRef


def _certificate(status, capabilities):
    return RepresentationCertificate(
        representation_kind="linear_matrix",
        problem_class="lp",
        status=status,
        source="test",
        block_mappings={
            "constraint:cap": (RepresentationRef(kind="ineq_row", identifier=0),)
        },
        capabilities=capabilities,
    )


def test_ref_coerces_kind_and_copies_metadata():
    metadata = {"role": "upper"}
    ref = RepresentationRef(kind=7, identifier=0, metadata=metadata)

    assert ref.kind == "7"
    metadata["role"] = "mutated"
    assert ref.metadata == {"role": "upper"}


def test_certificate_normalizes_mappings_and_capabilities_to_tuples():
    cert = _certificate("verified", ["solve_lp", "block_report"])
    assert cert.capabilities == ("solve_lp", "block_report")
    assert isinstance(cert.block_mappings["constraint:cap"], tuple)


def test_is_verified_only_for_verified_status():
    assert _certificate("verified", ()).is_verified is True
    assert _certificate("asserted", ()).is_verified is False
    assert _certificate("unknown", ()).is_verified is False


def test_non_structural_capability_is_allowed_regardless_of_status():
    cert = _certificate("unknown", ["solve", "block_report"])
    assert cert.allows("solve") is True
    assert cert.allows("block_report") is True
    assert cert.capability_denial_reason("solve") is None


def test_structural_capability_requires_verified_or_asserted():
    listed_but_unknown = _certificate("unknown", ["solve_lp"])
    assert listed_but_unknown.allows("solve_lp") is False
    assert "verified or asserted" in listed_but_unknown.capability_denial_reason("solve_lp")
    assert _certificate("verified", ["solve_lp"]).allows("solve_lp") is True
    assert _certificate("asserted", ["solve_lp"]).allows("solve_lp") is True


def test_unlisted_capability_is_denied_with_a_clear_reason():
    cert = _certificate("verified", ["solve_lp"])
    assert cert.allows("classical_sensitivity") is False
    assert "does not list capability" in cert.capability_denial_reason("classical_sensitivity")


def test_refs_for_returns_mapped_refs_or_empty_tuple():
    cert = _certificate("verified", ["solve_lp"])
    assert [ref.identifier for ref in cert.refs_for("constraint:cap")] == [0]
    assert cert.refs_for("constraint:missing") == ()
