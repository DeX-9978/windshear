"""Security, isolation, and concurrency tests for the MCP remote deployment.

Covers:
  - JWT token verification (Stage 2)
  - Per-user resource isolation for extraction runs and datasets (Stage 2)
  - Per-user isolation for alignment jobs (Stage 2)
  - Inline-FASTA-only validation and size/count limits (Stage 3b)
  - Alignment payload size limit (Stage 3d)
  - ConcurrencyGate queuing and dequeue logic (Stage 4)

Tests that require a live Cloudflare Tunnel or external OAuth provider are
documented in deployment/cloudflare/README.md and must be run manually.
"""
from __future__ import annotations

import asyncio
import time
from unittest.mock import MagicMock, patch

import pytest


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _run(coro):
    """Run a coroutine in a fresh event loop."""
    loop = asyncio.new_event_loop()
    try:
        return loop.run_until_complete(coro)
    finally:
        loop.close()


def _mock_user(subject: str):
    """Context manager: patch get_access_token to return a token for subject."""
    mock = MagicMock()
    mock.subject = subject
    mock.client_id = None
    return patch("security.user.get_access_token", return_value=mock)


def _make_rsa_key_pair():
    from cryptography.hazmat.primitives.asymmetric import rsa
    private = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    return private, private.public_key()


def _make_token(private_key, *, sub="u1", iss="https://iss.test",
                aud="windshear", exp_delta=300):
    import jwt as pyjwt
    payload = {
        "sub": sub, "iss": iss, "aud": aud,
        "iat": int(time.time()),
        "exp": int(time.time()) + exp_delta,
    }
    return pyjwt.encode(payload, private_key, algorithm="RS256")


def _make_verifier(public_key, *, issuer="https://iss.test", audience="windshear"):
    """Build a JWTTokenVerifier with a mocked JWKS client using the given public key."""
    from security.token_verifier import JWTTokenVerifier

    verifier = JWTTokenVerifier(issuer, audience, "https://unused/jwks")
    # Mock the JWKS client to return a signing key backed by our test public key.
    mock_signing_key = MagicMock()
    mock_signing_key.key = public_key   # cryptography RSAPublicKey accepted by PyJWT
    verifier._jwks_client.get_signing_key_from_jwt = MagicMock(return_value=mock_signing_key)
    return verifier


# ---------------------------------------------------------------------------
# JWT token verification (Stage 2)
# ---------------------------------------------------------------------------

class TestJWTTokenVerifier:
    @pytest.fixture
    def rsa_keys(self):
        return _make_rsa_key_pair()

    def test_valid_token_returns_access_token(self, rsa_keys):
        private, public = rsa_keys
        verifier = _make_verifier(public)
        token = _make_token(private)
        result = _run(verifier.verify_token(token))
        assert result is not None
        assert result.subject == "u1"

    def test_expired_token_returns_none(self, rsa_keys):
        private, public = rsa_keys
        verifier = _make_verifier(public)
        token = _make_token(private, exp_delta=-1)
        result = _run(verifier.verify_token(token))
        assert result is None

    def test_wrong_audience_returns_none(self, rsa_keys):
        private, public = rsa_keys
        verifier = _make_verifier(public, audience="windshear")
        token = _make_token(private, aud="other-service")
        result = _run(verifier.verify_token(token))
        assert result is None

    def test_wrong_issuer_returns_none(self, rsa_keys):
        private, public = rsa_keys
        verifier = _make_verifier(public, issuer="https://trusted.test")
        token = _make_token(private, iss="https://untrusted.test")
        result = _run(verifier.verify_token(token))
        assert result is None

    def test_signature_mismatch_returns_none(self, rsa_keys):
        private, _ = rsa_keys
        # Verify with a *different* public key — decode will fail
        _, other_public = _make_rsa_key_pair()
        verifier = _make_verifier(other_public)
        token = _make_token(private)
        result = _run(verifier.verify_token(token))
        assert result is None

    def test_empty_token_returns_none(self, rsa_keys):
        _, public = rsa_keys
        verifier = _make_verifier(public)
        # get_signing_key_from_jwt raises PyJWKClientError for empty input
        from jwt import PyJWKClientError
        verifier._jwks_client.get_signing_key_from_jwt = MagicMock(
            side_effect=PyJWKClientError("empty")
        )
        result = _run(verifier.verify_token(""))
        assert result is None

    def test_malformed_token_returns_none(self, rsa_keys):
        _, public = rsa_keys
        verifier = _make_verifier(public)
        from jwt import PyJWKClientError
        verifier._jwks_client.get_signing_key_from_jwt = MagicMock(
            side_effect=PyJWKClientError("bad token")
        )
        result = _run(verifier.verify_token("not.a.jwt"))
        assert result is None

    def test_valid_token_carries_scopes(self, rsa_keys):
        import jwt as pyjwt
        private, public = rsa_keys
        verifier = _make_verifier(public)
        payload = {
            "sub": "u2", "iss": "https://iss.test", "aud": "windshear",
            "iat": int(time.time()), "exp": int(time.time()) + 300,
            "scope": "read:runs write:runs",
        }
        token = pyjwt.encode(payload, private, algorithm="RS256")
        result = _run(verifier.verify_token(token))
        assert result is not None
        assert "read:runs" in result.scopes
        assert "write:runs" in result.scopes


# ---------------------------------------------------------------------------
# get_user_id helper (Stage 2)
# ---------------------------------------------------------------------------

class TestGetUserId:
    def test_returns_local_when_no_token(self):
        from security.user import LOCAL_USER, get_user_id
        with patch("security.user.get_access_token", return_value=None):
            assert get_user_id() == LOCAL_USER

    def test_returns_subject_when_token_present(self):
        from security.user import get_user_id
        with _mock_user("alice"):
            assert get_user_id() == "alice"

    def test_falls_back_to_client_id_when_no_subject(self):
        from security.user import get_user_id
        mock = MagicMock()
        mock.subject = None
        mock.client_id = "client-99"
        with patch("security.user.get_access_token", return_value=mock):
            assert get_user_id() == "client-99"


# ---------------------------------------------------------------------------
# ConcurrencyGate (Stage 4)
# ---------------------------------------------------------------------------

class TestConcurrencyGate:
    def _gate(self, *, max_global=2, max_per_user=1):
        from security.job_store import ConcurrencyGate
        return ConcurrencyGate(max_global=max_global, max_per_user=max_per_user)

    def test_first_job_starts_immediately(self):
        gate = self._gate()
        started, pos = gate.submit("j1", "alice")
        assert started is True
        assert pos == 0

    def test_second_job_queues_when_per_user_limit_hit(self):
        gate = self._gate(max_global=4, max_per_user=1)
        gate.submit("j1", "alice")
        started, pos = gate.submit("j2", "alice")
        assert started is False
        assert pos == 1

    def test_different_users_both_start_within_global_limit(self):
        gate = self._gate(max_global=2, max_per_user=1)
        s1, _ = gate.submit("j1", "alice")
        s2, _ = gate.submit("j2", "bob")
        assert s1 is True
        assert s2 is True

    def test_third_job_queues_when_global_limit_hit(self):
        gate = self._gate(max_global=2, max_per_user=2)
        gate.submit("j1", "alice")
        gate.submit("j2", "alice")
        started, pos = gate.submit("j3", "alice")
        assert started is False
        assert pos == 1

    def test_release_promotes_queued_job(self):
        gate = self._gate(max_global=1, max_per_user=1)
        gate.submit("j1", "alice")
        gate.submit("j2", "alice")     # queued
        next_item = gate.release("j1")
        assert next_item == ("j2", "alice")

    def test_release_respects_per_user_limit_when_dequeuing(self):
        gate = self._gate(max_global=2, max_per_user=1)
        gate.submit("j1", "alice")
        gate.submit("j2", "bob")
        # Both alice and bob are running; charlie and alice queue
        gate.submit("j3", "charlie")
        gate.submit("j4", "alice")     # per-user limit
        # Release alice's slot → charlie should start (alice still at limit)
        next_item = gate.release("j1")
        assert next_item is not None
        assert next_item[0] == "j3"

    def test_cancel_queued_removes_job(self):
        gate = self._gate(max_global=1, max_per_user=1)
        gate.submit("j1", "alice")
        gate.submit("j2", "alice")
        removed = gate.cancel_queued("j2", "alice")
        assert removed is True
        assert gate.queue_count == 0

    def test_cancel_queued_wrong_owner_fails(self):
        gate = self._gate(max_global=1, max_per_user=1)
        gate.submit("j1", "alice")
        gate.submit("j2", "alice")
        removed = gate.cancel_queued("j2", "bob")
        assert removed is False
        assert gate.queue_count == 1

    def test_queue_position_returns_1based(self):
        gate = self._gate(max_global=1, max_per_user=1)
        gate.submit("j1", "alice")
        gate.submit("j2", "alice")
        gate.submit("j3", "alice")
        assert gate.queue_position("j2") == 1
        assert gate.queue_position("j3") == 2
        assert gate.queue_position("j1") is None   # running, not queued

    def test_running_count(self):
        gate = self._gate(max_global=3, max_per_user=3)
        gate.submit("j1", "alice")
        gate.submit("j2", "alice")
        assert gate.running_count == 2
        gate.release("j1")
        assert gate.running_count == 1


# ---------------------------------------------------------------------------
# FASTA validation (Stage 3b)
# ---------------------------------------------------------------------------

class TestFastaValidation:
    def _parse(self, fasta: str):
        from mcp_seq_alignment.mcp.template import AlignmentTemplate
        return AlignmentTemplate.from_dict({
            "mapping": {"mutation": "Mutation", "protein": "Protein"},
            "references": {"global_fasta": fasta},
            "output_fields": [],
        })

    def test_valid_fasta_accepted(self):
        t = self._parse(">seq1\nMEKLIAFT\n>seq2\nMVKL\n")
        assert t.references.global_fasta.startswith(">")

    def test_file_path_rejected(self):
        with pytest.raises(ValueError, match="must be inline FASTA text"):
            self._parse("C:/some/file.fasta")

    def test_no_header_rejected(self):
        with pytest.raises(ValueError, match="must be inline FASTA text"):
            self._parse("MEKLIAFT\nMVKL")

    def test_invalid_amino_acid_char_rejected(self):
        with pytest.raises(ValueError, match="invalid amino acid character"):
            self._parse(">seq1\nMEK@LIAFT\n")

    def test_numeric_char_rejected(self):
        with pytest.raises(ValueError, match="invalid amino acid character"):
            self._parse(">seq1\nMEK1LIAFT\n")

    def test_header_without_sequence_rejected(self):
        with pytest.raises(ValueError, match="no sequence lines"):
            self._parse(">seq1\n>seq2\nMVKL\n")

    def test_oversized_fasta_rejected(self):
        from mcp_seq_alignment.mcp import template as tmpl
        old = tmpl.FASTA_MAX_BYTES
        try:
            tmpl.FASTA_MAX_BYTES = 10
            with pytest.raises(ValueError, match="size limit"):
                self._parse(">s\nMEKLIAFTGHIKL\n")
        finally:
            tmpl.FASTA_MAX_BYTES = old

    def test_too_many_sequences_rejected(self):
        from mcp_seq_alignment.mcp import template as tmpl
        old = tmpl.FASTA_MAX_SEQUENCES
        try:
            tmpl.FASTA_MAX_SEQUENCES = 2
            fasta = "".join(f">seq{i}\nMEKL\n" for i in range(3))
            with pytest.raises(ValueError, match="maximum of 2 sequences"):
                self._parse(fasta)
        finally:
            tmpl.FASTA_MAX_SEQUENCES = old

    def test_gaps_and_ambiguous_chars_accepted(self):
        t = self._parse(">seq1\nMEK-LIAFT\n>seq2\nXBZU\n")
        assert t.references.global_fasta.startswith(">")


# ---------------------------------------------------------------------------
# Alignment payload limit (Stage 3d)
# ---------------------------------------------------------------------------

class TestAlignmentPayloadLimit:
    def test_records_over_limit_rejected(self):
        from mcp_seq_alignment.mcp.server import run_alignment, _server_config
        big_records = [{"mutation": "H274Y", "protein": "NA"}] * (
            _server_config.max_records_per_call + 1
        )
        result = _run(run_alignment(
            alignment_template={
                "mapping": {"mutation": "mutation", "protein": "protein"},
                "references": {"global_fasta": ">ref\nMEKL\n"},
                "output_fields": [],
            },
            records=big_records,
        ))
        assert "error" in result
        assert "maximum" in result["error"].lower()

    def test_records_at_limit_pass_validation(self):
        from mcp_seq_alignment.mcp.server import run_alignment, _server_config
        records = [{"mutation": "H274Y", "protein": "NA"}] * _server_config.max_records_per_call
        result = _run(run_alignment(
            alignment_template={
                "mapping": {"mutation": "mutation", "protein": "protein"},
                "references": {"global_fasta": ">ref\nMEKL\n"},
                "output_fields": [],
            },
            records=records,
        ))
        # Passes validation — returns job_id (running or queued), not an error
        assert "error" not in result
        assert "job_id" in result


# ---------------------------------------------------------------------------
# Per-user isolation — extraction runs (Stage 2)
# ---------------------------------------------------------------------------

class TestExtractionIsolation:
    def test_get_run_hidden_from_other_user(self, tmp_path, monkeypatch):
        from mcp_extraction.pipeline import filestore, persistence
        from mcp_extraction.mcp.extraction import get_run

        monkeypatch.setattr(filestore, "output_root", lambda: tmp_path)
        run_id = "iso001"
        persistence.create_run_row(
            run_id, input_type="query", query="q",
            context={"fields": [{"name": "mutation", "description": "m"}]},
            dataset_name=None, owner="alice",
        )
        persistence.update_run_row(run_id, status="completed")

        with _mock_user("bob"):
            result = _run(get_run(run_id))
        assert "error" in result

    def test_get_run_visible_to_owner(self, tmp_path, monkeypatch):
        from mcp_extraction.pipeline import filestore, persistence
        from mcp_extraction.mcp.extraction import get_run

        monkeypatch.setattr(filestore, "output_root", lambda: tmp_path)
        run_id = "iso002"
        persistence.create_run_row(
            run_id, input_type="query", query="q",
            context={"fields": [{"name": "mutation", "description": "m"}]},
            dataset_name=None, owner="alice",
        )
        persistence.update_run_row(run_id, status="completed")

        with _mock_user("alice"):
            result = _run(get_run(run_id))
        assert "error" not in result
        assert result["run_id"] == run_id

    def test_cancel_run_refused_for_non_owner(self, tmp_path, monkeypatch):
        from mcp_extraction.pipeline import filestore, persistence
        from mcp_extraction.mcp.extraction import cancel_run

        monkeypatch.setattr(filestore, "output_root", lambda: tmp_path)
        run_id = "iso003"
        persistence.create_run_row(
            run_id, input_type="query", query="q",
            context={"fields": [{"name": "mutation", "description": "m"}]},
            dataset_name=None, owner="alice",
        )

        with _mock_user("bob"):
            result = _run(cancel_run(run_id))
        assert "error" in result

    def test_get_run_tsv_hidden_from_other_user(self, tmp_path, monkeypatch):
        from mcp_extraction.pipeline import filestore, persistence
        from mcp_extraction.models import PaperResult, PaperStatus
        from mcp_extraction.mcp.extraction import get_run_tsv

        monkeypatch.setattr(filestore, "output_root", lambda: tmp_path)
        run_id = "iso004"
        persistence.create_run_row(
            run_id, input_type="query", query="q",
            context={"fields": [{"name": "mutation", "description": "m"}]},
            dataset_name=None, owner="alice",
        )
        persistence.update_run_row(run_id, status="completed")
        persistence.write_paper_row(run_id, PaperResult(
            external_id="p1", status=PaperStatus.ACCEPTED,
            records=[{"record_id": "r1", "_reviewer_verdict": "accept", "mutation": "H274Y"}],
        ))

        with _mock_user("bob"):
            result = _run(get_run_tsv(run_id))
        assert "error" in result


# ---------------------------------------------------------------------------
# Per-user isolation — datasets (Stage 2)
# ---------------------------------------------------------------------------

class TestDatasetIsolation:
    def test_list_datasets_scoped_to_owner(self, tmp_path, monkeypatch):
        from mcp_extraction.pipeline import filestore, dataset_store
        from mcp_extraction.models import DatasetCreate
        from mcp_extraction.mcp.extraction import list_datasets

        monkeypatch.setattr(filestore, "datasets_root", lambda: tmp_path)
        ds_name = "ds_isolation_test"
        dataset_store.create_dataset(
            DatasetCreate(name=ds_name, fields=[{"name": "mutation", "description": "m"}]),
            "alice",
        )

        with _mock_user("bob"):
            result = _run(list_datasets())
        names = [d["name"] for d in result.get("datasets", [])]
        assert ds_name not in names

    def test_get_dataset_records_hidden_from_other_user(self, tmp_path, monkeypatch):
        from mcp_extraction.pipeline import filestore, dataset_store
        from mcp_extraction.models import DatasetCreate
        from mcp_extraction.mcp.extraction import get_dataset_records

        monkeypatch.setattr(filestore, "datasets_root", lambda: tmp_path)
        ds_name = "ds_isolation_test2"
        dataset_store.create_dataset(
            DatasetCreate(name=ds_name, fields=[{"name": "mutation", "description": "m"}]),
            "alice",
        )

        with _mock_user("bob"):
            result = _run(get_dataset_records(ds_name))
        assert "error" in result


# ---------------------------------------------------------------------------
# Per-user isolation — alignment jobs (Stage 2)
# ---------------------------------------------------------------------------

class TestAlignmentIsolation:
    _TEMPLATE = {
        "mapping": {"mutation": "mutation", "protein": "protein"},
        "references": {"global_fasta": ">ref\nMEKL\n"},
        "output_fields": [],
    }

    def _submit(self, user: str, job_name: str) -> dict:
        from mcp_seq_alignment.mcp.server import run_alignment
        with _mock_user(user):
            return _run(run_alignment(
                alignment_template=self._TEMPLATE,
                records=[{"mutation": "H274Y", "protein": "NA"}],
                job_name=job_name,
            ))

    def test_get_alignment_result_hidden_from_other_user(self):
        from mcp_seq_alignment.mcp.server import get_alignment_result
        self._submit("alice", "aln_iso_001")
        with _mock_user("bob"):
            result = _run(get_alignment_result("aln_iso_001"))
        assert "error" in result

    def test_cancel_alignment_refused_for_non_owner(self):
        from mcp_seq_alignment.mcp.server import cancel_alignment
        self._submit("alice", "aln_iso_002")
        with _mock_user("bob"):
            result = _run(cancel_alignment("aln_iso_002"))
        assert "error" in result

    def test_get_alignment_result_visible_to_owner(self):
        from mcp_seq_alignment.mcp.server import get_alignment_result
        self._submit("alice", "aln_iso_003")
        with _mock_user("alice"):
            result = _run(get_alignment_result("aln_iso_003"))
        assert "error" not in result
        assert result.get("job_id") == "aln_iso_003"


# ---------------------------------------------------------------------------
# Concurrency gate integration — extraction (Stage 4)
# ---------------------------------------------------------------------------

class TestExtractionConcurrencyGate:
    """Gate tests pre-fill the slot with a dummy job so the real job queues."""

    def _prefilled_gate(self):
        from security.job_store import ConcurrencyGate
        gate = ConcurrencyGate(max_global=1, max_per_user=1)
        gate.submit("_prefill_", "_system_")
        return gate

    def test_queued_run_returns_queued_status(self):
        from mcp_extraction.mcp import extraction as ext

        original_gate = ext._extraction_gate
        ext._extraction_gate = self._prefilled_gate()
        try:
            with _mock_user("alice"):
                result = _run(ext.run_extraction_query(
                    query="influenza H274Y",
                    context={"goal": "test", "fields": [{"name": "mutation", "description": "m"}]},
                ))
            assert result["status"] == "queued"
            assert result["queue_position"] >= 1
        finally:
            ext._extraction_gate = original_gate
            ext._pending_extraction_runs.clear()

    def test_get_run_returns_queued_status_for_pending_run(self):
        from mcp_extraction.mcp import extraction as ext

        original_gate = ext._extraction_gate
        ext._extraction_gate = self._prefilled_gate()
        try:
            with _mock_user("alice"):
                submit = _run(ext.run_extraction_query(
                    query="influenza",
                    context={"goal": "test", "fields": [{"name": "mutation", "description": "m"}]},
                ))
            assert submit["status"] == "queued"
            run_id = submit["run_id"]

            with _mock_user("alice"):
                poll = _run(ext.get_run(run_id))
            assert poll["status"] == "queued"
            assert "queue_position" in poll
        finally:
            ext._extraction_gate = original_gate
            ext._pending_extraction_runs.clear()

    def test_cancel_queued_extraction_run(self):
        from mcp_extraction.mcp import extraction as ext

        original_gate = ext._extraction_gate
        ext._extraction_gate = self._prefilled_gate()
        try:
            with _mock_user("alice"):
                submit = _run(ext.run_extraction_query(
                    query="test query",
                    context={"goal": "test", "fields": [{"name": "mutation", "description": "m"}]},
                ))
            run_id = submit["run_id"]
            assert submit["status"] == "queued"

            with _mock_user("alice"):
                result = _run(ext.cancel_run(run_id))
            assert result.get("cancelled") is True
            assert result.get("was_queued") is True
            assert run_id not in ext._pending_extraction_runs
        finally:
            ext._extraction_gate = original_gate
            ext._pending_extraction_runs.clear()

    def test_other_user_cannot_see_queued_run(self):
        from mcp_extraction.mcp import extraction as ext

        original_gate = ext._extraction_gate
        ext._extraction_gate = self._prefilled_gate()
        try:
            with _mock_user("alice"):
                submit = _run(ext.run_extraction_query(
                    query="test",
                    context={"goal": "test", "fields": [{"name": "mutation", "description": "m"}]},
                ))
            run_id = submit["run_id"]

            with _mock_user("bob"):
                poll = _run(ext.get_run(run_id))
            # Bob gets an error — the queued run is not visible to him
            assert "error" in poll or poll.get("status") != "queued"
        finally:
            ext._extraction_gate = original_gate
            ext._pending_extraction_runs.clear()


# ---------------------------------------------------------------------------
# Concurrency gate integration — alignment (Stage 4)
# ---------------------------------------------------------------------------

class TestAlignmentConcurrencyGate:
    _TEMPLATE = {
        "mapping": {"mutation": "mutation", "protein": "protein"},
        "references": {"global_fasta": ">ref\nMEKL\n"},
        "output_fields": [],
    }

    def _prefilled_gate(self):
        from security.job_store import ConcurrencyGate
        gate = ConcurrencyGate(max_global=1, max_per_user=1)
        gate.submit("_prefill_", "_system_")
        return gate

    def test_queued_alignment_returns_queued_status(self):
        from mcp_seq_alignment.mcp import server as srv

        original_gate = srv._alignment_gate
        srv._alignment_gate = self._prefilled_gate()
        try:
            with _mock_user("alice"):
                result = _run(srv.run_alignment(
                    alignment_template=self._TEMPLATE,
                    records=[{"mutation": "H274Y", "protein": "NA"}],
                    job_name="gate_test_q1",
                ))
            assert result["status"] == "queued"
            assert result["queue_position"] >= 1
            assert "created_at" in result
        finally:
            srv._alignment_gate = original_gate
            with srv._pending_jobs_lock:
                srv._pending_alignment_jobs.clear()

    def test_get_alignment_result_shows_queue_position(self):
        from mcp_seq_alignment.mcp import server as srv

        original_gate = srv._alignment_gate
        srv._alignment_gate = self._prefilled_gate()
        try:
            with _mock_user("alice"):
                _run(srv.run_alignment(
                    alignment_template=self._TEMPLATE,
                    records=[{"mutation": "H274Y", "protein": "NA"}],
                    job_name="gate_test_q2",
                ))
            with _mock_user("alice"):
                result = _run(srv.get_alignment_result("gate_test_q2"))
            assert result["status"] == "queued"
            assert "queue_position" in result
            assert "created_at" in result
        finally:
            srv._alignment_gate = original_gate
            with srv._pending_jobs_lock:
                srv._pending_alignment_jobs.clear()

    def test_cancel_queued_alignment(self):
        from mcp_seq_alignment.mcp import server as srv

        original_gate = srv._alignment_gate
        srv._alignment_gate = self._prefilled_gate()
        try:
            with _mock_user("alice"):
                _run(srv.run_alignment(
                    alignment_template=self._TEMPLATE,
                    records=[{"mutation": "H274Y", "protein": "NA"}],
                    job_name="gate_test_q3",
                ))
            with _mock_user("alice"):
                result = _run(srv.cancel_alignment("gate_test_q3"))
            assert result["status"] == "cancelled"
            assert result.get("was_queued") is True
        finally:
            srv._alignment_gate = original_gate
            with srv._pending_jobs_lock:
                srv._pending_alignment_jobs.clear()

    def test_cancel_queued_alignment_refused_for_non_owner(self):
        from mcp_seq_alignment.mcp import server as srv

        original_gate = srv._alignment_gate
        srv._alignment_gate = self._prefilled_gate()
        try:
            with _mock_user("alice"):
                _run(srv.run_alignment(
                    alignment_template=self._TEMPLATE,
                    records=[{"mutation": "H274Y", "protein": "NA"}],
                    job_name="gate_test_q4",
                ))
            with _mock_user("bob"):
                result = _run(srv.cancel_alignment("gate_test_q4"))
            assert "error" in result
        finally:
            srv._alignment_gate = original_gate
            with srv._pending_jobs_lock:
                srv._pending_alignment_jobs.clear()
