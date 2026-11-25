"""``scripts/aws_check.py`` against botocore ``Stubber`` clients (plan ticket 2a).

No network (every socket connect raises) and no ``~/.aws`` (the config and credentials files point
at paths that do not exist); the clients carry a dummy access key that must never reach stdout.
"""

from __future__ import annotations

import importlib.util
import json
import re
import socket
import sys
from datetime import date
from pathlib import Path

import boto3
import botocore.loaders
import botocore.session
import pytest
from botocore.stub import Stubber

ROOT = Path(__file__).resolve().parent.parent
ACCOUNT = "516296208288"
USER_ARN = f"arn:aws:iam::{ACCOUNT}:user/gym-coach-builder"
FAKE_KEY_ID = "AKIAFAKEKEYID0000042"
TODAY = date(2026, 11, 25)
BUCKET = f"gym-coach-tfstate-{ACCOUNT}"
HAIKU_ID = "eu.vendor.claude-haiku-5-5-fixture-v1:0"  # fixture strings, not real ids
TITAN_ID = "vendor.titan-embed-text-v2:fixture"
BASE = ["--profile", "gym-coach", "--region", "eu-west-2", "--expect-account", ACCOUNT]


def _load():
    spec = importlib.util.spec_from_file_location("aws_check", ROOT / "scripts" / "aws_check.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules["aws_check"] = mod  # dataclasses resolve annotations through sys.modules
    spec.loader.exec_module(mod)
    return mod


aws_check = _load()


@pytest.fixture(autouse=True)
def _isolated(monkeypatch, tmp_path):
    def refuse(*_a, **_k):
        raise AssertionError("network used in the Stubber suite")

    monkeypatch.setattr(socket.socket, "connect", refuse)
    for var in ("AWS_PROFILE", "AWS_DEFAULT_PROFILE", "AWS_ACCESS_KEY_ID", "AWS_SECRET_ACCESS_KEY",
                "AWS_SESSION_TOKEN"):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setenv("AWS_CONFIG_FILE", str(tmp_path / "no-config"))
    monkeypatch.setenv("AWS_SHARED_CREDENTIALS_FILE", str(tmp_path / "no-credentials"))
    monkeypatch.setattr(aws_check, "VARS_PATH", tmp_path / "infra" / "variables.tf")


# One botocore data loader for the suite: the service models are parsed once, not per test (the
# suite stays well inside its 2-minute bound). It holds model JSON only - each test still gets a
# fresh session, so config and credentials stay per test.
_LOADER = botocore.loaders.create_loader()


class FakeSession:
    """Hands out pre-stubbed clients; asking for an unstubbed service fails the test."""

    def __init__(self, services: list[str] | None = None) -> None:
        core = botocore.session.Session()
        core.register_component("data_loader", _LOADER)
        self._boto = boto3.Session(aws_access_key_id=FAKE_KEY_ID,
                                   aws_secret_access_key="fake-secret", region_name="eu-west-2",
                                   botocore_session=core)
        # boto3 appends its own data path to the loader on every Session; keep each path once
        _LOADER.search_paths[:] = list(dict.fromkeys(_LOADER.search_paths))
        self._services = services if services is not None else self._boto.get_available_services()
        self.clients: dict[str, object] = {}
        self.stubs: dict[str, Stubber] = {}

    def stub(self, name: str, region: str = "eu-west-2") -> Stubber:
        client = self._boto.client(name, region_name=region)
        self.clients[name] = client
        self.stubs[name] = Stubber(client)
        self.stubs[name].activate()
        return self.stubs[name]

    def client(self, name: str, region_name: str | None = None):
        if name not in self.clients:
            raise AssertionError(f"unexpected client {name!r}")
        return self.clients[name]

    def get_available_services(self) -> list[str]:
        return self._services

    def done(self) -> None:
        for s in self.stubs.values():
            s.assert_no_pending_responses()


def _identity(sess: FakeSession, account: str = ACCOUNT, arn: str = USER_ARN) -> None:
    sess.stub("sts").add_response(
        "get_caller_identity", {"UserId": "AIDAFIXTUREUSERID", "Account": account, "Arn": arn}, {}
    )


CE_PARAMS = {"TimePeriod": {"Start": "2026-11-01", "End": "2026-11-26"}, "Granularity": "MONTHLY",
             "Metrics": ["UnblendedCost"]}


def _plan_state(amount, unit: str = "USD") -> dict:
    state = {"accountId": ACCOUNT, "accountPlanType": "FREE", "accountPlanStatus": "ACTIVE"}
    if amount is not None:
        state["accountPlanRemainingCredits"] = {"amount": amount, "unit": unit}
    return state


def _credits(sess: FakeSession, amount: float | None = 120.0, unit: str = "USD",
             ce_error: str | None = None, freetier_error: str | None = None) -> None:
    ce = sess.stub("ce", "us-east-1")
    if ce_error:
        ce.add_client_error("get_cost_and_usage", service_error_code=ce_error,
                            http_status_code=400, expected_params=CE_PARAMS)
    else:
        ce.add_response(
            "get_cost_and_usage",
            {"ResultsByTime": [{"Total": {"UnblendedCost": {"Amount": "0.42", "Unit": "USD"}}}]},
            CE_PARAMS,
        )
    ft = sess.stub("freetier", "us-east-1")
    if freetier_error:
        ft.add_client_error("get_account_plan_state", service_error_code=freetier_error,
                            http_status_code=403, expected_params={})
    else:
        ft.add_response("get_account_plan_state", _plan_state(amount, unit), {})


def _profile(pid: str, name: str, status: str = "ACTIVE") -> dict:
    return {
        "inferenceProfileName": name,
        "inferenceProfileArn": f"arn:aws:bedrock:eu-west-2:{ACCOUNT}:inference-profile/{pid}",
        "inferenceProfileId": pid,
        "models": [{"modelArn": "arn:aws:bedrock:eu-west-2::foundation-model/fixture"}],
        "status": status,
        "type": "SYSTEM_DEFINED",
    }


HAIKU = _profile(HAIKU_ID, "EU Claude Haiku 5.5")
OTHERS = [
    _profile("global.vendor.claude-haiku-5-5-fixture-v1:0", "Global Claude Haiku 5.5"),
    _profile("eu.vendor.claude-sonnet-5-5-fixture-v1:0", "EU Claude Sonnet 5.5"),
    _profile("eu.vendor.claude-haiku-4-5-fixture-v1:0", "EU Claude Haiku 4.5"),
]
TITAN = {
    "modelArn": f"arn:aws:bedrock:eu-west-2::foundation-model/{TITAN_ID}",
    "modelId": TITAN_ID,
    "modelName": "Titan Text Embeddings V2",
    "inferenceTypesSupported": ["ON_DEMAND"],
    "modelLifecycle": {"status": "ACTIVE"},
}
TITAN_PROVISIONED = {**TITAN, "modelId": TITAN_ID + ":8k", "inferenceTypesSupported": ["PROVISIONED"]}


def _bedrock(sess: FakeSession, profiles: list[dict] | None = None, models: list[dict] | None = None):
    st = sess.stub("bedrock")
    profiles = [HAIKU, *OTHERS] if profiles is None else profiles
    # two pages, so the nextToken loop is exercised
    st.add_response("list_inference_profiles",
                    {"inferenceProfileSummaries": profiles[:1], "nextToken": "page2"},
                    {"typeEquals": "SYSTEM_DEFINED"})
    st.add_response("list_inference_profiles", {"inferenceProfileSummaries": profiles[1:]},
                    {"typeEquals": "SYSTEM_DEFINED", "nextToken": "page2"})
    st.add_response("list_foundation_models",
                    {"modelSummaries": [TITAN, TITAN_PROVISIONED] if models is None else models},
                    {"byOutputModality": "EMBEDDING"})


def _vectors(sess: FakeSession) -> None:
    sess.stub("s3vectors").add_response("list_vector_buckets", {"vectorBuckets": []}, {})


PAB_ON = {"BlockPublicAcls": True, "IgnorePublicAcls": True, "BlockPublicPolicy": True,
          "RestrictPublicBuckets": True}
OWNED = {"Bucket": BUCKET, "ExpectedBucketOwner": ACCOUNT}


def _bucket_exists(sess: FakeSession, pab: dict | None = PAB_ON, versioning: str | None = "Enabled"
                   ) -> Stubber:
    """head_bucket answers, then the two reads: the public-access block and versioning."""
    st = sess.stub("s3")
    st.add_response("head_bucket", {}, OWNED)
    if pab is None:
        st.add_client_error("get_public_access_block",
                            service_error_code="NoSuchPublicAccessBlockConfiguration",
                            http_status_code=404, expected_params=OWNED)
    else:
        st.add_response("get_public_access_block", {"PublicAccessBlockConfiguration": pab}, OWNED)
    st.add_response("get_bucket_versioning", {} if versioning is None else {"Status": versioning},
                    OWNED)
    return st


class Raising:
    """A client whose every call raises ``exc`` - for errors Stubber cannot raise (not ClientError)."""

    def __init__(self, exc: Exception) -> None:
        self.exc = exc

    def __getattr__(self, name: str):
        def call(**_kw):
            raise self.exc

        return call


class Answers:
    """A client returning fixed dicts per operation - for responses Stubber's validator refuses."""

    def __init__(self, **ops: dict) -> None:
        self.ops = ops

    def __getattr__(self, name: str):
        return lambda **_kw: self.ops[name]


def _all_ok(arn: str = USER_ARN, **credit_kw) -> FakeSession:
    sess = FakeSession()
    _identity(sess, arn=arn)
    _credits(sess, **credit_kw)
    _bedrock(sess)
    _vectors(sess)
    _bucket_exists(sess)
    return sess


def _run(sess: FakeSession, *extra: str) -> int:
    return aws_check.main([*BASE, *extra], session=sess, today=TODAY)


# --- the whole run ---------------------------------------------------------------------------------


def test_every_check_holds_exit_0_and_prints_what_it_read(capsys):
    sess = _all_ok()
    assert _run(sess) == 0
    out = capsys.readouterr().out
    assert f"account: {ACCOUNT} ({USER_ARN})" in out
    assert HAIKU_ID in out and TITAN_ID in out
    assert "global.vendor" not in out  # the EU geo profile, not the global one
    assert "s3vectors: ok (0 vector buckets)" in out
    assert f"tfstate bucket: ok ({BUCKET} exists" in out
    assert "credits: USD 120.00 remaining (source: API freetier GetAccountPlanState" in out
    assert "spend month-to-date: USD 0.42" in out
    assert out.rstrip().endswith("RESULT: PASS")
    sess.done()


def test_account_mismatch_exits_3_and_calls_nothing_else(capsys):
    sess = FakeSession()
    _identity(sess, account="111122223333", arn="arn:aws:iam::111122223333:user/someone")
    assert _run(sess) == 3
    out = capsys.readouterr().out
    assert "REFUSED: wrong account 111122223333" in out
    assert list(sess.clients) == ["sts"]
    sess.done()


def test_root_is_refused(capsys):
    sess = FakeSession()
    _identity(sess, arn=f"arn:aws:iam::{ACCOUNT}:root")
    assert _run(sess) == 3
    assert "REFUSED: root credentials" in capsys.readouterr().out
    assert list(sess.clients) == ["sts"]
    sess.done()


def test_missing_haiku_eu_profile_is_a_named_fail(capsys):
    sess = FakeSession()
    _identity(sess)
    _credits(sess)
    _bedrock(sess, profiles=OTHERS)  # a global Haiku 5.5 and an EU Haiku 4.5 do not count
    _vectors(sess)
    _bucket_exists(sess)
    assert _run(sess, "--write-vars") == 1
    out = capsys.readouterr().out
    assert ("answer model, Claude Haiku 5.5 (EU geo inference profile): FAIL - no ACTIVE EU geo "
            "inference profile") in out
    assert "RESULT: FAIL (answer model)" in out
    assert not aws_check.VARS_PATH.exists()  # nothing written on a FAIL
    sess.done()


def test_missing_titan_on_demand_is_a_named_fail(capsys):
    sess = FakeSession()
    _identity(sess)
    _credits(sess)
    _bedrock(sess, models=[TITAN_PROVISIONED])
    _vectors(sess)
    _bucket_exists(sess)
    assert _run(sess) == 1
    out = capsys.readouterr().out
    assert "embed model, Titan Text Embeddings V2 (in-region, on demand): FAIL" in out
    assert "RESULT: FAIL (embed model)" in out
    sess.done()


def test_unknown_credits_without_credits_usd_exits_3_with_the_ask(capsys):
    sess = FakeSession()
    _identity(sess)
    _credits(sess, amount=None)
    assert _run(sess) == 3
    out = capsys.readouterr().out
    assert "credits: FAIL - UNKNOWN (console)" in out
    assert "ledger item 1091" in out and "--credits-usd" in out
    assert "bedrock" not in sess.clients  # refused before anything else
    sess.done()


def test_unknown_credits_with_credits_usd_uses_ledger_1091(capsys):
    sess = _all_ok(amount=None)
    assert _run(sess, "--credits-usd", "93.5") == 0
    assert "credits: USD 93.50 remaining (source: ledger 1091 via --credits-usd" in (
        capsys.readouterr().out)
    sess.done()


@pytest.mark.parametrize(("api", "typed"), [(49.99, None), (None, "30")])
def test_below_the_50_dollar_floor_exits_3_with_the_spec_sentence(capsys, api, typed):
    sess = FakeSession()
    _identity(sess)
    _credits(sess, amount=api)
    assert _run(sess, *(["--credits-usd", typed] if typed else [])) == 3
    out = capsys.readouterr().out
    assert 'SPEC section 6: "Stop and ask if credits fall below $50."' in out
    assert "bedrock" not in sess.clients
    sess.done()


def test_s3vectors_client_missing_is_a_named_fail(capsys):
    sess = FakeSession(services=["sts", "ce", "freetier", "bedrock", "s3"])
    _identity(sess)
    _credits(sess)
    _bedrock(sess)
    _bucket_exists(sess)
    assert _run(sess) == 1
    assert "s3vectors: FAIL - no s3vectors client in the installed boto3" in capsys.readouterr().out
    sess.done()


# --- --write-vars ----------------------------------------------------------------------------------


def test_write_vars_writes_the_expected_hcl_from_what_it_read(capsys):
    sess = _all_ok()
    assert _run(sess, "--write-vars") == 0
    text = aws_check.VARS_PATH.read_text(encoding="utf-8")
    assert "# command: uv run python scripts/aws_check.py " + " ".join([*BASE, "--write-vars"]) in text
    assert "# date: 25/11/2026" in text
    assert _defaults(text) == {
        "region": "eu-west-2",
        "account_id": ACCOUNT,
        "project": "gym-coach",
        "min_similarity": 0.35,
        "answer_model_id": HAIKU_ID,
        "embed_model_id": TITAN_ID,
    }
    assert re.search(r'variable "min_similarity" \{[^}]*type        = number', text)
    sess.done()


def _defaults(text: str) -> dict:
    blocks = re.findall(r'^variable "(\w+)" \{\n(.*?)^\}', text, flags=re.MULTILINE | re.DOTALL)
    names = [name for name, _ in blocks]
    assert len(names) == len(set(names)), "one variable block each"
    out = {}
    for name, body in blocks:
        m = re.search(r"^  default     = (.+)$", body, flags=re.MULTILINE)
        out[name] = None if m is None else json.loads(m.group(1))
    return out


def test_committed_variables_tf_is_the_renderers_output_with_no_model_defaults():
    text = (ROOT / "infra" / "variables.tf").read_text(encoding="utf-8")
    command = re.search(r"^# command: (.*)$", text, flags=re.MULTILINE).group(1)
    day = re.search(r"^# date: (.*)$", text, flags=re.MULTILINE).group(1)
    values = _defaults(text)
    reading = aws_check.Reading(values["region"], values["account_id"],
                                values["answer_model_id"], values["embed_model_id"])
    assert aws_check.render_variables(reading, command, day) == text
    assert values["region"] == "eu-west-2" and values["account_id"] == ACCOUNT
    assert values["project"] == "gym-coach" and values["min_similarity"] == 0.35
    if values["answer_model_id"] is None or values["embed_model_id"] is None:
        # the offline 2a file: no model id is typed; the description names who fills it
        assert values["answer_model_id"] is None and values["embed_model_id"] is None
        assert text.count("job ticket 2 fills it from the account") == 2


# --- the state bucket ------------------------------------------------------------------------------


def test_state_bucket_created_with_location_versioning_and_public_access_block(capsys):
    sess = FakeSession()
    _identity(sess)
    _credits(sess)
    _bedrock(sess)
    _vectors(sess)
    st = sess.stub("s3")
    st.add_client_error("head_bucket", service_error_code="404", http_status_code=404,
                        expected_params={"Bucket": BUCKET, "ExpectedBucketOwner": ACCOUNT})
    st.add_response("create_bucket", {"Location": f"/{BUCKET}"},
                    {"Bucket": BUCKET,
                     "CreateBucketConfiguration": {"LocationConstraint": "eu-west-2"}})
    # round 2: the public-access block is put BEFORE versioning (Stubber enforces the order)
    st.add_response("put_public_access_block", {},
                    {"Bucket": BUCKET, "ExpectedBucketOwner": ACCOUNT,
                     "PublicAccessBlockConfiguration": {
                         "BlockPublicAcls": True, "IgnorePublicAcls": True,
                         "BlockPublicPolicy": True, "RestrictPublicBuckets": True}})
    st.add_response("put_bucket_versioning", {},
                    {"Bucket": BUCKET, "VersioningConfiguration": {"Status": "Enabled"},
                     "ExpectedBucketOwner": ACCOUNT})
    assert _run(sess, "--create-state-bucket") == 0
    assert (f"tfstate bucket: ok ({BUCKET} created in eu-west-2: versioning on, public access "
            "blocked)") in capsys.readouterr().out
    sess.done()


def test_state_bucket_that_exists_and_is_his_is_a_no_op(capsys):
    sess = _all_ok()  # head_bucket answers; any create/put call would be an unstubbed error
    assert _run(sess, "--create-state-bucket") == 0
    assert f"tfstate bucket: ok ({BUCKET} exists, owner {ACCOUNT})" in capsys.readouterr().out
    sess.done()


def test_state_bucket_owned_by_someone_else_fails_and_creates_nothing(capsys):
    sess = FakeSession()
    _identity(sess)
    _credits(sess)
    _bedrock(sess)
    _vectors(sess)
    sess.stub("s3").add_client_error("head_bucket", service_error_code="403", http_status_code=403)
    assert _run(sess, "--create-state-bucket") == 1
    assert "tfstate bucket: FAIL" in capsys.readouterr().out
    sess.done()


def test_missing_state_bucket_without_the_flag_fails_and_creates_nothing(capsys):
    sess = FakeSession()
    _identity(sess)
    _credits(sess)
    _bedrock(sess)
    _vectors(sess)
    sess.stub("s3").add_client_error("head_bucket", service_error_code="404", http_status_code=404)
    assert _run(sess) == 1
    assert "re-run with --create-state-bucket" in capsys.readouterr().out
    sess.done()


def test_backend_tf_is_the_s3_backend_on_the_checkers_bucket():
    text = (ROOT / "infra" / "backend.tf").read_text(encoding="utf-8")
    body = re.search(r'backend "s3" \{\n(.*?)\n  \}', text, flags=re.DOTALL).group(1)
    attrs = dict(re.findall(r"^\s+(\w+)\s+= (.+)$", body, flags=re.MULTILINE))
    assert attrs == {
        "bucket": json.dumps(aws_check.state_bucket_name(ACCOUNT)),
        "key": '"b1/terraform.tfstate"',
        "region": '"eu-west-2"',
        "use_lockfile": "true",
    }


# --- no key material -------------------------------------------------------------------------------


@pytest.mark.parametrize("extra", [[], ["--json"]])
def test_no_access_key_id_is_ever_printed(capsys, extra):
    sess = _all_ok()
    assert _run(sess, *extra) == 0
    captured = capsys.readouterr()
    assert FAKE_KEY_ID not in captured.out and FAKE_KEY_ID not in captured.err
    assert "fake-secret" not in captured.out
    if extra:
        report = json.loads(captured.out)
        assert report["exit"] == 0 and report["answer_model"]["id"] == HAIKU_ID
    sess.done()


# --- round 2: the credit floor never passes an unusable figure ------------------------------------


@pytest.mark.parametrize("typed", ["nan", "NaN", "inf", "-inf", "-5", "-0.01", "fifty"])
def test_typed_credits_that_are_not_a_finite_amount_are_an_argparse_error(capsys, typed):
    sess = FakeSession()  # nothing stubbed: any client call would fail the test
    with pytest.raises(SystemExit) as stop:
        _run(sess, f"--credits-usd={typed}")
    assert stop.value.code == 2
    err = capsys.readouterr().err
    assert "--credits-usd" in err and "is not a finite USD amount >= 0" in err
    assert sess.clients == {}
    assert not aws_check.VARS_PATH.exists()


@pytest.mark.parametrize(("amount", "unit"), [
    (float("nan"), "USD"), (float("inf"), "USD"), (-1.0, "USD"), (120.0, "EUR")])
def test_an_unusable_api_balance_is_unknown_and_refused_with_the_ask(capsys, amount, unit):
    sess = FakeSession()
    _identity(sess)
    _credits(sess, amount=amount, unit=unit)
    assert _run(sess, "--write-vars") == 3
    out = capsys.readouterr().out
    assert "credits: FAIL - UNKNOWN (console)" in out
    assert "ledger item 1091" in out and "--credits-usd" in out
    assert "bedrock" not in sess.clients
    assert not aws_check.VARS_PATH.exists()
    sess.done()


def test_a_string_api_amount_is_unknown_and_refused(capsys):
    # Stubber's validator refuses a string for a double, so a plain fake answers instead.
    sess = FakeSession()
    _identity(sess)
    sess.stub("ce", "us-east-1").add_response(
        "get_cost_and_usage",
        {"ResultsByTime": [{"Total": {"UnblendedCost": {"Amount": "0.42", "Unit": "USD"}}}]},
        CE_PARAMS)
    sess.clients["freetier"] = Answers(get_account_plan_state=_plan_state("120"))
    assert _run(sess) == 3
    out = capsys.readouterr().out
    assert "credits: FAIL - UNKNOWN (console) - remaining credit '120' is not a finite" in out
    assert "bedrock" not in sess.clients
    sess.done()


def test_an_unusable_api_balance_falls_to_the_typed_ledger_figure(capsys):
    sess = _all_ok(amount=float("nan"))
    assert _run(sess, "--credits-usd", "80") == 0
    assert "credits: USD 80.00 remaining (source: ledger 1091 via --credits-usd" in (
        capsys.readouterr().out)
    sess.done()


@pytest.mark.parametrize(("api", "typed", "code"), [(30.0, "100", 3), (120.0, "10", 0)])
def test_a_typed_figure_never_overrides_a_balance_the_api_returned(capsys, api, typed, code):
    sess = FakeSession() if code else _all_ok(amount=api)
    if code:
        _identity(sess)
        _credits(sess, amount=api)
    assert _run(sess, "--credits-usd", typed) == code
    out = capsys.readouterr().out
    assert f"--credits-usd {float(typed):.2f} ignored: the API balance decides" in out
    assert f"USD {api:.2f} remaining (source: API freetier GetAccountPlanState" in out
    if code:
        assert 'SPEC section 6: "Stop and ask if credits fall below $50."' in out
        assert "bedrock" not in sess.clients
    sess.done()


def test_exactly_50_dollars_passes(capsys):
    sess = _all_ok(amount=50.0)
    assert _run(sess) == 0
    assert "credits: USD 50.00 remaining" in capsys.readouterr().out
    sess.done()


def test_49_999_is_refused_and_the_message_prints_the_real_figure(capsys):
    sess = FakeSession()
    _identity(sess)
    _credits(sess, amount=49.999)
    assert _run(sess) == 3
    out = capsys.readouterr().out
    assert "REFUSED: credits USD 49.999 < USD 50" in out
    assert "USD 50.00 <" not in out
    sess.done()


# --- round 2: every client error is a named line, never a traceback --------------------------------


def test_an_sts_error_is_a_refusal_and_calls_nothing_else(capsys):
    sess = FakeSession()
    sess.stub("sts").add_client_error("get_caller_identity", service_error_code="ExpiredToken",
                                      http_status_code=403)
    assert _run(sess) == 3
    out = capsys.readouterr().out
    assert "account: FAIL - sts get_caller_identity ExpiredToken - the account is unproven" in out
    assert "REFUSED: account unproven" in out
    assert list(sess.clients) == ["sts"]
    sess.done()


def test_no_credentials_is_a_named_refusal(capsys):
    from botocore.exceptions import NoCredentialsError

    sess = FakeSession()
    sess.clients["sts"] = Raising(NoCredentialsError())
    assert _run(sess) == 3
    out = capsys.readouterr().out
    assert "account: FAIL - sts get_caller_identity NoCredentialsError" in out
    assert list(sess.clients) == ["sts"]


def test_a_missing_profile_is_a_named_refusal(capsys):
    # no session injected: main builds boto3.Session(profile_name=...) over the empty tmp config
    assert aws_check.main(BASE, today=TODAY) == 3
    out = capsys.readouterr().out
    assert "account: FAIL - profile gym-coach ProfileNotFound - the account is unproven" in out


def test_a_cost_explorer_error_is_a_named_fail(capsys):
    sess = FakeSession()
    _identity(sess)
    _credits(sess, ce_error="AccessDeniedException")
    _bedrock(sess)
    _vectors(sess)
    _bucket_exists(sess)
    assert _run(sess, "--write-vars") == 1
    out = capsys.readouterr().out
    assert "spend month-to-date: FAIL - get_cost_and_usage AccessDeniedException" in out
    assert "RESULT: FAIL (spend month-to-date)" in out
    assert not aws_check.VARS_PATH.exists()
    sess.done()


def test_freetier_access_denied_is_unknown_console(capsys):
    sess = FakeSession()
    _identity(sess)
    _credits(sess, freetier_error="AccessDeniedException")
    assert _run(sess) == 3
    out = capsys.readouterr().out
    assert ("credits: FAIL - UNKNOWN (console) - get_account_plan_state AccessDeniedException"
            in out)
    assert "bedrock" not in sess.clients
    sess.done()


def test_bedrock_errors_are_named_fails(capsys):
    sess = FakeSession()
    _identity(sess)
    _credits(sess)
    st = sess.stub("bedrock")
    st.add_client_error("list_inference_profiles", service_error_code="ThrottlingException",
                        http_status_code=429)
    st.add_client_error("list_foundation_models", service_error_code="AccessDeniedException",
                        http_status_code=403)
    _vectors(sess)
    _bucket_exists(sess)
    assert _run(sess) == 1
    out = capsys.readouterr().out
    assert "answer model, Claude Haiku 5.5 (EU geo inference profile): FAIL - " \
           "list_inference_profiles ThrottlingException" in out
    assert "embed model, Titan Text Embeddings V2 (in-region, on demand): FAIL - " \
           "list_foundation_models AccessDeniedException" in out
    assert "RESULT: FAIL (answer model, embed model)" in out
    sess.done()


def test_an_s3vectors_error_is_a_named_fail(capsys):
    sess = FakeSession()
    _identity(sess)
    _credits(sess)
    _bedrock(sess)
    sess.stub("s3vectors").add_client_error("list_vector_buckets",
                                            service_error_code="AccessDeniedException",
                                            http_status_code=403)
    _bucket_exists(sess)
    assert _run(sess) == 1
    assert "s3vectors: FAIL - list_vector_buckets AccessDeniedException" in capsys.readouterr().out
    sess.done()


def _up_to_s3(sess: FakeSession) -> None:
    _identity(sess)
    _credits(sess)
    _bedrock(sess)
    _vectors(sess)


def test_an_s3_connection_error_is_a_named_fail(capsys):
    from botocore.exceptions import EndpointConnectionError

    sess = FakeSession()
    _up_to_s3(sess)
    sess.clients["s3"] = Raising(EndpointConnectionError(endpoint_url="https://fixture.invalid"))
    assert _run(sess, "--create-state-bucket") == 1
    assert f"tfstate bucket: FAIL - {BUCKET}: head_bucket EndpointConnectionError" in (
        capsys.readouterr().out)
    sess.done()


# --- round 2: the state bucket is verified, completed, and a midway failure is named ---------------


def _fresh_bucket(sess: FakeSession) -> Stubber:
    st = sess.stub("s3")
    st.add_client_error("head_bucket", service_error_code="404", http_status_code=404,
                        expected_params=OWNED)
    st.add_response("create_bucket", {"Location": f"/{BUCKET}"},
                    {"Bucket": BUCKET,
                     "CreateBucketConfiguration": {"LocationConstraint": "eu-west-2"}})
    return st


def test_a_failure_after_create_bucket_names_the_step_and_the_rerun(capsys):
    sess = FakeSession()
    _up_to_s3(sess)
    st = _fresh_bucket(sess)
    st.add_client_error("put_public_access_block", service_error_code="AccessDenied",
                        http_status_code=403)  # versioning is never attempted after it
    assert _run(sess, "--create-state-bucket", "--write-vars") == 1
    out = capsys.readouterr().out
    assert (f"tfstate bucket: FAIL - {BUCKET} created, then put_public_access_block AccessDenied "
            "failed - re-run with --create-state-bucket to complete it") in out
    assert not aws_check.VARS_PATH.exists()
    sess.done()


def test_a_versioning_failure_after_create_names_that_step(capsys):
    sess = FakeSession()
    _up_to_s3(sess)
    st = _fresh_bucket(sess)
    st.add_response("put_public_access_block", {},
                    {**OWNED, "PublicAccessBlockConfiguration": PAB_ON})
    st.add_client_error("put_bucket_versioning", service_error_code="AccessDenied",
                        http_status_code=403)
    assert _run(sess, "--create-state-bucket") == 1
    assert f"{BUCKET} created, then put_bucket_versioning AccessDenied failed" in (
        capsys.readouterr().out)
    sess.done()


def test_an_existing_complete_bucket_is_head_and_two_reads_only(capsys):
    sess = FakeSession()
    _up_to_s3(sess)
    _bucket_exists(sess)  # head, get_public_access_block, get_bucket_versioning - no put stubbed
    assert _run(sess, "--create-state-bucket") == 0
    assert f"tfstate bucket: ok ({BUCKET} exists, owner {ACCOUNT})" in capsys.readouterr().out
    sess.done()  # all three reads were made


@pytest.mark.parametrize(("pab", "versioning", "lacking"), [
    (None, "Enabled", "public access block"),
    ({**PAB_ON, "RestrictPublicBuckets": False}, "Enabled", "public access block"),
    (PAB_ON, "Suspended", "versioning"),
    (PAB_ON, None, "versioning"),
])
def test_an_existing_bucket_lacking_a_guard_fails_without_the_flag(capsys, pab, versioning,
                                                                   lacking):
    sess = FakeSession()
    _up_to_s3(sess)
    _bucket_exists(sess, pab=pab, versioning=versioning)
    assert _run(sess, "--write-vars") == 1
    out = capsys.readouterr().out
    assert (f"tfstate bucket: FAIL - {BUCKET} exists but lacks {lacking} - re-run with "
            "--create-state-bucket to complete it") in out
    assert "RESULT: FAIL (tfstate bucket)" in out
    assert not aws_check.VARS_PATH.exists()
    sess.done()


def test_an_existing_bucket_without_the_block_is_repaired_with_the_flag(capsys):
    sess = FakeSession()
    _up_to_s3(sess)
    st = _bucket_exists(sess, pab=None)
    st.add_response("put_public_access_block", {},
                    {**OWNED, "PublicAccessBlockConfiguration": PAB_ON})
    assert _run(sess, "--create-state-bucket") == 0
    assert f"tfstate bucket: ok ({BUCKET} exists, owner {ACCOUNT}; put public access block)" in (
        capsys.readouterr().out)
    sess.done()


def test_an_existing_bucket_lacking_both_puts_the_block_before_versioning(capsys):
    sess = FakeSession()
    _up_to_s3(sess)
    st = _bucket_exists(sess, pab=None, versioning="Suspended")
    st.add_response("put_public_access_block", {},
                    {**OWNED, "PublicAccessBlockConfiguration": PAB_ON})
    st.add_response("put_bucket_versioning", {},
                    {**OWNED, "VersioningConfiguration": {"Status": "Enabled"}})
    assert _run(sess, "--create-state-bucket") == 0
    assert "put public access block and versioning)" in capsys.readouterr().out
    sess.done()


def test_an_unreadable_guard_on_an_existing_bucket_is_a_named_fail(capsys):
    sess = FakeSession()
    _up_to_s3(sess)
    st = sess.stub("s3")
    st.add_response("head_bucket", {}, OWNED)
    st.add_response("get_public_access_block", {"PublicAccessBlockConfiguration": PAB_ON}, OWNED)
    st.add_client_error("get_bucket_versioning", service_error_code="AccessDenied",
                        http_status_code=403)
    assert _run(sess, "--create-state-bucket") == 1
    assert f"tfstate bucket: FAIL - {BUCKET}: get_bucket_versioning AccessDenied" in (
        capsys.readouterr().out)
    sess.done()


# --- round 2: pins the verifier found right ------------------------------------------------------


def test_an_ambiguous_haiku_match_is_a_named_fail_and_writes_nothing(capsys):
    twin = _profile("eu.vendor.claude-haiku-5-5-fixture-v2:0", "EU Claude Haiku 5.5 v2")
    sess = FakeSession()
    _identity(sess)
    _credits(sess)
    _bedrock(sess, profiles=[HAIKU, twin, *OTHERS])
    _vectors(sess)
    _bucket_exists(sess)
    assert _run(sess, "--write-vars") == 1
    out = capsys.readouterr().out
    assert "answer model, Claude Haiku 5.5 (EU geo inference profile): FAIL - ambiguous: 2" in out
    assert HAIKU_ID in out and "fixture-v2:0" in out
    assert not aws_check.VARS_PATH.exists()
    sess.done()


@pytest.mark.parametrize("arn", [
    f"arn:aws:iam::{ACCOUNT}:root",
    f"arn:aws-us-gov:iam::{ACCOUNT}:root",
    f"arn:aws-cn:iam::{ACCOUNT}:root",
])
def test_root_in_every_partition_is_refused(capsys, arn):
    sess = FakeSession()
    _identity(sess, arn=arn)
    assert _run(sess) == 3
    assert "REFUSED: root credentials" in capsys.readouterr().out
    assert list(sess.clients) == ["sts"]
    sess.done()


@pytest.mark.parametrize("arn", [
    f"arn:aws:sts::{ACCOUNT}:assumed-role/root/root",
    f"arn:aws:sts::{ACCOUNT}:federated-user/root",
    f"arn:aws:iam::{ACCOUNT}:user/root",
])
def test_a_principal_merely_named_root_is_not_taken_for_root(capsys, arn):
    sess = _all_ok(arn=arn)
    assert _run(sess) == 0
    assert f"account: {ACCOUNT} ({arn})" in capsys.readouterr().out
    sess.done()
