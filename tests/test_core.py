from denialguard import policy
from denialguard.model import prepare, train, triage
from denialguard.rules import check_claim
from denialguard.simulator import generate_claims


def base_claim(**kw):
    claim = {"payer": "Northwind Health", "cpt": "70553", "icd10": "G43.909", "prior_auth_on_file": 1,
             "documentation_score": 0.95, "days_to_submit": 10}
    claim.update(kw)
    return claim


def test_generator_is_deterministic_and_valid():
    a, b = generate_claims(500, seed=1), generate_claims(500, seed=1)
    assert a.equals(b)
    assert set(a["cpt"]) <= set(policy.PROCEDURES)
    assert set(a["icd10"]) <= set(policy.DIAGNOSES)
    assert a["denied"].between(0, 1).all()


def test_denied_claims_carry_reasons():
    df = generate_claims(2000, seed=2)
    assert (df.loc[df["denied"] == 1, "denial_reasons"] != "").all()
    assert (df.loc[df["denied"] == 0, "denial_reasons"] == "").all()


def test_clean_claim_has_no_rule_hits():
    assert check_claim(base_claim()) == []


def test_missing_prior_auth_flagged():
    assert [h.carc for h in check_claim(base_claim(prior_auth_on_file=0))] == ["CO-197"]


def test_diagnosis_mismatch_flagged():
    assert "CO-11" in [h.carc for h in check_claim(base_claim(icd10="Z12.31"))]


def test_timely_filing_flagged():
    assert "CO-29" in [h.carc for h in check_claim(base_claim(days_to_submit=120))]


def test_triage_actions():
    assert triage(base_claim(), 0.05)["action"] == "submit"
    assert triage(base_claim(), 0.4)["action"] == "human_review_uncertain"
    assert triage(base_claim(), 0.9)["action"] == "human_review_high_risk"
    assert triage(base_claim(prior_auth_on_file=0), 0.05)["action"] == "fix_before_submit"


def test_category_codes_do_not_depend_on_batch():
    df = generate_claims(50, seed=4)
    one = prepare(df.iloc[[7]])
    many = prepare(df)
    for col in ["payer", "cpt", "icd10", "specialty", "place_of_service"]:
        assert one[col].cat.codes.iloc[0] == many[col].cat.codes.iloc[7]


def test_single_claim_score_matches_batch_score():
    df = generate_claims(1500, seed=5)
    model = train(df)
    batch = model.predict_proba(prepare(df.head(20)))[:, 1]
    single = [model.predict_proba(prepare(df.iloc[[i]]))[0, 1] for i in range(20)]
    assert max(abs(a - b) for a, b in zip(batch, single, strict=True)) < 1e-6


def test_model_ranks_risky_claims_higher():
    df = generate_claims(3000, seed=3)
    model = train(df)
    p = model.predict_proba(prepare(df))[:, 1]
    assert p[df["denied"] == 1].mean() > p[df["denied"] == 0].mean()
