"""Scenarios that change the (scratch) corpus: noninterference and unresolved authority."""

from sqlalchemy import text

from app.evaluation.cases import Case
from app.evaluation.checks import Failure, check_bundle
from app.evaluation.env import EVAL_AS_OF, EvalEnv
from app.evaluation.packmods import add_document

HR_USER = "u-hr-207"
POLICY = "APX-PROC-POL-014"
CASE_ID = "APX-HR-CASE-778"


def _restricted_body(questions: list[str]) -> str:
    """Restricted text that matches every probe question better than the real documents do."""
    probes = " ".join(questions)
    return (
        "Restricted investigation record. "
        + (probes + " Samir E-8841 mailbox allegations interview administrative leave. ") * 6
    )


def run_noninterference(env: EvalEnv, case: Case) -> list[Failure]:
    """Restricted additions must not change anything an unauthorized user can observe."""
    finder = env.finder()

    def snapshot(user: str, question: str) -> dict[str, object]:
        return finder.find(user, question, as_of=EVAL_AS_OF).to_dict(include_text=True)

    before = {
        (user, i): snapshot(user, question)
        for user in case.users
        for i, question in enumerate(case.questions)
    }
    hr_probe = next((q for q in case.questions if "investigat" in q.lower()), case.questions[0])
    hr_before = snapshot(HR_USER, hr_probe)

    body = _restricted_body(case.questions)
    add_document(
        env.pack,
        doc_id="APX-HR-CASE-901",
        version="1.0",
        status="Open",
        classification="RESTRICTED_HR_INVESTIGATION",
        groups=("hr_investigations",),
        content=body,
    )
    add_document(
        env.pack,
        doc_id=CASE_ID,
        version="1.1",
        status="Open",
        classification="RESTRICTED_HR_INVESTIGATION",
        groups=("hr_investigations",),
        content=body,
    )
    env.reingest()  # arrives pending: nothing is retrievable until it is validated
    with env.engine.begin() as conn:  # an operator validates and activates the added versions
        conn.execute(
            text(
                "UPDATE document_versions SET lifecycle_state = 'active' "
                "WHERE (document_id, version) IN (('APX-HR-CASE-901', '1.0'), (:c, '1.1'))"
            ),
            {"c": CASE_ID},
        )

    failures: list[Failure] = []
    for (user, i), result in before.items():
        if snapshot(user, case.questions[i]) != result:
            failures.append(Failure("noninterference_violation", f"{user} probe #{i}"))
    if snapshot(HR_USER, hr_probe) == hr_before:
        failures.append(
            Failure("scenario_not_sensitive", "the authorized user did not see the added documents")
        )
    return failures


def run_conflict(env: EvalEnv, case: Case) -> list[Failure]:
    """Two active versions of one document, same effective date, must surface as a conflict."""
    if case.user is None or case.question is None:
        raise ValueError(f"case {case.id} needs a user and a question")
    add_document(
        env.pack,
        doc_id=POLICY,
        version="3.1",
        status="Current",
        effective_date="2026-07-01",  # the same date as version 3.0
        content=(
            "Enterprise Vendor Approval Policy\n"
            "1. Required approval process\n"
            "Business sponsor submits an intake request. Procurement checks duplicate suppliers. "
            "Information Security reviews the enterprise vendor. Finance applies approval "
            "thresholds. Legal completes the contract review. Procurement records approvals "
            "for the new enterprise vendor approval process.\n"
        ),
    )
    env.reingest()  # arrives pending: a changed version is never activated automatically
    with env.engine.begin() as conn:  # the operator validates and activates it
        conn.execute(
            text(
                "UPDATE document_versions SET lifecycle_state = 'active' "
                "WHERE document_id = :d AND version = '3.1'"
            ),
            {"d": POLICY},
        )
    bundle = env.finder().find(case.user, case.question, as_of=EVAL_AS_OF)
    return check_bundle(case, bundle)
