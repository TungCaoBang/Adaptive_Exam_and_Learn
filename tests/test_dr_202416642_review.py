"""Independent DR review regression tests (MSSV 202416642 — SE_18 VISE).

Covers:
- DR-F01 (L3): POST /quiz with abandoned attempt_id silently spawns a completed attempt;
               _grade_and_finalize_attempt wipes valid saved answer on invalid option ID.
- DR-F02 (L3): Cross-subject corruption when updating assessment/material/lesson subject_id
               (orphaned internal __assessment_* LearningRule rows and stale target_material_id).
- DR-F03 (L2): Unescaped '_' wildcard in SQL LIKE hides user LearningRule 'myassessment_1'
               from admin listing and recommendation engine.
- DR-F04 (L2): GET /api/admin/overview subject_breakdown counts internal __ADAPTIVE_ENGINE__
               containers, mismatching kpis.assessments_total.
"""

from datetime import datetime, timedelta, timezone

from sqlalchemy import select

from app.common.adaptive import (
    ADAPTIVE_MARKER,
    ASSESSMENT_LESSON_PREFIX,
    ASSESSMENT_MATERIAL_PREFIX,
    ASSESSMENT_TOPIC_PREFIX,
    analyze_attempt_recommendations,
    get_assessment_links_batch,
    sync_assessment_links,
)
from app.extensions import db
from app.library.routes import _grade_and_finalize_attempt
from app.models import (
    Assessment,
    AssessmentQuestion,
    Attempt,
    AttemptAnswer,
    LearningRule,
    Lesson,
    Material,
    Question,
    QuestionOption,
    Subject,
    User,
)


def _mk_user(email: str, role: str) -> User:
    u = User(email=email, full_name=email.split("@")[0], role=role)
    u.set_password("DrTest@1234")
    db.session.add(u)
    db.session.flush()
    return u


def _mk_subject(code: str, name: str) -> Subject:
    s = Subject(code=code, name=name, is_active=True)
    db.session.add(s)
    db.session.flush()
    return s


def _mk_lesson(subject_id: int, code: str, title: str) -> Lesson:
    ls = Lesson(subject_id=subject_id, code=code, title=title, order_num=1, status="published")
    db.session.add(ls)
    db.session.flush()
    return ls


def _mk_material(subject_id: int, title: str) -> Material:
    m = Material(
        subject_id=subject_id,
        title=title,
        file_url=f"https://example.org/{title.replace(' ', '_')}.pdf",
        difficulty=5.0,
        is_active=True,
    )
    db.session.add(m)
    db.session.flush()
    return m


def _mk_question(subject_id: int, content: str, topic: str = "Topic A"):
    q = Question(subject_id=subject_id, topic=topic, content=content, difficulty=5.0, is_active=True)
    db.session.add(q)
    db.session.flush()
    ok = QuestionOption(question_id=q.id, content="Right", is_correct=True)
    bad = [
        QuestionOption(question_id=q.id, content=f"Wrong {i}", is_correct=False)
        for i in range(1, 4)
    ]
    db.session.add_all([ok, *bad])
    db.session.flush()
    return q, ok, bad[0]


def _login(client, user_id: int):
    with client.session_transaction() as sess:
        sess.clear()
        sess["user_id"] = user_id


def test_dr_f01a_post_quiz_rejects_abandoned_attempt(client):
    """Submitting a stale abandoned attempt via POST /quiz must NOT spawn a new completed attempt."""
    with client.application.app_context():
        student = _mk_user("dr_f01a@example.com", "student")
        subj = _mk_subject("DR101", "DR Subject 1")
        q, ok, _ = _mk_question(subj.id, "Q1")
        assess = Assessment(
            subject_id=subj.id, title="Quiz DR1", type="quiz",
            duration_minutes=30, pass_score=50, is_active=True,
        )
        db.session.add(assess)
        db.session.flush()
        db.session.add(AssessmentQuestion(assessment_id=assess.id, question_id=q.id, order_num=1, points=1.0))
        abandoned = Attempt(
            user_id=student.id,
            assessment_id=assess.id,
            total_questions=1,
            correct_answers=0,
            score=None,
            start_time=datetime.now(timezone.utc) - timedelta(hours=2),
            status="abandoned",
        )
        db.session.add(abandoned)
        db.session.commit()
        abandoned_id, assess_id, q_id, ok_id, student_id = abandoned.id, assess.id, q.id, ok.id, student.id

    _login(client, student_id)
    res = client.post(
        f"/quiz?id={assess_id}",
        data={"attempt_id": str(abandoned_id), f"question_{q_id}": str(ok_id)},
        follow_redirects=False,
    )
    assert res.status_code == 409, f"Expected 409 for abandoned attempt, got {res.status_code} (loc={res.headers.get('Location')})"

    with client.application.app_context():
        attempts = db.session.scalars(select(Attempt).where(Attempt.assessment_id == assess_id)).all()
        assert len(attempts) == 1
        assert attempts[0].id == abandoned_id
        assert attempts[0].status == "abandoned"


def test_dr_f01b_grade_preserves_saved_answer_on_invalid_option(client):
    """Invalid option ID in submit payload must not wipe an already auto-saved valid answer."""
    with client.application.app_context():
        student = _mk_user("dr_f01b@example.com", "student")
        subj = _mk_subject("DR102", "DR Subject 2")
        q, ok, _ = _mk_question(subj.id, "Q2")
        assess = Assessment(
            subject_id=subj.id, title="Quiz DR2", type="quiz",
            duration_minutes=30, pass_score=50, is_active=True,
        )
        db.session.add(assess)
        db.session.flush()
        db.session.add(AssessmentQuestion(assessment_id=assess.id, question_id=q.id, order_num=1, points=1.0))
        att = Attempt(
            user_id=student.id,
            assessment_id=assess.id,
            total_questions=1,
            correct_answers=0,
            score=None,
            start_time=datetime.now(timezone.utc),
            status="in_progress",
        )
        db.session.add(att)
        db.session.flush()
        db.session.add(AttemptAnswer(attempt_id=att.id, question_id=q.id, selected_option_id=ok.id, is_correct=None))
        db.session.commit()

        _grade_and_finalize_attempt(att, assess, answers_payload={q.id: 999999})
        db.session.refresh(att)
        saved = db.session.scalar(
            select(AttemptAnswer).where(AttemptAnswer.attempt_id == att.id, AttemptAnswer.question_id == q.id)
        )
        assert saved.selected_option_id == ok.id
        assert saved.is_correct is True
        assert att.correct_answers == 1
        assert att.score == 100.0


def test_dr_f02a_update_assessment_subject_syncs_internal_rules(client):
    """Moving an assessment to another subject must not leave orphaned internal rules in the old subject."""
    with client.application.app_context():
        admin = _mk_user("dr_f02a@example.com", "admin")
        s1 = _mk_subject("DR201", "Subj 1")
        s2 = _mk_subject("DR202", "Subj 2")
        l1 = _mk_lesson(s1.id, "L1", "Lesson 1")
        m1 = _mk_material(s1.id, "Mat 1")
        assess = Assessment(
            subject_id=s1.id, title="Move Me", type="quiz",
            duration_minutes=20, pass_score=50, is_active=True,
        )
        db.session.add(assess)
        db.session.flush()
        sync_assessment_links(assess, topic="Topic Keep", lesson_ids=[l1.id], material_ids=[m1.id])
        db.session.commit()
        aid, s1_id, s2_id, admin_id = assess.id, s1.id, s2.id, admin.id

    _login(client, admin_id)
    res = client.put(f"/api/admin/assessments/{aid}", json={"subject_id": s2_id})
    assert res.status_code == 200

    with client.application.app_context():
        old_rules = db.session.scalars(
            select(LearningRule).where(LearningRule.subject_id == s1_id)
        ).all()
        assert old_rules == [], f"Orphaned internal rules left in old subject: {[r.trigger_condition for r in old_rules]}"
        links = get_assessment_links_batch([aid])[aid]
        assert links["explicit_topic"] == "Topic Keep"
        assert links["lesson_ids"] == []
        assert links["material_ids"] == []


def test_dr_f02b_update_material_subject_cleans_learning_rules(client):
    """Moving a material to another subject must clean cross-subject LearningRule references."""
    with client.application.app_context():
        admin = _mk_user("dr_f02b@example.com", "admin")
        s1 = _mk_subject("DR203", "Subj 3")
        s2 = _mk_subject("DR204", "Subj 4")
        m1 = _mk_material(s1.id, "Move Mat")
        assess = Assessment(
            subject_id=s1.id, title="Quiz M", type="quiz",
            duration_minutes=20, pass_score=50, is_active=True,
        )
        db.session.add(assess)
        db.session.flush()
        sync_assessment_links(assess, material_ids=[m1.id])
        ped_rule = LearningRule(
            subject_id=s1.id,
            trigger_condition="score_below:60",
            recommended_action="Read Move Mat",
            target_material_id=m1.id,
        )
        db.session.add(ped_rule)
        db.session.commit()
        mid, s2_id, ped_id, aid, admin_id = m1.id, s2.id, ped_rule.id, assess.id, admin.id

    _login(client, admin_id)
    res = client.put(f"/api/admin/materials/{mid}", json={"subject_id": s2_id})
    assert res.status_code == 200

    with client.application.app_context():
        refreshed_ped = db.session.get(LearningRule, ped_id)
        assert refreshed_ped.target_material_id is None
        internal_left = db.session.scalars(
            select(LearningRule).where(
                LearningRule.trigger_condition == f"{ASSESSMENT_MATERIAL_PREFIX}{aid}",
                LearningRule.target_material_id == mid,
            )
        ).all()
        assert internal_left == []


def test_dr_f02c_update_lesson_subject_cleans_internal_assessment_link(client):
    """Moving a lesson to another subject must delete stale __assessment_lesson__ links and validate subject."""
    with client.application.app_context():
        admin = _mk_user("dr_f02c@example.com", "admin")
        s1 = _mk_subject("DR205", "Subj 5")
        s2 = _mk_subject("DR206", "Subj 6")
        l1 = _mk_lesson(s1.id, "LMOVE", "Lesson Move")
        assess = Assessment(
            subject_id=s1.id, title="Quiz L", type="quiz",
            duration_minutes=20, pass_score=50, is_active=True,
        )
        db.session.add(assess)
        db.session.flush()
        sync_assessment_links(assess, lesson_ids=[l1.id])
        db.session.commit()
        lid, s2_id, aid, admin_id = l1.id, s2.id, assess.id, admin.id

    _login(client, admin_id)
    res_bad = client.put(f"/api/admin/lessons/{lid}", json={"subject_id": 999999})
    assert res_bad.status_code == 400
    assert "Môn học" in res_bad.get_json()["message"]

    res = client.put(f"/api/admin/lessons/{lid}", json={"subject_id": s2_id})
    assert res.status_code == 200

    with client.application.app_context():
        stale = db.session.scalars(
            select(LearningRule).where(
                LearningRule.trigger_condition == f"{ASSESSMENT_LESSON_PREFIX}{aid}:{lid}"
            )
        ).all()
        assert stale == []


def test_dr_f03_learning_rule_like_wildcard_escaped(client):
    """A valid trigger_condition like 'myassessment_1' must NOT match internal '__assessment_%' LIKE."""
    with client.application.app_context():
        admin = _mk_user("dr_f03@example.com", "admin")
        s1 = _mk_subject("DR301", "Subj Wild")
        db.session.commit()
        s1_id, admin_id = s1.id, admin.id

    _login(client, admin_id)
    create_res = client.post(
        "/api/admin/learning-rules",
        json={
            "subject_id": s1_id,
            "trigger_condition": "myassessment_1",
            "recommended_action": "Review basics",
        },
    )
    assert create_res.status_code == 201
    created_id = create_res.get_json()["data"]["id"]

    list_res = client.get(f"/api/admin/learning-rules?subject_id={s1_id}")
    assert list_res.status_code == 200
    items = list_res.get_json()["data"]
    assert any(it["id"] == created_id for it in items), (
        f"Created rule id={created_id} ('myassessment_1') vanished from listing due to unescaped LIKE '_'"
    )


def test_dr_f04_overview_subject_breakdown_excludes_adaptive_marker(client):
    """subject_breakdown[].assessments must exclude internal __ADAPTIVE_ENGINE__ containers."""
    with client.application.app_context():
        admin = _mk_user("dr_f04@example.com", "admin")
        s1 = _mk_subject("DR401", "Subj KPI")
        real_a = Assessment(
            subject_id=s1.id, title="Real Exam", type="exam",
            duration_minutes=45, pass_score=50, is_active=True,
        )
        internal_a = Assessment(
            subject_id=s1.id, title="Adaptive Hidden", type="practice",
            description=ADAPTIVE_MARKER, duration_minutes=15, pass_score=50, is_active=True,
        )
        db.session.add_all([real_a, internal_a])
        db.session.commit()
        s1_id, admin_id = s1.id, admin.id

    _login(client, admin_id)
    res = client.get("/api/admin/overview")
    assert res.status_code == 200
    data = res.get_json()["data"]
    assert data["kpis"]["assessments_total"] == 1
    row = next(r for r in data["subject_breakdown"] if r["id"] == s1_id)
    assert row["assessments"] == data["kpis"]["assessments_total"], (
        f"subject_breakdown counted {row['assessments']} assessments vs kpis.assessments_total={data['kpis']['assessments_total']}"
    )
