import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def test_production_base_disables_paid_container_insights_and_caps_ecr_images() -> None:
    template = (
        ROOT / "infrastructure/cloudformation/production-agent-base.yaml"
    ).read_text(encoding="utf-8")

    assert "Name: containerInsights\n          Value: disabled" in template
    assert '"countNumber":20' in template
    assert "Name: jubeex-production-ingestion-queue-name" in template
    assert "Name: jubeex-production-scrutiny-queue-name" in template


def test_production_workers_scale_from_queue_and_never_cpu_scale_in() -> None:
    template = (
        ROOT / "infrastructure/cloudformation/production-services.yaml"
    ).read_text(encoding="utf-8")

    assert template.count("DisableScaleIn: true") == 2
    assert template.count("AdjustmentType: ChangeInCapacity") == 2
    assert template.count("AdjustmentType: ExactCapacity") == 2
    assert template.count("MetricIntervalLowerBound: 0") == 2
    assert template.count("MetricIntervalUpperBound: 0") == 2
    assert template.count("ApproximateNumberOfMessagesNotVisible") == 2
    assert template.count("ApproximateNumberOfMessagesDelayed") == 2
    assert template.count("EvaluationPeriods: 10") == 2


def test_deployments_do_not_restore_idle_dev_or_production_workers() -> None:
    workflow = (ROOT / ".github/workflows/deploy.yml").read_text(encoding="utf-8")

    assert "DEV_SERVICES_ENABLED" in workflow
    assert '${{ vars.DEV_SERVICES_ENABLED || \'false\' }}' in workflow
    assert "desired_count=0" in workflow
    assert "ApproximateNumberOfMessagesNotVisible" in workflow
    assert "ApproximateNumberOfMessagesDelayed" in workflow
    assert "if (( backlog > 0 )); then" in workflow
    assert "desired_count=1" in workflow


def test_production_github_role_can_only_read_required_queue_attributes() -> None:
    policy = json.loads(
        (ROOT / "infrastructure/iam/github-actions-production-policy.json").read_text(
            encoding="utf-8"
        )
    )
    statements = policy["Statement"]
    queue_statement = next(
        statement
        for statement in statements
        if statement["Action"] == "sqs:GetQueueAttributes"
    )
    assert queue_statement["Effect"] == "Allow"
    assert set(queue_statement["Resource"]) == {
        "arn:aws:sqs:ap-south-1:893338224943:jubeex-prod-ingestion-jobs",
        "arn:aws:sqs:ap-south-1:893338224943:jubeex-prod-scrutiny-jobs",
    }
