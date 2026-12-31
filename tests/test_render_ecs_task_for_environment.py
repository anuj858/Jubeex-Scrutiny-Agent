from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.render_ecs_task_for_environment import RUNTIME_CONFIG_DEFAULTS, render


def test_render_rewrites_environment_and_secret_references() -> None:
    payload = {
        "taskDefinition": {
            "family": "old",
            "revision": 4,
            "status": "ACTIVE",
            "containerDefinitions": [
                {
                    "name": "worker",
                    "image": "old:tag",
                    "environment": [
                        {"name": "AWS_S3_BUCKET", "value": "old-bucket"},
                        {"name": "JUBEEX_CALLBACK_URL", "value": "old-callback"},
                        {"name": "SCRUTINY_DEFECTS", "value": "D-1"},
                    ],
                    "secrets": [
                        {"name": "OPENROUTER_API_KEY", "valueFrom": "old"},
                        {"name": "LLAMA_CLOUD_API_KEY", "valueFrom": "old"},
                        {"name": "LLAMA_CLOUD_TIER", "valueFrom": "old"},
                        {"name": "JUBEEX_CALLBACK_URL", "valueFrom": "old"},
                        {"name": "JUBEEX_API_KEY", "valueFrom": "old"},
                    ],
                    "logConfiguration": {
                        "logDriver": "awslogs",
                        "options": {"awslogs-group": "/old"},
                    },
                }
            ],
        }
    }

    task = render(
        payload,
        family="jubeex-prod-worker",
        image="example@sha256:" + "a" * 64,
        execution_role_arn="arn:execution",
        task_role_arn="arn:task",
        log_group="/ecs/prod",
        bucket="prod-bucket",
        ingestion_queue_url="https://queue/ingestion",
        scrutiny_queue_url="https://queue/scrutiny",
        callback_url="http://10.0.0.4:8000/api/v1/webhooks/ai-agent",
        pinecone_namespace="jubeex-prod-filings",
        agent_secret_arn="arn:agent",
        llama_secret_arn="arn:llama",
        api_secret_arn="arn:api",
    )

    assert task["family"] == "jubeex-prod-worker"
    assert "revision" not in task
    container = task["containerDefinitions"][0]
    environment = {item["name"]: item["value"] for item in container["environment"]}
    assert environment["AWS_S3_BUCKET"] == "prod-bucket"
    assert environment["SCRUTINY_DEFECTS"] == "all"
    for name, value in RUNTIME_CONFIG_DEFAULTS.items():
        assert environment[name] == value
    assert "JUBEEX_CALLBACK_URL" not in environment
    secrets = {item["name"]: item["valueFrom"] for item in container["secrets"]}
    assert secrets["OPENROUTER_API_KEY"] == "arn:agent:OPENROUTER_API_KEY::"
    assert secrets["LLAMA_CLOUD_API_KEY"] == "arn:llama:LLAMA_CLOUD_API_KEY::"
    assert secrets["JUBEEX_API_KEY"] == "arn:api:JUBEEX_API_KEY::"
    assert not (set(secrets) & set(RUNTIME_CONFIG_DEFAULTS))
    assert "SPLIT_ENGINE" not in secrets
    assert container["logConfiguration"]["options"]["awslogs-group"] == "/ecs/prod"


def test_render_reads_production_catalogue_source_from_agent_secret() -> None:
    payload = {
        "containerDefinitions": [
            {
                "name": "worker",
                "environment": [],
                "secrets": [],
            }
        ]
    }

    task = render(
        payload,
        family="jubeex-prod-worker",
        image="example@sha256:" + "a" * 64,
        execution_role_arn="arn:execution",
        task_role_arn="arn:task",
        log_group="/ecs/prod",
        bucket="prod-bucket",
        ingestion_queue_url="https://queue/ingestion",
        scrutiny_queue_url="https://queue/scrutiny",
        callback_url="http://10.0.0.4/api/v1/webhooks/ai-agent",
        pinecone_namespace="production-jubeex-filings",
        agent_secret_arn="arn:agent",
        llama_secret_arn="arn:llama",
        api_secret_arn="arn:api",
        catalogue_source_from_secret=True,
    )

    container = task["containerDefinitions"][0]
    environment = {item["name"]: item["value"] for item in container["environment"]}
    secrets = {item["name"]: item["valueFrom"] for item in container["secrets"]}
    assert "SCRUTINY_CATALOGUE_SOURCE" not in environment
    assert (
        secrets["SCRUTINY_CATALOGUE_SOURCE"] == "arn:agent:SCRUTINY_CATALOGUE_SOURCE::"
    )


def test_production_split_engine_is_secret_backed_and_removes_plaintext_override():
    task = render(
        {
            "containerDefinitions": [
                {
                    "name": "worker",
                    "environment": [{"name": "SPLIT_ENGINE", "value": "llama"}],
                    "secrets": [],
                }
            ]
        },
        family="jubeex-prod-ingestion",
        image="example@sha256:" + "a" * 64,
        execution_role_arn="arn:execution",
        task_role_arn="arn:task",
        log_group="/ecs/prod",
        bucket="prod-bucket",
        ingestion_queue_url="https://queue/ingestion",
        scrutiny_queue_url="https://queue/scrutiny",
        callback_url="http://10.0.0.4/api/v1/webhooks/ai-agent",
        pinecone_namespace="production-jubeex-filings",
        agent_secret_arn="arn:agent",
        llama_secret_arn="arn:llama",
        api_secret_arn="arn:api",
        split_engine_from_secret=True,
    )
    container = task["containerDefinitions"][0]
    assert "SPLIT_ENGINE" not in {item["name"] for item in container["environment"]}
    assert {item["name"]: item["valueFrom"] for item in container["secrets"]}[
        "SPLIT_ENGINE"
    ] == "arn:agent:SPLIT_ENGINE::"


def test_credit_admin_secret_is_opt_in_and_replaces_plaintext():
    arguments = {
        "family": "jubeex-api",
        "image": "example@sha256:" + "a" * 64,
        "execution_role_arn": "arn:execution",
        "task_role_arn": "arn:task",
        "log_group": "/ecs/dev",
        "bucket": "dev-bucket",
        "ingestion_queue_url": "https://queue/ingestion",
        "scrutiny_queue_url": "https://queue/scrutiny",
        "callback_url": "http://10.0.0.4/api/v1/webhooks/ai-agent",
        "pinecone_namespace": "dev-filings",
        "agent_secret_arn": "arn:agent",
        "llama_secret_arn": "arn:llama",
        "api_secret_arn": "arn:api",
    }

    plain = render(
        {
            "containerDefinitions": [
                {"name": "worker", "environment": [], "secrets": []}
            ]
        },
        **arguments,
    )
    assert "CREDITS_ADMIN_KEY" not in {
        item["name"] for item in plain["containerDefinitions"][0]["secrets"]
    }
    configured = render(
        {
            "containerDefinitions": [
                {
                    "name": "api",
                    "environment": [{"name": "CREDITS_ADMIN_KEY", "value": "obsolete"}],
                    "secrets": [],
                }
            ]
        },
        credits_admin_from_secret=True,
        **arguments,
    )
    container = configured["containerDefinitions"][0]
    assert "CREDITS_ADMIN_KEY" not in {
        item["name"] for item in container["environment"]
    }
    assert {item["name"]: item["valueFrom"] for item in container["secrets"]}[
        "CREDITS_ADMIN_KEY"
    ] == "arn:agent:CREDITS_ADMIN_KEY::"


@pytest.mark.parametrize("enabled", [False, True])
def test_credit_metering_requires_explicit_deployment_opt_in(enabled):
    task = render(
        {
            "containerDefinitions": [
                {
                    "name": "worker",
                    "environment": [{"name": "CREDITS_ENABLED", "value": "true"}],
                    "secrets": [
                        {"name": "CREDITS_ENABLED", "valueFrom": "old-dev-secret"}
                    ],
                }
            ],
        },
        family="target-worker",
        image="example@sha256:" + "a" * 64,
        execution_role_arn="arn:execution",
        task_role_arn="arn:task",
        log_group="/ecs/target",
        bucket="target-bucket",
        ingestion_queue_url="https://queue/ingestion",
        scrutiny_queue_url="https://queue/scrutiny",
        callback_url="http://10.0.0.4/api/v1/webhooks/ai-agent",
        pinecone_namespace="target-filings",
        agent_secret_arn="arn:agent",
        llama_secret_arn="arn:llama",
        api_secret_arn="arn:api",
        credits_enabled=enabled,
    )
    container = task["containerDefinitions"][0]
    values = {entry["name"]: entry["value"] for entry in container["environment"]}
    assert values["CREDITS_ENABLED"] == ("true" if enabled else "false")
    assert "CREDITS_ENABLED" not in {entry["name"] for entry in container["secrets"]}


@pytest.mark.parametrize("from_secret", [False, True])
def test_extraction_secret_overrides_default_only_when_explicitly_requested(
    from_secret,
):
    task = render(
        {
            "containerDefinitions": [
                {
                    "name": "worker",
                    "environment": [
                        {"name": "EXTRACTION_PROVIDER", "value": "llamacloud"}
                    ],
                    "secrets": [
                        {"name": "EXTRACTION_PROVIDER", "valueFrom": "old-secret"}
                    ],
                }
            ]
        },
        family="target-worker",
        image="example@sha256:" + "a" * 64,
        execution_role_arn="arn:execution",
        task_role_arn="arn:task",
        log_group="/ecs/target",
        bucket="target-bucket",
        ingestion_queue_url="https://queue/ingestion",
        scrutiny_queue_url="https://queue/scrutiny",
        callback_url="http://10.0.0.4/api/v1/webhooks/ai-agent",
        pinecone_namespace="target-filings",
        agent_secret_arn="arn:agent",
        llama_secret_arn="arn:llama",
        api_secret_arn="arn:api",
        split_engine_from_secret=from_secret,
        extraction_provider_from_secret=from_secret,
        credits_enabled=True,
    )
    container = task["containerDefinitions"][0]
    values = {entry["name"]: entry["value"] for entry in container["environment"]}
    secrets = {entry["name"]: entry["valueFrom"] for entry in container["secrets"]}
    assert values["CREDITS_ENABLED"] == "true"
    if from_secret:
        assert "EXTRACTION_PROVIDER" not in values
        assert "SPLIT_ENGINE" not in values
        assert secrets["EXTRACTION_PROVIDER"] == "arn:agent:EXTRACTION_PROVIDER::"
        assert secrets["SPLIT_ENGINE"] == "arn:agent:SPLIT_ENGINE::"
    else:
        assert values["EXTRACTION_PROVIDER"] == "llamacloud"
        assert "EXTRACTION_PROVIDER" not in secrets
        assert "SPLIT_ENGINE" not in secrets
