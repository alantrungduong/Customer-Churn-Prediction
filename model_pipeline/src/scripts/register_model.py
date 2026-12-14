"""
Model registry CLI.

Promotion policy (human-in-the-loop)
------------------------------------
* Automated jobs (the Airflow retraining DAG) may only register a version and
  give it the ``challenger`` alias. They never assign ``champion``.
* Promotion to ``champion`` is a manual, two-step action:

    1. A reviewer records the approval on the model version:
         python src/scripts/register_model.py --config <cfg> approve \\
             --model-name customer_churn_model --version <N> --approved-by "<name>"
    2. An operator promotes it:
         python src/scripts/register_model.py --config <cfg> promote \\
             --model-name customer_churn_model --version <N>

  ``promote`` refuses unless the version currently holds the ``challenger``
  alias AND carries a non-empty ``approved_by`` tag.

Note: these checks are enforced by this CLI only. Anyone with write access to
the MLflow registry can still set aliases directly through the MLflow API/UI;
restrict registry write permissions if the policy must be mechanically enforced.
"""
import argparse
import os
import sys

from loguru import logger

CHALLENGER_ALIAS = "challenger"
CHAMPION_ALIAS = "champion"
APPROVAL_TAG = "approved_by"

# Use setdefault so Docker/Airflow env vars take priority over these fallbacks
os.environ.setdefault("AWS_ACCESS_KEY_ID", "minio")
os.environ.setdefault("AWS_SECRET_ACCESS_KEY", "minio123")
os.environ.setdefault("AWS_DEFAULT_REGION", "us-east-1")
os.environ.setdefault("MLFLOW_S3_ENDPOINT_URL", "http://localhost:9000")


class PromotionError(RuntimeError):
    """Raised when a promotion precondition is not met."""


def run_model_uri(run_id: str, config: dict, artifact_name: str | None = None) -> str:
    """URI of the model logged by train.py: ``runs:/<run_id>/<config.model.name>``."""
    return f"runs:/{run_id}/{artifact_name or config['model']['name']}"


def approve_version(client, model_name: str, version: str, approved_by: str) -> None:
    """Record a human approval on a model version (tag ``approved_by``)."""
    if not approved_by or not approved_by.strip():
        raise PromotionError("--approved-by must be a non-empty reviewer identifier")
    mv = client.get_model_version(name=model_name, version=str(version))
    if CHALLENGER_ALIAS not in (mv.aliases or []):
        raise PromotionError(f"{model_name} v{version} is not the current '{CHALLENGER_ALIAS}'; only challengers can be approved")
    client.set_model_version_tag(name=model_name, version=str(version), key=APPROVAL_TAG, value=approved_by.strip())


def promote_challenger(client, model_name: str, version: str) -> str | None:
    """Move ``champion`` to ``version`` after checking the manual-approval preconditions.

    Returns the previous champion version (or None). Raises PromotionError if
    the version is not the current challenger or has no ``approved_by`` tag.
    """
    mv = client.get_model_version(name=model_name, version=str(version))
    aliases = list(mv.aliases or [])
    if CHALLENGER_ALIAS not in aliases:
        raise PromotionError(
            f"{model_name} v{version} does not hold the '{CHALLENGER_ALIAS}' alias (aliases={aliases}); refusing to promote"
        )
    approved_by = (mv.tags or {}).get(APPROVAL_TAG, "")
    if not str(approved_by).strip():
        raise PromotionError(f"{model_name} v{version} has no '{APPROVAL_TAG}' tag; run the 'approve' command first")

    previous = None
    try:
        previous = client.get_model_version_by_alias(name=model_name, alias=CHAMPION_ALIAS).version
    except Exception:
        logger.info("No existing champion")

    client.set_registered_model_alias(name=model_name, alias=CHAMPION_ALIAS, version=str(version))
    client.delete_registered_model_alias(name=model_name, alias=CHALLENGER_ALIAS)
    client.set_model_version_tag(name=model_name, version=str(version), key="promoted_from_alias", value=CHALLENGER_ALIAS)
    if previous is not None:
        client.set_model_version_tag(name=model_name, version=str(version), key="previous_champion_version", value=str(previous))
    logger.success(f"{model_name} v{version} promoted to '{CHAMPION_ALIAS}' (approved_by={approved_by}; previous={previous})")
    return previous


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Manage model registry")
    parser.add_argument('--config', type=str, help='Path to the config file')

    subparsers = parser.add_subparsers(dest="command", help="Command to execute")

    register_parser = subparsers.add_parser("register", help="Register a model logged by train.py")
    register_parser.add_argument("--run-id", required=True, help="MLflow run ID")
    register_parser.add_argument("--model-name", required=True, help="Registered model name")
    register_parser.add_argument(
        "--artifact-name", default=None,
        help="Artifact path of the model inside the run (default: config['model']['name'])",
    )
    register_parser.add_argument("--description", help="Model description")

    alias_parser = subparsers.add_parser('set-alias', help='Set a non-champion alias')
    alias_parser.add_argument("--model-name", required=True, help="Model name")
    alias_parser.add_argument("--version", required=True, help="Model version")
    # 'champion' is deliberately not settable here: use approve + promote.
    alias_parser.add_argument("--alias", required=True, choices=["staging", CHALLENGER_ALIAS], help="Alias to set")

    approve_parser = subparsers.add_parser("approve", help="Record manual approval of the current challenger")
    approve_parser.add_argument("--model-name", required=True)
    approve_parser.add_argument("--version", required=True)
    approve_parser.add_argument("--approved-by", required=True, help="Reviewer identifier recorded in the approved_by tag")

    promote_parser = subparsers.add_parser("promote", help="Promote an approved challenger to champion (manual step)")
    promote_parser.add_argument("--model-name", required=True, help="Model name")
    promote_parser.add_argument("--version", required=True, help="Model version")

    subparsers.add_parser("list", help="List registered models")

    info_parser = subparsers.add_parser("info", help="Get model info")
    info_parser.add_argument("--model-name", required=True, help="Model name")
    return parser


def main(argv=None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if not args.command:
        parser.print_help()
        return 0

    from src.mlflow_utils.model_registry import ModelRegistry
    from src.utility.helper import load_config

    config = load_config(args.config)

    # Allow MLFLOW_TRACKING_URI env var to override config (e.g. inside Docker)
    if os.environ.get("MLFLOW_TRACKING_URI"):
        config["mlflow"]["tracking_uri"] = os.environ["MLFLOW_TRACKING_URI"]

    registry = ModelRegistry(tracking_uri=config["mlflow"]["tracking_uri"])

    try:
        if args.command == "register":
            model_uri = run_model_uri(args.run_id, config, args.artifact_name)
            logger.info(f"Register model {model_uri}")
            model_version = registry.register_model(
                model_uri=model_uri,
                model_name=args.model_name,
                description=args.description,
                tags={"source_run": args.run_id},
            )
            logger.info(f"Model registered: {args.model_name} v{model_version.version}")
            logger.info(
                f"Next: set-alias --alias {CHALLENGER_ALIAS}, then approve + promote for champion"
            )

        elif args.command == "set-alias":
            registry.set_model_version_alias(model_name=args.model_name, version=args.version, alias=args.alias)
            logger.info(f"Model can be loaded with: models:/{args.model_name}@{args.alias}")

        elif args.command == "approve":
            approve_version(registry.client, args.model_name, args.version, args.approved_by)
            logger.info(f"Recorded {APPROVAL_TAG}={args.approved_by!r} on {args.model_name} v{args.version}")

        elif args.command == "promote":
            promote_challenger(registry.client, args.model_name, args.version)

        elif args.command == "list":
            models = registry.list_registered_models()
            if not models:
                logger.info("No registered models found")
            for model_name in models:
                logger.info(f"  - {model_name}")

        elif args.command == "info":
            info = registry.get_model_info(args.model_name)
            logger.info("=" * 60)
            logger.info(f"Model: {info['name']}")
            logger.info(f"Description: {info['description']}")
            logger.info(f"Created: {info['creation_timestamp']}")
            logger.info(f"Last Updated: {info['last_updated_timestamp']}")
            for version in info['versions']:
                logger.info(f"  v{version['version']}: stage={version['stage']}, status={version['status']}")
    except PromotionError as exc:
        logger.error(str(exc))
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
