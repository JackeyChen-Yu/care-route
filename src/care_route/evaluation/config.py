"""Load an explicit test plan and verify the owner-approved dataset snapshot."""

from pathlib import Path

from care_route.data_validation import COMBINED_TEST_COUNTS, query_fields, read_bundle, validate_bundle
from care_route.pipeline import SEED
from care_route.retrieval.dense import MODEL as ENCODER_MODEL, REVISION
from care_route.schemas import Query, Tool
from care_route.selection import APPLICABILITY_PROMPT_VERSION, PROMPT_VERSION
from care_route.selection.deepseek import ENDPOINT, HOST, MODEL, MODEL_VERSION, SETTINGS
from care_route.selection.tokens import TOKENIZER_REPOSITORY, TOKENIZER_REVISION

CORE = ("b0", "b1", "b2", "m1", "m2")
OPTIONAL = ("m3", "b2-enriched")


def load_config(path: Path) -> tuple[dict, Path]:
    try:
        import yaml
    except ImportError:
        raise ValueError("Evaluation requires PyYAML. Install the evaluation extra.") from None
    try:
        config = yaml.safe_load(path.read_text(encoding="utf-8"))
        if not isinstance(config, dict):
            raise TypeError
        selector = config["selector"]
        expected = {
            "backend": "deepseek", "model_name": MODEL, "model_version": MODEL_VERSION,
            "prompt_version": PROMPT_VERSION, "applicability_prompt_version": APPLICABILITY_PROMPT_VERSION,
            "temperature": SETTINGS["temperature"], "thinking": SETTINGS["thinking"]["type"],
            "max_tokens": SETTINGS["max_tokens"], "response_format": SETTINGS["response_format"]["type"],
            "endpoint": f"https://{HOST}{ENDPOINT}",
        }
        if selector != expected:
            raise ValueError("Selector configuration must explicitly match the pinned DeepSeek settings")
        if config["status"] != "FROZEN" or config["seed"] != SEED or config["k_values"] != [3, 5]:
            raise ValueError("Evaluation needs a frozen configuration, the pinned seed, and both k values")
        methods = config["evaluation"]["methods"]
        if (not isinstance(methods, list) or not all(isinstance(method, str) for method in methods)
                or len(set(methods)) != len(methods) or not set(CORE) <= set(methods) <= set(CORE + OPTIONAL)):
            raise ValueError("The evaluation requires all five core methods and allows M3 and enriched B2")
        embedding = config["embedding"]
        if (embedding["model_name"], embedding["revision"]) != (ENCODER_MODEL, REVISION):
            raise ValueError("Embedding configuration does not match the pinned MiniLM revision")
        if any(not isinstance(embedding[key], str) or len(embedding[key]) != 64
               for key in ("weights_sha256", "tokenizer_sha256")):
            raise ValueError("Explicit embedding artifact hashes are required")
        tokenizer = config["candidate_tokenizer"]
        if ((tokenizer["repository"], tokenizer["revision"]) != (TOKENIZER_REPOSITORY, TOKENIZER_REVISION)
                or not isinstance(tokenizer["sha256"], str) or len(tokenizer["sha256"]) != 64
                or not isinstance(tokenizer["path"], str) or not tokenizer["path"]):
            raise ValueError("Specify the pinned DeepSeek candidate tokenizer artifact")
        tau = config["routing"]["selected_dev_tau"]
        if type(tau) not in {int, float} or not 0 <= tau <= 2:
            raise ValueError("Explicit development-selected threshold is required")
        limits = config["evaluation"]
        n = COMBINED_TEST_COUNTS[0] * (1 + 2 * (len(methods) - 1))
        if (type(limits["max_new_api_attempts"]) is not int or not 1 <= limits["max_new_api_attempts"] <= n
                or type(limits["workers"]) is not int or not 1 <= limits["workers"] <= 32
                or type(limits["max_attempts_per_prompt_per_session"]) is not int
                or not 1 <= limits["max_attempts_per_prompt_per_session"] <= 2):
            raise ValueError("Invalid API budget, worker count or retry limit")
    except (KeyError, TypeError, yaml.YAMLError) as exc:
        raise ValueError("Malformed or incomplete evaluation configuration") from exc
    return config, path.resolve().parent.parent


def load_evaluation_data(config: dict, root: Path) -> tuple[list[Tool], list[Query], dict, list[dict]]:
    try:
        source = config["data"]
        bundle, checksum = read_bundle(root / source["path"])
        if checksum != source["sha256"]:
            raise ValueError("Combined dataset SHA-256 does not match the pinned configuration")
        if bundle["provenance"]["original_benchmark_approval"]["role"] != "benchmark_owner":
            raise ValueError("Missing original benchmark approval provenance")
    except (KeyError, TypeError) as exc:
        raise ValueError("Malformed combined dataset configuration or provenance") from exc
    validation = validate_bundle(bundle)
    if not validation.valid:
        raise ValueError("Combined data failed validation: " + "; ".join(validation.errors))
    return (
        [Tool.from_dict(row) for row in bundle["tools"]],
        [Query.from_dict(query_fields(row)) for row in bundle["queries"]],
        {"suite": bundle["suite"], "dataset_sha256": checksum, "counts": validation.counts,
         "provenance": bundle["provenance"]},
        bundle["queries"],
    )
