import argparse
from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path

import numpy as np
from sklearn.preprocessing import StandardScaler


@dataclass
class FeaturePriorTS:
    """
    Time-series-safe mirror of statsformer.prior.FeaturePrior.
    Transforms LLM relevance scores in [0, 1] into normalized feature scores,
    penalties, and epsilon-guarded sample weights.
    """

    feature_prior: np.ndarray
    temperature: float = 0.0
    epsilon: float = 0.05
    power: float = 1.0
    sample_weight_beta: float = 0.0

    def __post_init__(self) -> None:
        arr = np.asarray(self.feature_prior, dtype=float)
        if arr.ndim != 1 or arr.size == 0:
            raise ValueError("feature_prior must be a non-empty 1D array.")
        if not np.all(np.isfinite(arr)) or np.any(arr < 0.0):
            raise ValueError("feature_prior must contain finite, non-negative values.")
        if self.temperature < 0.0:
            raise ValueError("temperature must be non-negative.")
        if self.epsilon <= 0.0:
            raise ValueError("epsilon must be strictly positive.")
        self.feature_prior = arr

    @classmethod
    def uniform(cls, num_features: int, epsilon: float = 0.05) -> "FeaturePriorTS":
        return cls(feature_prior=np.ones(num_features), temperature=0.0, epsilon=epsilon)

    def get_score(self) -> np.ndarray:
        """Feature importance weights normalized to mean ~1.0."""
        if self.temperature == 0.0:
            return np.ones_like(self.feature_prior, dtype=float)
        s = (self.feature_prior + self.epsilon) ** self.temperature
        return s / (np.mean(s) + self.epsilon)

    def get_penalty(self, normalize: str = "mean") -> np.ndarray:
        """
        Inverse-importance penalty vector (p + eps)^(-temperature).
        normalize="mean" keeps regularization alphas comparable across temperatures;
        normalize="sum" matches upstream statsformer/models/glm.py.
        """
        if self.temperature == 0.0:
            raw = np.ones_like(self.feature_prior, dtype=float)
        else:
            raw = (self.feature_prior + self.epsilon) ** (-self.temperature)

        if normalize == "mean":
            return raw / np.mean(raw)
        if normalize == "sum":
            return raw / np.sum(raw)
        raise ValueError(f"Unknown normalize mode: {normalize}")

    def get_sample_weights(self, X_train: np.ndarray) -> np.ndarray:
        """Epsilon-safe sample weights (fit strictly on training fold rows)."""
        X_arr = np.asarray(X_train, dtype=float)
        if self.temperature == 0.0:
            return np.ones(X_arr.shape[0], dtype=float)

        scaler = StandardScaler()
        X_abs = np.abs(scaler.fit_transform(X_arr.copy()))
        feat_prior = self.get_score()[np.newaxis, :]
        X_hat = X_abs ** self.power
        denom = (np.linalg.norm(feat_prior) + self.epsilon) * (
            np.linalg.norm(X_hat, axis=1) + self.epsilon
        )
        sample_score = np.sum(feat_prior * X_hat, axis=1) / denom
        w_tilde = (sample_score - sample_score.min()) / (
            sample_score.max() - sample_score.min() + self.epsilon
        )
        return (1.0 - self.sample_weight_beta) + self.sample_weight_beta * w_tilde


def apply_prior_mode(
    scores: np.ndarray, mode: str = "real", seed: int = 42
) -> np.ndarray:
    """Apply Phase 4 prior-corruption controls without modifying cached files."""
    arr = np.asarray(scores, dtype=float).copy()
    if mode == "real":
        return arr
    if mode == "uniform":
        return np.ones_like(arr, dtype=float)
    if mode == "shuffled":
        rng = np.random.default_rng(seed)
        return rng.permutation(arr)
    if mode == "inverted":
        return (float(arr.max()) + float(arr.min())) - arr
    raise ValueError(f"Unknown prior mode: {mode}")


def load_task_description(task_name: str, tasks_dir: str = "configs/tasks") -> dict:
    path = Path(tasks_dir) / f"{task_name}.json"
    if not path.exists():
        raise FileNotFoundError(f"Task description not found: {path}")
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def build_prior_prompt(task_name: str, tasks_dir: str = "configs/tasks") -> str:
    """Build a leak-free, general-domain LLM prompt returning strict [0, 1] JSON."""
    task_doc = load_task_description(task_name, tasks_dir=tasks_dir)
    feats = task_doc["notes"]["feature_descriptions"]
    feat_lines = "\n".join(f"- {name}: {desc}" for name, desc in feats.items())

    return (
        "You are an experienced quantitative finance researcher assessing feature "
        "relevance BEFORE seeing any dataset or backtest results.\n\n"
        f"Context: {task_doc['context']}\n"
        f"Prediction task: {task_doc['task']}\n\n"
        "Score EVERY feature below from 0.0 (uninformative / redundant noise in a "
        "pooled cross-sectional regression) to 1.0 (strong, economically grounded "
        "predictive or conditioning relevance for 5-day cross-sectional ETF excess "
        "returns).\n"
        "Important note on shared macro features: in a pooled panel model with no "
        "explicit asset interaction terms, shared date-level macro features take the "
        "same value across all 15 ETFs on a given day, so judge them accordingly.\n"
        "Return ONLY valid JSON with this exact schema and no extra commentary:\n"
        '{\n  "scores": {\n    "<exact_feature_name>": <float between 0.0 and 1.0>\n  }\n}\n\n'
        f"Features ({len(feats)} total — include every exact key):\n"
        f"{feat_lines}\n"
    )


def validate_prior_payload(payload: dict, feature_cols: list[str]) -> dict[str, float]:
    """Validate exact key coverage, finite numeric types, and [0.0, 1.0] range."""
    if not isinstance(payload, dict) or "scores" not in payload:
        raise ValueError("Prior JSON must be an object containing a top-level 'scores' dict.")
    scores = payload["scores"]
    if not isinstance(scores, dict):
        raise ValueError("'scores' must be a JSON object mapping feature names to floats.")

    expected = set(feature_cols)
    got = set(scores.keys())
    missing = sorted(expected - got)
    extra = sorted(got - expected)
    if missing or extra:
        raise ValueError(
            f"Feature key mismatch. Missing: {missing} | Extra: {extra}"
        )

    cleaned: dict[str, float] = {}
    for col in feature_cols:
        val = float(scores[col])
        if not np.isfinite(val):
            raise ValueError(f"Non-finite score for '{col}': {val}")
        if not (0.0 <= val <= 1.0):
            raise ValueError(
                f"Score for '{col}' must be in [0.0, 1.0], got {val}. "
                "Rescale scores to [0, 1] before caching."
            )
        cleaned[col] = val

    if sum(cleaned.values()) == 0.0:
        raise ValueError("All prior scores are zero.")
    return cleaned


def load_prior_vector(
    feature_cols: list[str],
    cache_path: str | Path,
    mode: str = "real",
    seed: int = 42,
) -> np.ndarray:
    """Load validated prior JSON aligned to exact feature_cols ordering."""
    path = Path(cache_path)
    if not path.exists():
        raise FileNotFoundError(
            f"Missing cached prior file: {path}. Run "
            "`python -m src.priors --export-prompt <core_9|high_dim_51>` "
            "or `--generate` first."
        )
    with open(path, "r", encoding="utf-8") as f:
        payload = json.load(f)

    cleaned = validate_prior_payload(payload, feature_cols)
    vec = np.array([cleaned[col] for col in feature_cols], dtype=float)
    return apply_prior_mode(vec, mode=mode, seed=seed)


def text_sha256(path: str | Path) -> str:
    """SHA-256 with CRLF -> LF, so the hash is the same on Windows and Linux checkouts."""
    data = Path(path).read_bytes().replace(b"\r\n", b"\n")
    return hashlib.sha256(data).hexdigest()


def metadata_path(prior_path: str | Path) -> Path:
    """core_9.json -> core_9.meta.json"""
    path = Path(prior_path)
    return path.with_name(f"{path.stem}.meta.json")


def write_prior_metadata(
    prior_path: str | Path,
    prompt_path: str | Path,
    model_id: str,
    temperature: float | None,
    generated_at_utc: str | None,
    n_samples: int = 1,
    notes: str = "",
    **extra,
) -> Path:
    """Write <name>.meta.json next to a cached prior."""
    prior_path, prompt_path = Path(prior_path), Path(prompt_path)
    record = {
        "prior_file": prior_path.name,
        "prior_sha256": text_sha256(prior_path),
        "prompt_file": prompt_path.name,
        "prompt_sha256": text_sha256(prompt_path),
        "hash_normalization": "SHA-256 after converting CRLF to LF",
        "model_id": model_id,
        "temperature": temperature,
        "generated_at_utc": generated_at_utc,
        "n_samples": n_samples,
        **extra,
        "notes": notes,
    }
    out = metadata_path(prior_path)
    out.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    return out


def _strip_json_fences(text: str) -> str:
    stripped = text.strip()
    if stripped.startswith("```"):
        lines = stripped.splitlines()
        if lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].strip() == "```":
            lines = lines[:-1]
        return "\n".join(lines).strip()
    return stripped


def generate_prior_via_api(
    task_name: str,
    provider: str,
    model: str,
    tasks_dir: str = "configs/tasks",
    priors_dir: str = "data/priors_cache",
) -> Path:
    """Optional one-time LLM generator (lazy-imports openai + python-dotenv)."""
    from dotenv import load_dotenv
    from openai import OpenAI

    load_dotenv()
    if provider == "openai":
        api_key = os.getenv("OPENAI_API_KEY")
        client = OpenAI(api_key=api_key)
    elif provider == "openrouter":
        api_key = os.getenv("OPENROUTER_API_KEY")
        client = OpenAI(api_key=api_key, base_url="https://openrouter.ai/api/v1")
    else:
        raise ValueError("provider must be 'openai' or 'openrouter'.")

    if not api_key:
        raise RuntimeError(f"Missing API key in .env for provider='{provider}'.")

    task_doc = load_task_description(task_name, tasks_dir=tasks_dir)
    feature_cols = list(task_doc["notes"]["feature_descriptions"].keys())
    prompt = build_prior_prompt(task_name, tasks_dir=tasks_dir)

    resp = client.chat.completions.create(
        model=model,
        temperature=0.0,
        messages=[
            {
                "role": "system",
                "content": "You are a careful quantitative finance researcher. Output strict JSON only.",
            },
            {"role": "user", "content": prompt},
        ],
    )
    raw = resp.choices[0].message.content or ""
    parsed = json.loads(_strip_json_fences(raw))
    cleaned = validate_prior_payload(parsed, feature_cols)

    out_path = Path(priors_dir) / f"{task_name}.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    generated_at = datetime.now(timezone.utc).isoformat()
    record = {
        "task": task_name,
        "provider": provider,
        "model": model,
        "timestamp_utc": generated_at,
        "prompt": prompt,
        "scores": cleaned,
    }
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(record, f, indent=2)
    # keep the prompt and metadata next to the cached scores
    prompt_path = out_path.with_name(f"prompt_{task_name}.txt")
    prompt_path.write_text(prompt, encoding="utf-8")
    write_prior_metadata(out_path, prompt_path, model_id=model, temperature=0.0,
                         generated_at_utc=generated_at, n_samples=1, provider=provider,
                         raw_response=raw)
    return out_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Statsformer prior prompt & cache utility.")
    parser.add_argument("--export-prompt", choices=["core_9", "high_dim_51"])
    parser.add_argument("--generate", choices=["core_9", "high_dim_51"])
    parser.add_argument("--provider", choices=["openai", "openrouter"], default="openai")
    parser.add_argument("--model", type=str, default=os.getenv("LLM_MODEL"))
    parser.add_argument("--validate", action="store_true")
    args = parser.parse_args()

    from src.data_loader import fetch_market_data, load_config
    from src.features import build_features

    cfg = load_config()
    sf_cfg = cfg["statsformer"]
    priors_dir = Path(sf_cfg["priors_dir"])
    tasks_dir = sf_cfg["tasks_dir"]
    priors_dir.mkdir(parents=True, exist_ok=True)

    if args.export_prompt:
        prompt = build_prior_prompt(args.export_prompt, tasks_dir=tasks_dir)
        out_txt = priors_dir / f"prompt_{args.export_prompt}.txt"
        out_txt.write_text(prompt, encoding="utf-8")
        print(f"Saved prompt to {out_txt}\n")
        print(prompt)

    if args.generate:
        if not args.model:
            raise ValueError("Pass --model <model_id> or set LLM_MODEL in .env.")
        saved = generate_prior_via_api(
            task_name=args.generate,
            provider=args.provider,
            model=args.model,
            tasks_dir=tasks_dir,
            priors_dir=str(priors_dir),
        )
        print(f"Generated and cached priors at {saved}")

    if args.validate:
        px = fetch_market_data(cfg)
        for task_name, high_dim in [("core_9", False), ("high_dim_51", True)]:
            feats = build_features(px, cfg["universe"], high_dim=high_dim)
            fcols = [c for c in feats.columns if c not in ("date", "ticker")]
            vec = load_prior_vector(fcols, priors_dir / f"{task_name}.json")
            print(
                f"[OK] {task_name}: {len(vec)} features aligned | "
                f"min={vec.min():.3f}, mean={vec.mean():.3f}, max={vec.max():.3f}"
            )


if __name__ == "__main__":
    main()