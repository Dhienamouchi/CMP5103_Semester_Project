"""Typed, validated loading of the YAML files in configs/."""
from __future__ import annotations

from dataclasses import dataclass, field
from decimal import Decimal
from pathlib import Path
from typing import Any

import yaml

HARD_BUDGET_CEILING_USD = Decimal("10")


class ConfigError(ValueError):
    """Raised when a config file is missing a field or holds an invalid value."""


def _load(path: str | Path) -> dict[str, Any]:
    data = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ConfigError(f"{path}: top level must be a mapping")
    return data


def _get(d: dict, key: str, types: type | tuple, *, nullable: bool = False, where: str = ""):
    if key not in d:
        raise ConfigError(f"{where}missing required field '{key}'")
    v = d[key]
    if v is None and nullable:
        return None
    # bool is an int subclass; never accept it as a number.
    if isinstance(v, bool) and bool not in (types if isinstance(types, tuple) else (types,)):
        raise ConfigError(f"{where}field '{key}' must be {types}, got bool")
    if not isinstance(v, types):
        raise ConfigError(f"{where}field '{key}' must be {types}, got {type(v).__name__}")
    return v


def _num(d: dict, key: str, *, where: str = "") -> Decimal:
    return Decimal(str(_get(d, key, (int, float), where=where)))


@dataclass(frozen=True)
class Band:
    """Difficulty band: puzzles whose solution count lies in [min_solutions, max_solutions]
    (max None = open-ended). `count` puzzles are sampled from it."""
    name: str
    min_solutions: int
    max_solutions: int | None
    count: int


@dataclass(frozen=True)
class DatasetConfig:
    version: str
    seed: int
    target: int
    number_min: int
    number_max: int
    allow_repeats: bool
    num_puzzles: int
    max_candidates: int
    difficulty_metric: str
    bands: tuple[Band, ...]
    puzzles_path: Path
    manifest_path: Path


def _load_bands(raw: list) -> tuple[Band, ...]:
    bands = []
    for i, b in enumerate(raw):
        w = f"bands[{i}]: "
        if not isinstance(b, dict):
            raise ConfigError(w + "must be a mapping")
        bands.append(Band(_get(b, "name", str, where=w), _get(b, "min_solutions", int, where=w),
                          _get(b, "max_solutions", int, nullable=True, where=w),
                          _get(b, "count", int, where=w)))
    if not bands:
        raise ConfigError("bands must not be empty")
    if len({b.name for b in bands}) != len(bands):
        raise ConfigError("duplicate band names")
    if bands[0].min_solutions != 1:
        raise ConfigError("first band must start at min_solutions=1")
    for prev, b in zip(bands, bands[1:]):
        if prev.max_solutions is None or b.min_solutions != prev.max_solutions + 1:
            raise ConfigError("bands must be contiguous, ascending and non-overlapping")
    if bands[-1].max_solutions is not None:
        raise ConfigError("last band must be open-ended (max_solutions: null)")
    if any(b.count < 1 or (b.max_solutions is not None and b.max_solutions < b.min_solutions)
           for b in bands):
        raise ConfigError("each band needs count >= 1 and max_solutions >= min_solutions")
    return tuple(bands)


def load_dataset_config(path: str | Path) -> DatasetConfig:
    d = _load(path)
    c = DatasetConfig(
        version=_get(d, "version", str),
        seed=_get(d, "seed", int),
        target=_get(d, "target", int),
        number_min=_get(d, "number_min", int),
        number_max=_get(d, "number_max", int),
        allow_repeats=_get(d, "allow_repeats", bool),
        num_puzzles=_get(d, "num_puzzles", int),
        max_candidates=_get(d, "max_candidates", int),
        difficulty_metric=_get(d, "difficulty_metric", str),
        bands=_load_bands(_get(d, "bands", list)),
        puzzles_path=Path(_get(d, "puzzles_path", str)),
        manifest_path=Path(_get(d, "manifest_path", str)),
    )
    if c.number_min > c.number_max:
        raise ConfigError("number_min must be <= number_max")
    if c.num_puzzles < 1 or c.max_candidates < c.num_puzzles:
        raise ConfigError("need 1 <= num_puzzles <= max_candidates")
    if not c.allow_repeats and c.number_max - c.number_min + 1 < 4:
        raise ConfigError("number range too small for 4 distinct numbers")
    if sum(b.count for b in c.bands) != c.num_puzzles:
        raise ConfigError("band counts must sum to num_puzzles")
    if c.difficulty_metric != "distinct_solution_count":
        raise ConfigError(f"unsupported difficulty_metric '{c.difficulty_metric}'")
    return c


@dataclass(frozen=True)
class ApiConfig:
    provider: str | None
    base_url: str | None
    model: str | None
    temperature: float
    max_output_tokens: int
    max_input_tokens: int
    max_retries: int
    retry_backoff_s: float
    timeout_s: float
    max_budget_usd: Decimal
    safety_threshold_usd: Decimal
    reasoning_effort: str | None = None  # passed through to the provider adapter
    prompt_cache_ttl: str | None = None  # "30m" or None (provider default); 12h is not enabled yet

    def require_model_selected(self) -> None:
        missing = [k for k in ("provider", "base_url", "model") if getattr(self, k) is None]
        if missing:
            raise ConfigError(f"api config not ready: unset {missing} (model selection pending)")


def load_api_config(path: str | Path) -> ApiConfig:
    d = _load(path)
    b = _get(d, "budget", dict)
    c = ApiConfig(
        provider=_get(d, "provider", str, nullable=True),
        base_url=_get(d, "base_url", str, nullable=True),
        model=_get(d, "model", str, nullable=True),
        temperature=float(_get(d, "temperature", (int, float))),
        max_output_tokens=_get(d, "max_output_tokens", int),
        max_input_tokens=_get(d, "max_input_tokens", int),
        max_retries=_get(d, "max_retries", int),
        retry_backoff_s=float(_get(d, "retry_backoff_s", (int, float))),
        timeout_s=float(_get(d, "timeout_s", (int, float))),
        max_budget_usd=_num(b, "max_budget_usd", where="budget: "),
        safety_threshold_usd=_num(b, "safety_threshold_usd", where="budget: "),
        reasoning_effort=_get(d, "reasoning_effort", str, nullable=True) if "reasoning_effort" in d else None,
        prompt_cache_ttl=_get(d, "prompt_cache_ttl", str, nullable=True) if "prompt_cache_ttl" in d else None,
    )
    if c.reasoning_effort is not None and not c.reasoning_effort.strip():
        raise ConfigError("reasoning_effort must be non-empty or null")
    if c.prompt_cache_ttl == "12h":
        raise ConfigError("12-hour prompt caching is not enabled in this project; use '30m' or null")
    if c.prompt_cache_ttl not in (None, "30m"):
        raise ConfigError("prompt_cache_ttl must be '30m' or null")
    if c.temperature < 0:
        raise ConfigError("temperature must be >= 0")
    if c.max_output_tokens < 1 or c.max_input_tokens < 1:
        raise ConfigError("token limits must be >= 1")
    if c.max_retries < 0 or c.retry_backoff_s < 0 or c.timeout_s <= 0:
        raise ConfigError("invalid retry/timeout settings")
    if not 0 < c.max_budget_usd <= HARD_BUDGET_CEILING_USD:
        raise ConfigError(f"max_budget_usd must be in (0, {HARD_BUDGET_CEILING_USD}]")
    if not 0 < c.safety_threshold_usd <= c.max_budget_usd:
        raise ConfigError("safety_threshold_usd must be in (0, max_budget_usd]")
    return c


@dataclass(frozen=True)
class ModelPrice:
    provider: str
    model: str
    input_usd_per_million_tokens: Decimal
    output_usd_per_million_tokens: Decimal
    verified_on: str
    source_url: str
    # Optional prompt-caching rates (USD per million tokens); None = model has no such rate.
    cached_input_usd_per_million_tokens: Decimal | None = None
    cache_write_30min_usd_per_million_tokens: Decimal | None = None
    cache_write_12h_usd_per_million_tokens: Decimal | None = None


@dataclass(frozen=True)
class PricingConfig:
    version: int
    currency: str
    models: tuple[ModelPrice, ...] = field(default_factory=tuple)

    def lookup(self, provider: str, model: str) -> ModelPrice | None:
        for m in self.models:
            if (m.provider, m.model) == (provider, model):
                return m
        return None


def load_pricing_config(path: str | Path) -> PricingConfig:
    d = _load(path)
    if _get(d, "currency", str) != "USD":
        raise ConfigError("only USD pricing is supported")
    entries = []
    for i, m in enumerate(_get(d, "models", list)):
        w = f"models[{i}]: "
        if not isinstance(m, dict):
            raise ConfigError(w + "must be a mapping")
        p = ModelPrice(
            provider=_get(m, "provider", str, where=w),
            model=_get(m, "model", str, where=w),
            input_usd_per_million_tokens=_num(m, "input_usd_per_million_tokens", where=w),
            output_usd_per_million_tokens=_num(m, "output_usd_per_million_tokens", where=w),
            verified_on=_get(m, "verified_on", str, where=w),
            source_url=_get(m, "source_url", str, where=w),
        )
        opt = {k: (None if m.get(k) is None else _num(m, k, where=w)) for k in (
            "cached_input_usd_per_million_tokens", "cache_write_30min_usd_per_million_tokens",
            "cache_write_12h_usd_per_million_tokens")}
        p = ModelPrice(**{**p.__dict__, **opt})
        if any(v is not None and v < 0 for v in (p.input_usd_per_million_tokens,
                                                 p.output_usd_per_million_tokens, *opt.values())):
            raise ConfigError(w + "prices must be >= 0")
        entries.append(p)
    keys = [(p.provider, p.model) for p in entries]
    if len(set(keys)) != len(keys):
        raise ConfigError("duplicate (provider, model) in pricing")
    return PricingConfig(version=_get(d, "version", int), currency="USD", models=tuple(entries))


@dataclass(frozen=True)
class ExperimentConfig:
    experiment_id: str | None
    prompt_version: str | None
    methods: tuple[str, ...]
    pilot_repetitions: int
    main_repetitions: int
    seed: int
    dataset_path: Path
    cache_dir: Path
    raw_dir: Path
    processed_dir: Path
    cost_log_path: Path


KNOWN_METHODS = ("io", "cot", "cot_sc", "tot_bfs")


def load_experiment_config(path: str | Path) -> ExperimentConfig:
    d = _load(path)
    methods = tuple(_get(d, "methods", list))
    bad = [m for m in methods if m not in KNOWN_METHODS]
    if bad or not methods:
        raise ConfigError(f"methods must be a non-empty subset of {KNOWN_METHODS}; got {bad or methods}")
    c = ExperimentConfig(
        experiment_id=_get(d, "experiment_id", str, nullable=True),
        prompt_version=_get(d, "prompt_version", str, nullable=True),
        methods=methods,
        pilot_repetitions=_get(_get(d, "pilot", dict), "repetitions", int, where="pilot: "),
        main_repetitions=_get(_get(d, "main", dict), "repetitions", int, where="main: "),
        seed=_get(d, "seed", int),
        **{k: Path(_get(d, k, str)) for k in
           ("dataset_path", "cache_dir", "raw_dir", "processed_dir", "cost_log_path")},
    )
    if c.pilot_repetitions < 1 or c.main_repetitions < 1:
        raise ConfigError("pilot/main repetitions must be >= 1")
    return c
