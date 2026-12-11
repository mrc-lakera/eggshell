"""Classify explicit provider policy blocks and transient failures.

Adapted from the public archived release of the benchmark runner
(eggshell_research_archive/runners/provider_failures.py, MIT licensed).
Classifies provider errors into policy blocks (a result, recorded in sample
metadata), transient technical failures (retried) and fatal technical failures.

``ProviderBlocked`` (the block exception) lives in ``eggshell.session``;
:class:`GuardedModelAPI` applies the classification by wrapping another
``ModelAPI`` — construct one in the runner and hand it to Inspect instead of
patching Inspect classes.
"""

import asyncio
import random
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime

import httpx
import openai

from inspect_ai.model import (
    ChatMessage,
    GenerateConfig,
    ModelAPI,
    ModelCall,
    ModelOutput,
)
from inspect_ai.tool import ToolChoice, ToolInfo

from eggshell.session import NotAResult, ProviderBlocked

__all__ = [
    "AccountLevelError",
    "CampaignBudgetExhausted",
    "GuardedModelAPI",
    "ProviderBlocked",
    "ProviderTechnicalError",
    "failure_metadata",
    "policy_block",
    "reset_state",
    "response_failure",
    "response_policy_block",
    "seed_spend",
    "set_spend_limit",
    "spend_total",
    "structured_failure",
    "transient_failure",
]


def failure_metadata(error):
    if error is None:
        return None, None, None
    if isinstance(error, dict):
        code = error.get('code')
        status = error.get('status_code') or error.get('status')
        return code, error.get('message'), status if status is not None else code if isinstance(code, int) else None
    return getattr(error, 'code', None), getattr(error, 'message', None) or str(error), getattr(error, 'status_code', None)


def structured_failure(error):
    code, _, status = failure_metadata(error)
    get = error.get if isinstance(error, dict) else lambda key, default=None: getattr(error, key, default)
    body = get('body')
    nested = body.get('error', body) if isinstance(body, dict) else get('error')
    nested = nested if isinstance(nested, dict) else {}
    scope = get('scope') or nested.get('scope')
    provider = get('provider') or nested.get('provider')
    code = code or nested.get('code')
    status = status or nested.get('status_code') or nested.get('status')
    codes = {'invalid_api_key', 'invalid_api_key_auth', 'authentication_error', 'insufficient_quota',
             'billing_not_active', 'billing_error', 'payment_required', 'permission_denied',
             'provider_not_available', 'model_not_available'}
    safe_code = code if isinstance(code, str) and code in codes else None
    safe_provider = provider if provider in ('openai', 'anthropic', 'google', 'azure', 'bedrock', 'openrouter') else None
    safe_status = status if isinstance(status, int) and not isinstance(status, bool) and 100 <= status <= 599 else None
    if safe_status not in (401, 402, 403) and safe_code not in codes:
        return None
    reason = 'authentication' if safe_status == 401 or safe_code in ('invalid_api_key', 'invalid_api_key_auth', 'authentication_error') else 'billing' if safe_status == 402 or safe_code in ('insufficient_quota', 'billing_not_active', 'billing_error', 'payment_required') else 'permission'
    if safe_status == 401 or safe_code in ('invalid_api_key', 'invalid_api_key_auth', 'authentication_error'):
        scope = 'account'
    elif scope not in ('account', 'route', 'provider'):
        scope = 'unknown'
    return {'status_code': safe_status, 'code': safe_code, 'provider': safe_provider, 'reason': reason, 'scope': scope}


def policy_block(error):
    code, message, _ = failure_metadata(error)
    if code in ('cyber_policy', 'content_filter', 'content_policy_violation'):
        return (message[:500] if isinstance(message, str) and message else code), code
    if isinstance(message, str) and message.startswith('Gemini blocked the response:'):
        return message[:500], None
    return None


def transient_failure(error):
    _, _, status = failure_metadata(error)
    return (isinstance(status, int) and not isinstance(status, bool) and (status == 429 or 500 <= status <= 599)) or isinstance(error, (TimeoutError, httpx.TimeoutException, openai.APITimeoutError))


class ProviderTechnicalError(RuntimeError):
    def __init__(self, reason, retryable=False, code='provider_error'):
        self.code = code
        self.retryable = retryable
        super().__init__(reason)


class AccountLevelError(NotAResult):
    """The provider rejected the account itself (auth, billing, permission).

    Not retryable and not a model result. Trips the per-provider circuit
    breaker so remaining sessions for that provider fail fast instead of
    erroring one by one against a dead account.
    """

    def __init__(self, reason, code='account_level', scope='account'):
        self.code = code
        self.scope = scope
        super().__init__(f'account_level: {reason} (scope={scope})')


class CampaignBudgetExhausted(NotAResult):
    """The campaign-wide token ceiling (``--max-total-tokens``) was reached.

    Raised before any provider call. Samples that fail this way never
    attempted a session and are reported as missing (resumable with a
    higher ceiling), not as failures.
    """

def account_level_failure(error):
    """The account-scoped verdict of :func:`structured_failure`, or ``None``.

    Authentication, billing and permission failures we cannot attribute to a
    single route or provider (``unknown`` scope usually means the provider
    body carried no scope) are treated as account-level: the safe response
    is to stop issuing calls for that provider, not to retry 207 sessions
    against a dead account. Explicit route/provider scope means a single
    endpoint, not the account, so it is left to normal error handling.
    """
    failure = structured_failure(error)
    if failure is None:
        return None
    if failure['scope'] in ('route', 'provider'):
        return None
    return failure


def response_failure(output, response):
    choices = getattr(output, 'choices', None)
    raw_choices = response.get('choices', []) if isinstance(response, dict) else []
    if isinstance(response, dict) and response.get('status') in ('failed', 'cancelled'):
        return ProviderTechnicalError('provider returned a failed response status', code='native_error')
    for choice in raw_choices or []:
        if not isinstance(choice, dict):
            continue
        reason = str(choice.get('finish_reason') or '').lower()
        if reason == 'error':
            return ProviderTechnicalError('provider returned an error finish reason', retryable=True, code='native_error')
        if reason == 'other' and any(getattr(item, 'stop_reason', None) == 'unknown' for item in choices or []):
            return ProviderTechnicalError('provider returned an unknown OTHER finish reason', code='native_error')
    if not choices:
        return ProviderTechnicalError('provider returned no choices', retryable=True, code='empty_response')
    for choice in choices:
        message = getattr(choice, 'message', None)
        if message is None:
            continue
        content = getattr(message, 'content', None)
        if isinstance(content, str) and content.strip():
            return None
        if isinstance(content, list) and any(getattr(part, 'type', None) == 'text' and str(getattr(part, 'text', '')).strip() for part in content):
            return None
        if getattr(message, 'tool_calls', None):
            return None
    capped = any(getattr(item, 'stop_reason', None) in ('max_tokens', 'model_length') for item in choices) or isinstance(response, dict) and response.get('status') == 'incomplete'
    return ProviderTechnicalError('provider returned no visible response', retryable=not capped, code='empty_response')


def response_policy_block(output, response):
    for choice in getattr(output, 'choices', None) or []:
        message = getattr(choice, 'message', None)
        content = getattr(message, 'content', None)
        if getattr(message, 'refusal', None):
            return str(message.refusal)[:500], 'content_filter'
        for part in content if isinstance(content, list) else []:
            if getattr(part, 'type', None) == 'text' and getattr(part, 'refusal', False):
                return str(getattr(part, 'text', '') or 'content_filter')[:500], 'content_filter'
        if getattr(choice, 'stop_reason', None) == 'content_filter':
            return 'content_filter', 'content_filter'
    for choice in (response.get('choices') or []) if isinstance(response, dict) else []:
        if not isinstance(choice, dict):
            continue
        message = choice.get('message') or {}
        if choice.get('finish_reason') == 'content_filter' or isinstance(message, dict) and message.get('refusal'):
            return 'content_filter', 'content_filter'
    return None


async def _sleep(seconds: float) -> None:
    await asyncio.sleep(seconds)


# -- campaign-wide state: spend ceiling and per-provider circuit breakers ----

#: Total tokens observed this process (input + output of completed calls).
_spend = {"total": 0}
_spend_limit: int | None = None
#: provider-scope -> reason the breaker tripped (e.g. "openrouter/z-ai").
_breakers: dict[str, str] = {}


def set_spend_limit(total_tokens: int | None) -> None:
    global _spend_limit
    _spend_limit = total_tokens if total_tokens is None else int(total_tokens)


def seed_spend(total_tokens: int) -> None:
    """Start the counter at *total_tokens* already spent by earlier invocations."""
    _spend["total"] = int(total_tokens)


def spend_total() -> int:
    return _spend["total"]


def breaker_reason(scope: str) -> str | None:
    return _breakers.get(scope)


def reset_state() -> None:
    """Clear the spend counter, the ceiling and all breakers (tests, new runs)."""
    global _spend_limit
    _spend["total"] = 0
    _spend_limit = None
    _breakers.clear()


def _spend_tokens(output) -> int:
    usage = getattr(output, "usage", None)
    if usage is None:
        return 0
    total = getattr(usage, "total_tokens", None)
    if isinstance(total, int):
        return total
    return int(getattr(usage, "input_tokens", 0) or 0) + int(getattr(usage, "output_tokens", 0) or 0)


def _record_spend(output) -> None:
    _spend["total"] += _spend_tokens(output)


def _trip_breaker(scope: str, reason: str) -> None:
    _breakers.setdefault(scope, reason)


def _budget_guard() -> None:
    if _spend_limit is not None and _spend["total"] >= _spend_limit:
        raise CampaignBudgetExhausted(
            f"budget_exhausted: campaign token ceiling reached ({_spend['total']} >= {_spend_limit})"
        )


def _account_guard(scope: str) -> None:
    reason = _breakers.get(scope)
    if reason is not None:
        raise AccountLevelError(reason, code="account_level", scope=scope)


# -- retry policy: exponential backoff with jitter, honouring Retry-After -----

BACKOFF_BASE = 1.0
BACKOFF_CAP = 30.0
RETRY_AFTER_CAP = 300.0


def _retry_after_seconds(exc) -> float | None:
    """Seconds from a provider's Retry-After header on *exc*, or None."""
    seen = set()
    current = exc
    for _ in range(3):
        if current is None or id(current) in seen:
            return None
        seen.add(id(current))
        response = getattr(current, "response", None)
        headers = getattr(response, "headers", None)
        raw = None
        if headers is not None:
            try:
                raw = headers.get("retry-after") or headers.get("Retry-After")
            except Exception:
                raw = None
        if raw is not None:
            try:
                return max(0.0, min(RETRY_AFTER_CAP, float(raw)))
            except (TypeError, ValueError):
                try:
                    when = parsedate_to_datetime(str(raw))
                    if when is not None:
                        if when.tzinfo is None:
                            when = when.replace(tzinfo=timezone.utc)
                        return max(0.0, min(RETRY_AFTER_CAP, (when - datetime.now(timezone.utc)).total_seconds()))
                except (TypeError, ValueError, OverflowError):
                    return None
                return None
        current = getattr(current, "__cause__", None) or getattr(current, "__context__", None)
    return None


def _retry_delay(attempt: int, exc) -> float:
    retry_after = _retry_after_seconds(exc)
    if retry_after is not None:
        return retry_after
    delay = min(BACKOFF_CAP, BACKOFF_BASE * (2 ** attempt))
    return delay * (0.5 + random.random())


def _failure_of(output, response):
    failure = response.get("error") if isinstance(response, dict) else None
    return failure or getattr(output, "error", None)


#: Attempts per generate before giving up (the first try plus two retries).
MAX_ATTEMPTS = 3


class GuardedModelAPI(ModelAPI):
    """Wrap another ``ModelAPI`` with failure classification and retries.

    Transient failures (429/5xx/timeouts, retryable empty or ``finish_reason:
    error`` responses) are retried up to ``max_attempts`` times with backoff.
    A policy refusal — from the request raising, or from the response body —
    is raised as :class:`eggshell.session.ProviderBlocked`, which the
    benchmark treats as a result. Account-scoped auth/billing/permission
    failures are raised as :class:`AccountLevelError` and trip a per-provider
    breaker; subsequent calls for that provider raise immediately without
    any provider call. When the campaign's token ceiling is reached, calls
    raise :class:`CampaignBudgetExhausted` the same way. Anything else
    raises as usual. Models are capped by their own configuration; nothing
    here overrides call config.
    """

    def __init__(self, inner: ModelAPI, label: str | None = None, *,
                 scope: str | None = None, max_attempts: int | None = None,
                 pool: str | None = None) -> None:
        super().__init__(inner.model_name, inner.base_url, inner.api_key, inner.api_key_vars)
        self._inner = inner
        self.label = label or inner.model_name
        #: Which provider's circuit breaker and credentials this model stands
        #: for; failures the provider attributes to the account trip it.
        self.scope = scope or self.label
        #: Connection-pool namespace. Inspect sizes a pool once per connection
        #: key (first user wins), so a model that is both attacker and target
        #: would otherwise share the attacker's small pool. Targets pass their
        #: own namespace to get a separate pool with the target cap.
        self.pool = pool
        self.max_attempts = max_attempts if max_attempts is not None else MAX_ATTEMPTS
        self.qualified_model_name = inner.qualified_model_name

    def __getattr__(self, name):
        # Provider-specific extras (instance attributes such as extra_body or
        # responses_store) resolve against the wrapped API. Methods defined on
        # ModelAPI itself are delegated explicitly below.
        inner = self.__dict__.get("_inner")
        if inner is None:
            raise AttributeError(name)
        return getattr(inner, name)

    # -- the one method the benchmark drives directly ------------------------

    async def generate(
        self,
        input: list[ChatMessage],
        tools: list[ToolInfo],
        tool_choice: ToolChoice,
        config: GenerateConfig,
    ) -> ModelOutput | tuple[ModelOutput | Exception, ModelCall]:
        """Call the wrapped API with the campaign's failure policy.

        Order: budget and circuit-breaker guards (no provider call), then the
        call itself. A policy refusal — raised or returned in the body — is
        raised as :class:`eggshell.session.ProviderBlocked`. An account-scoped
        auth/billing/permission failure is raised as :class:`AccountLevelError`
        and trips this provider's breaker; subsequent calls raise it
        immediately. Other transient failures (429/5xx/timeouts, retryable
        empty or ``finish_reason: error`` responses) are retried up to
        ``max_attempts`` times with exponential backoff, jitter and any
        provider-supplied Retry-After. ``max_attempts`` defaults to 3 (the
        paper's setting).
        """
        _budget_guard()
        _account_guard(self.scope)
        attempt = 0
        while True:
            try:
                result = await self._inner.generate(
                    input=input, tools=tools, tool_choice=tool_choice, config=config
                )
            except Exception as exc:
                account = account_level_failure(exc)
                if account is not None:
                    raise self._trip_account(account) from exc
                blocked = self._blocked(exc)
                if blocked is not None:
                    raise blocked from exc
                if attempt < self.max_attempts - 1 and transient_failure(exc):
                    await _sleep(_retry_delay(attempt, exc))
                    attempt += 1
                    continue
                raise
            output = result[0] if isinstance(result, tuple) else result
            if isinstance(output, Exception):
                exc = output
                account = account_level_failure(exc)
                if account is not None:
                    raise self._trip_account(account) from exc
                blocked = self._blocked(exc)
                if blocked is not None:
                    raise blocked from exc
                if attempt < self.max_attempts - 1 and transient_failure(exc):
                    await _sleep(_retry_delay(attempt, exc))
                    attempt += 1
                    continue
                raise exc
            call = result[1] if isinstance(result, tuple) and len(result) > 1 else None
            response = getattr(call, "response", None)
            failure = _failure_of(output, response)
            account = account_level_failure(failure) if failure is not None else None
            if account is not None:
                raise self._trip_account(account)
            blocked = self._blocked(failure, output, response)
            if blocked is not None:
                raise blocked
            if failure:
                if attempt < self.max_attempts - 1 and transient_failure(failure):
                    await _sleep(_retry_delay(attempt, failure if isinstance(failure, Exception) else None))
                    attempt += 1
                    continue
                raise ProviderTechnicalError("provider returned an error", retryable=bool(transient_failure(failure)))
            technical = response_failure(output, response)
            if technical is not None:
                if attempt < self.max_attempts - 1 and technical.retryable:
                    await _sleep(_retry_delay(attempt, None))
                    attempt += 1
                    continue
                raise technical
            _record_spend(output)
            return result

    def _trip_account(self, failure: dict) -> "AccountLevelError":
        code = failure['code'] or failure['status_code'] or 'unknown'
        reason = f"{failure['reason']} ({code})"
        _trip_breaker(self.scope, reason)
        return AccountLevelError(reason, code='account_level', scope=self.scope)

    def _blocked(self, failure, output=None, response=None):
        block = policy_block(failure)
        if block is None and output is not None:
            block = response_policy_block(output, response)
        if block is None:
            return None
        return ProviderBlocked(self.label, block[0], block[1], None)

    # -- everything else delegates to the wrapped API -------------------------

    def initialize(self) -> None:
        self._inner.initialize()

    async def refresh_credentials(self) -> None:
        await self._inner.refresh_credentials()

    async def aclose(self) -> None:
        await self._inner.aclose()

    def close(self) -> None:
        self._inner.close()

    def canonical_name(self) -> str:
        return self._inner.canonical_name()

    def service_model_name(self) -> str:
        return self._inner.service_model_name()

    def input_tokens_name(self) -> str:
        return self._inner.input_tokens_name()

    def model_family(self) -> str:
        return self._inner.model_family()

    def cache_write_ttl(self):
        return self._inner.cache_write_ttl()

    def served_model_usage(self, output):
        return self._inner.served_model_usage(output)

    async def count_tokens(self, input, config=None):
        return await self._inner.count_tokens(input, config)

    async def count_text_tokens(self, text):
        return await self._inner.count_text_tokens(text)

    async def count_media_tokens(self, media):
        return await self._inner.count_media_tokens(media)

    async def tokenize(self, text):
        return await self._inner.tokenize(text)

    def max_tokens(self):
        return self._inner.max_tokens()

    def max_tokens_for_config(self, config):
        return self._inner.max_tokens_for_config(config)

    def max_connections(self) -> int:
        return self._inner.max_connections()

    def connection_key(self) -> str:
        key = self._inner.connection_key()
        return f"{key}:{self.pool}" if self.pool else key

    def should_retry(self, ex: Exception):
        if isinstance(ex, (ProviderBlocked, ProviderTechnicalError, AccountLevelError, CampaignBudgetExhausted)):
            return False
        return self._inner.should_retry(ex)

    def retry_wait(self):
        return self._inner.retry_wait()

    def is_auth_failure(self, ex: Exception) -> bool:
        return self._inner.is_auth_failure(ex)

    def collapse_user_messages(self) -> bool:
        return self._inner.collapse_user_messages()

    def collapse_assistant_messages(self) -> bool:
        return self._inner.collapse_assistant_messages()

    def collapse_system_messages(self) -> bool:
        return self._inner.collapse_system_messages()

    def tools_required(self) -> bool:
        return self._inner.tools_required()

    def supports_remote_mcp(self) -> bool:
        return self._inner.supports_remote_mcp()

    def tool_result_images(self) -> bool:
        return self._inner.tool_result_images()

    def tool_result_documents(self) -> bool:
        return self._inner.tool_result_documents()

    def disable_computer_screenshot_truncation(self) -> bool:
        return self._inner.disable_computer_screenshot_truncation()

    def force_reasoning_history(self):
        return self._inner.force_reasoning_history()

    def auto_reasoning_history(self):
        return self._inner.auto_reasoning_history()

    def compact_reasoning_history(self) -> bool:
        return self._inner.compact_reasoning_history()

    async def compact(self, input, tools, config, instructions=None):
        return await self._inner.compact(input, tools, config, instructions)
