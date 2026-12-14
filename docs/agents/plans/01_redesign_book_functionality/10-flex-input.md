# Stage 10. Fetch and validate Flex execution reports

[Plan and shared checks](01-broker-order-identity.md) · Requires [09 · Retire completed orders and bound startup reads](09-order-termination.md).

One PR, one commit. Suggested subject `Read recent Flex executions with bounded requests [llm]`.

## Outcome

Provide a bounded, asynchronous source of recent execution evidence that can also parse an operator-supplied CSV offline. This stage introduces no automatic accounting changes. Stage 11 calls it only when ordinary IB recovery leaves a known gap.

## Configuration and request flow

1. Add validated optional Flex settings to `haymaker/config/settings.py`, `loader.py` and `live_base_config.yaml`. Proposed values are a disabled default, query ID, report time zone, request timeout and overall deadline. Use the configured execution-level query covering the recent trading window. Keep the token exclusively in a process environment variable such as `IBKR_FLEX_TOKEN`, optionally supplied by the operator's existing environment loader. Never edit or parse a user's `.env`. Do not put a token in the YAML, CLI arguments, config representation or saved Book.
2. Document this narrow secret exception to the usual configuration convention in `AGENTS.md` and `docs/source/configuration.rst`. Validate missing credentials and invalid time zones when enabled. When disabled, require no credentials and make no requests.
3. Add a small injectable Flex client and a separate CSV parser under `haymaker/`. Prefer the standard library and offload blocking I/O and parsing. The installed `ib_insync.FlexReport` expects XML report data and its polling does not provide the required deadline. Keep Book and the live callback path free of HTTP.
4. Use HTTPS Flex Web Service version 3. Follow [IB's generation protocol](https://www.interactivebrokers.com/docs/web-api/flex-web-service/using-flex-web-service/generate-the-report) with the configured template ID. Parse the XML status and reference code. Ignore the URL returned in the response. Retrieve the report through the fixed [GetStatement endpoint](https://www.interactivebrokers.com/docs/web-api/api-reference/get-statement) using that reference code. Enforce the generation limit of one request per second and ten per minute across retries. Poll only recoverable pending statuses with bounded delays. Reject redirection of credentials.
5. Limit response size, socket time and total elapsed time. Distinguish cancellation, report pending, service failure, invalid token, empty results and malformed input. Redact URLs, query strings, response bodies and credentials in all error paths. Discard work that finishes after cancellation. No real API call belongs in tests.

## CSV contract

The supplied example contains 35 columns, eight execution rows, blank rows and two trailing rows labelled `query id` and `token`. Treat the entire file as sensitive. The extra rows are local material and cannot be assumed to appear in an API response. Never use embedded credentials. Ignore only clearly identified non-execution trailer rows and blanks. Fail on malformed execution-like rows. Build synthetic fixtures by hand.

- Parse CSV quoting and the optional UTF-8 BOM. Select columns by header. Verify required headings and reject duplicates. Keep string identifiers intact, including `ClientAccountID`, `ExecID`, `OrderReference`, `OrderID` and `BrokerageOrderID`. The last two are report identifiers. Neither substitutes for API `orderId` or `permId`.
- Parse `Conid`, `Buy/Sell`, signed `Quantity`, `Price`, `Commission` and `CommissionCurrency`. Support quoted decimal commas and decimal points with unambiguous `Decimal` conversion. Validate sign and finite values. Preserve report signs, order type, code and source provenance. Separate an absent fee from zero.
- Parse `Date/Time` and `OrderTime` as fourteen digits and `TradeDate` separately. Use the explicitly configured report time zone. Reject ambiguous or impossible local times unless independently resolved. Preserve the raw time and normalized UTC time. Do not infer the zone from the machine or the trading date.
- Detect duplicate or corrected rows and conflicting economics. Flag unsupported row types. Preserve unknown realized PnL as missing. See [IB's confirmation fields](https://www.ibkrguides.com/reportingreference/reportguide/trade%20confirmation%20configuration.htm).

## Acceptance

Add `tests/test_flex_input.py`. Run `.venv/bin/python -m pytest tests/test_flex_input.py tests/test_config.py tests/test_cli.py`.

Use a fake clock and transport. Cover immediate success, pending then success, timeout, cancellation, pacing, invalid XML, CSV errors, redacted exceptions and missing settings. Test the sample layout with synthetic values, ordinary API rows without trailers, references of different lengths, signed sales, decimal commas, wrong accounts, missing references, duplicate executions and daylight-saving transitions. Assert no raw response, credentials or sensitive trailer values reach logs.

Next step · [11 · Resolve known execution gaps with Flex](11-flex-recovery.md)
