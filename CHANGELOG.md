# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

<!-- ## Unreleased -->

## [0.9.1](https://github.com/unioslo/mreg-api/releases/tag/0.9.1) - 2026-12-07

### Fixed

- `MregClient.bacnet.get_by_host()` using incorrect query parameter `hostname` instead of `host__name`.

## [0.9.0](https://github.com/unioslo/mreg-api/releases/tag/0.9.0) - 2026-10-30

### Added

- `Community.network_cidr` field.
- `MregClient.community.first()` and `MregClient.community.refresh()`.
- `MregClient.community.list()` accepts `limit` and query filter keyword arguments.

### Changed

- **BREAKING:** `MregClient.community` has a new interface. Methods that look up or create communities still take a `network` argument. Methods that operate on an existing community take a `Community` object and no network, reading it from `Community.network_cidr` instead. IDs and names are no longer accepted by these methods.

  | Before                                         | After                                      |
  | ---------------------------------------------- | ------------------------------------------ |
  | `create(network, name, description)`           | `create(name, description, network)`       |
  | `get_by_name(name, network)`                   | `get(name, network)`                       |
  | `get_by_id(community_id, network)`             | `get(community_id, network)`               |
  | `update(community, network, name=..., ...)`    | `update(community, name=..., ...)`         |
  | `delete(community, network)`                   | `delete(community)`                        |
  | `get_hosts(community, network)`                | `get_hosts(community)`                     |
  | `add_host(community, network, host, ...)`      | `add_host(community, host, ...)`           |
  | `remove_host(community, network, host, ...)`   | `remove_host(community, host, ...)`        |

- **BREAKING:**: `CommunityManager.update()` no longer returns the updated community. Call `MregClient.community.refresh(community)` to get the updated community.
- **BREAKING:** Looking up a nonexistent community by ID now raises `EntityNotFound`, like other managers. Previously `get_by_id()` raised `NotFoundError`.
- **BREAKING:** Community names are normalized to lowercase in lookups, matching the server. Previously `get_by_name("LAB")` did not match a community named `lab` when the network was given as a `Network` object.
- `CommunityManager.update()` returns the community as refetched from the server.

### Removed

- **BREAKING:** `MregClient.community.get_by_name()` and `MregClient.community.get_by_id()`. Use `MregClient.community.get()`.

## [0.8.3](https://github.com/unioslo/mreg-api/releases/tag/0.8.3) - 2026-10-26

### Changed

- **BREAKING:** `MregClient.test_auth()` now raises `ConnectionFailedError` on connection errors instead of letting them propagate as `httpx2.RequestError`.

## [0.8.2](https://github.com/unioslo/mreg-api/releases/tag/0.8.2) - 2026-10-26

### Changed

- **BREAKING:** Now uses httpx2 instead of httpx due to the lack of maintenance of httpx, as well as to remove the reliance on certifi as a certificate source.

## [0.8.1](https://github.com/unioslo/mreg-api/releases/tag/0.8.1) - 2026-10-22

### Fixed

- Dependencies affected by the eMudhra/emSign root cert vulnerabilities.

## [0.8.0](https://github.com/unioslo/mreg-api/releases/tag/0.8.0) - 2026-10-15

### Added

- Status-based HTTP error classes, all subclassing `exceptions.HTTPStatusError`:
  - `exceptions.ClientError` (4xx) with subclasses `BadRequestError` (400), `UnauthorizedError` (401), `ForbiddenError` (403), `NotFoundError` (404) and `ConflictError` (409).
  - `exceptions.ServerError` (5xx).
- `exceptions.http_error_class(status_code)` to look up the error class for a status code.

### Changed

- **BREAKING**: HTTP errors are now classified by status code instead of HTTP method. Failed requests raise a status-based subclass of `HTTPStatusError` (see Added). The HTTP method is still available via `exc.request.method`.
- **BREAKING**: `MregClient.network.community.get_by_id(required=False)` now only returns `None` on 404. Other errors (e.g. 403, 5xx) are raised. `required=True` raises `NotFoundError` instead of `GetError` on 404.
- **BREAKING**: `exceptions.LoginFailedError` and `exceptions.InvalidAuthTokenError` now subclass `exceptions.UnauthorizedError`. `InvalidAuthTokenError` previously subclassed `LoginFailedError`.

### Removed

- **BREAKING**: Method-based HTTP errors `exceptions.GetError`, `PostError`, `PatchError` and `DeleteError`, along with `exceptions.ERROR_MAPPING` and `exceptions.determine_http_error_class()`. Catch the status code-based classes instead (e.g. `NotFoundError`, `ConflictError` for specific statuses, `ClientError` for any 4xx response, `ServerError` for any 5xx response, or `HTTPStatusError` for any failed request).

## [0.7.0](https://github.com/unioslo/mreg-api/releases/tag/0.7.0) - 2026-10-13

### Added

- `MregClient.network.update(network=)` parameter to change the network address of an existing network.
- `MregClient.zone` now has public `forward` and `reverse` sub-managers for ID-based lookups and standalone use.
  - Can also be accessed directly via new `MregClient.forward_zone` and `MregClient.reverse_zone` properties.

### Changed

- All `create` and `update` methods now support specifying their required arguments positionally. Previously, these parameters were inconsistent and were often keyword-only.
- **BREAKING**: All `update` methods now use the name `ref` for their first parameter (the object reference). Previously named after the managed entity:
  - `MregClient.host.update()`: `host=` → `ref=`
  - `MregClient.hostgroup.update()`: `hostgroup=` → `ref=`
  - `MregClient.label.update()`: `label=` → `ref=`
  - `MregClient.role.update()`: `role=` → `ref=`
  - `MregClient.atom.update()`: `atom=` → `ref=`
  - `MregClient.permission.update()`: `permission=` → `ref=`
  - `MregClient.network_policy_attribute.update()`: `attr=` → `ref=`
  - `MregClient.network_policy.update()`: `policy=` → `ref=`
  - `MregClient.network.update()`: `network=` → `ref=`
  - `MregClient.ip_address.update()`: `ip=` → `ref=`
  - `MregClient.cname.update()`: `cname=` → `ref=`
  - `MregClient.hinfo.update()`: `hinfo=` → `ref=`
  - `MregClient.naptr.update()`: `naptr=` → `ref=`
  - `MregClient.srv.update()`: `srv=` → `ref=`
  - `MregClient.ptr_override.update()`: `ptr=` → `ref=`
  - `MregClient.sshfp.update()`: `sshfp=` → `ref=`
  - `MregClient.location.update()`: `location=` → `ref=`
- **BREAKING**: `MregClient.network.update(network=)` parameter now refers to a new network address for the network, not the reference to the existing network.
- `MregClient.hostgroup.create(description=)` now takes `None` (the default) to omit the description, replacing the `UNSET` sentinel. Passing `description=None` now omits the field instead of sending a null value. This was a bug, as host groups do not support null descriptions.
- `MregClient.host.update(comment=)` parameter now takes `None` and defaults to `None`. No changes in behavior when omitted compared to before (`""` was also treated as no comment, thus not included in the payload).

### Fixed

- Docstrings for the `ttl` parameter in `MregClient.srv.create()` and `MregClient.sshfp.create()` described update semantics ("omit to leave unchanged") that do not apply to creation. The default TTL is used when unspecified.
- `MregClient.cname.update()` docstring now documents the full set of accepted reference types (`int | str | CNAME`).

## [0.6.1](https://github.com/unioslo/mreg-api/releases/tag/0.6.1) - 2026-10-07

### Changed

- `MregClient.network.community.get()` now always raises `EntityNotFound` if the community cannot be found.
- `MregClient.network.community.get_by_id()` now raises `GetError` if the community cannot be found (404).

### Removed

- Error wrappers for M2M get methods. Now uses the server's own error responses.

## [0.6.0](https://github.com/unioslo/mreg-api/releases/tag/0.6.0) - 2026-09-24

### Added

- `models.history.HistoryItem.message` property to get a human-readable message describing the history item.
- Models for heterogeneous history item data:
  - `models.history.HistoryUpdate`: updated data in a history item.
  - `models.history.HistoryRelation`: addition/removal of relations in a history item.
- `exceptions.ResponseError` superclass for all errors that carry an HTTP `response`. Guarantees non-optional `.response`, `.request`, and `.status_code`.
- `exceptions.UnexpectedResponseError` for 2xx responses whose body/content is unusable (e.g. created-but-no-body, missing token). Subclass of `APIError`.
- `exceptions.PreconditionError` for client-side preflight guards that refuse an operation before contacting the server (e.g. deleting a resource still in use). Responseless.
- Nicer error messages for failed resource mutation in convenience methods:
  - `MregClient.hostgroup.add_owner()`
  - `MregClient.hostgroup.remove_owner()`
  - `MregClient.hostgroup.add_host()`
  - `MregClient.hostgroup.remove_host()`
  - These methods still raise `PostError` or `DeleteError`, but now with a more descriptive message. The original exception is preserved as the cause (`__cause__`) of the new exception.
- `force` argument for `MregClient.role.delete()` and `MregClient.atom.delete()` to allow deletion of roles/atoms even if they are in use.
- Improved type annotations and method overloads for Zone and Delegation methods.
- `exceptions.APIError.detail` property to get the detail string from the parsed error(s).

### Fixed

- Helpful "Endpoint not found" message for 404s on missing endpoints was silently discarded, showing the raw server text instead. The hint (including the library version) is now rendered by `exceptions.APIError.formatted_message()`.
- Legacy server error responses shaped `{"error": "<message>"}` (returned by a number of endpoints instead of the drf-standardized-errors shape) are now parsed and rendered like any other error, instead of surfacing as an unparseable raw JSON blob with a `Failed to parse response text` log line.
- Client-side checking of values using stale local object in certain methods:
  - `MregClient.role.add_atom()`
  - `MregClient.role.remove_atom()`
  - `MregClient.role.add_label()`
  - `MregClient.role.remove_label()`

  These methods now rely on the API to validate the request and return appropriate errors. This allows for more accurate error reporting, as the API may have additional validation rules that the client is not aware of.

### Changed

- `Zone` is no longer a concrete type. It is now a type alias for `ForwardZone | ReverseZone`.
- `Delegation` is no longer a concrete type. It is now a type alias for `ForwardZoneDelegation | ReverseZoneDelegation`.
- `exceptions.APIError.errors` is not always an instance of `MREGErrorResponse`. If the response cannot be parsed, it will be an empty `MREGErrorResponse` with type `"unknown"`.
- `client.check_response()` no longer takes a `url` argument; the endpoint is now derived from the response when rendering error messages.
- `client.check_response()` no longer takes a `operation_type` argument; the HTTP method is now derived from the response when choosing the appropriate exception type.
- **BREAKING**: `exceptions.APIError` (via `ResponseError`) now requires a `response` keyword-only argument. Message-only construction of HTTP errors is no longer supported.
- **BREAKING**: `exceptions.APIError.response`, `.request`, and `.status_code` are now non-optional. The `__cause__`-based fallbacks have been removed.
- **BREAKING**: Default `str()` rendering of HTTP errors changed to a multi-line format: a status-first header line (`{code} {reason}: {method} {url}`) followed by a pluralized `N error(s):` list of the parsed error(s) as `attr: detail (code)` (or the endpoint-not-found hint / raw response text when there are none).
- **BREAKING**: `LoginFailedError` is now raised only for rejected credentials (carries the response). Connection failures raise `InternalError`, a missing token raises `UnexpectedResponseError`, and an unparseable token raises `MregValidationError`.
- **BREAKING**: `ForceMissing` now subclasses `PreconditionError` (was `MregApiBaseError`). `role.delete()` and `atom.delete()` now raise `ForceMissing` (a `PreconditionError`) instead of `DeleteError` when the resource is still in use and `force` is False.
- `MregClient.ipaddress.associate_mac` now raises `ForceMissing` instead of `EntityAlreadyExists` when the IP address already has an associated MAC address and `force` is False.

### Removed

- `Zone.type_by_name()` class method.
- `Delegation.type_by_zone()` class method.
- `Delegation.endpoint_with_name()` class method.

### Deprecated

- `exceptions.APIError.details` property, replaced by `exceptions.APIError.error_message`.
- `exceptions.APIError.details_json` property, replaced by `exceptions.APIError.errors.as_json_str()`.
- `exceptions.UnexpectedDataError`, replaced by `exceptions.UnexpectedResponseError`.

## [0.5.0](https://github.com/unioslo/mreg-api/releases/tag/0.5.0) - 2026-09-01

### Added

- `mreg_api.requestlog` module that defines request/response log data structures. This includes the `RequestLog` class for storing and retrieving request records, as well as filtering capabilities.
- `MregClient(request_log_size=...)` parameter to size the request log.
- `EventKind.TRUNCATION` event kind. Recorded on `MregClient.events` when a list GET request matches more objects than the requested `limit`, so consumers can react to dropped results.
- `MregClient.*.refresh()` method to refresh an object with the latest data from the API. Used to update the state of an object after an `update()` call.

### Changed

- Client request/response history is now stored in a `RequestLog` instance, accessible via the `MregClient.requests` property.
- **BREAKING:** `limit` semantics for list GET requests (`MregClient.get_list()` and `MregClient.get_typed()`). Previously, matching more results than `limit` raised `TooManyResults`. Now the results are truncated to `limit` and an `EventKind.TRUNCATION` event is recorded instead of raising. Passing `None` (the default) leaves results unrestricted.
  - The emitted event contains an ObjectRef to the GET request URL, so consumers can correlate the event with the request that caused it (subject to change in the future).
- `MregClient.hostgroup.add_host()` now raises `EntityAlreadyExists` if the host is already a member of the host group, instead of raising a generic `PostError` with a 409 response.
- `MregClient.hostgroup.remove_host()` now raises `EntityNotFound` if the host is not a member of the host group, instead of raising a generic `DeleteError` with a 404 response.

### Deprecated

- `MregClient.get_client_history()` method. Use `MregClient.requests.get()` instead.
- `MregClient.clear_client_history()` method. Use `MregClient.requests.clear()` instead.
- `MregClient(history_size=...)` parameter. Use `request_log_size` instead; `history_size` remains as an alias.
- `exceptions.TooManyResults`. See the truncation behaviour above.

### Removed

- **BREAKING:** `MregClient.get_list_generic()` method. Its behaviour is now part of `MregClient.get_list()`.

## [0.4.0](https://github.com/unioslo/mreg-api/releases/tag/0.4.0) - 2026-08-24

### Added

- `MregClient.community` property to access the `CommunityManager` for managing communities.
  - Still exists via `MregClient.network.community`.
- `EventLog.get(subject=..., kind=..., level=..., min_level=...)` method to support retrieving events and filtering by a combination of subject, kind, and level. This replaces the existing `get_for`, `get_by_kind`, `get_by_level`, and `get_at_or_above` methods, and allows one to combine all their filters in a single call. Currently, only intersections of filters are supported (i.e. events must match all filters to be returned). Future releases may support unions of filters (i.e. events matching any filter will be returned).
- `MregClient.policy` property that groups the existing `MregClient.atom`, `MregClient.role`, `MregClient.label` into a common namespace as `MregClient.policy.role`, `MregClient.policy.atom`, and `MregClient.policy.label`.

### Changed

- `MregClient.*.create()` semantics and return type changes:
  - POST requests now prefer to return the created object found in the response, rather than fetching the object again from the API via the location header. The manager falls back on fetching via location header if the response does not contain the created object.
  - `create()` method return type changed from `T | None` to `T`. Never returns None.
  - `create(fetch_after_create)` parameter removed.
- `models.LDAPHealth` now defines `status` as a `Literal["OK", "Down", "Unknown"]` type instead of a generic string.
- `models.UserInfo` now has defaults for all its fields.
- `MregClient.community.create()` now returns the created `Community` object instead of a boolean indicating success.
- Default limit of 500 for `list()` calls has been changed to `None` (unrestricted).

### Removed

- **BREAKING:** `create(fetch_after_create)` parameter. No longer has any meaning as each endpoint returns a valid object representation in the response body after creation.

### Deprecated

- `EventLog.get_all()` -> `EventLog.get()`
- `EventLog.get_for()` -> `EventLog.get(subject=...)`
- `EventLog.get_by_kind()` -> `EventLog.get(kind=...)`
- `EventLog.get_by_level()` -> `EventLog.get(level=...)`
- `EventLog.get_at_or_above()` -> `EventLog.get(min_level=...)`

## [0.3.0](https://github.com/unioslo/mreg-api/releases/tag/0.3.0) - 2026-08-12

### Added

- `Host.get_community_associations(name: str)` method to retrieve all ipaddress->community associations for the host with the given community name.
- `Network.get_communities(name: str)` method to retrieve all communities with the given name.

### Changed

- **BREAKING**: `MregClient` is no longer a singleton. Each instance is independent and maintains its own state. The `MregClient.get_instance()` method has been removed. Each instantiation of `MregClient` is now independent and maintains its own state, including history, events and cache.
- `Network.get_community()` now ignores case when searching for communities by name. It returns the first community with the given name, or None if not found.

### Removed

- **BREAKING**: `MregClient.reset_instance` removed because the singleton pattern has been removed.

## [0.2.3](https://github.com/unioslo/mreg-api/releases/tag/0.2.3) - 2026-05-21

### Fixed

- Fixed `NAPTR` fields missing defaults after removal of nullability.

## [0.2.2](https://github.com/unioslo/mreg-api/releases/tag/0.2.2) - 2026-04-23

### Changed

- Removed nullability of `NAPTR` fields.

### Removed

- Duplicate endpoint `Endpoints.NAPTRs`. Now only `Endpoints.Naptrs` exists.

## [0.2.1](https://github.com/unioslo/mreg-api/releases/tag/0.2.1) - 2026-04-20

### Added

- `APIMixin.endpoint_with_id` property for getting the endpoint for the object with its ID, used for operations on the object itself (PATCH, DELETE, etc.). Used by default in `APIMixin.patch()` and `APIMixin.delete()`. Subclasses can override `endpoint_with_id` to provide custom endpoint resolution for these operations.

### Removed

- `Community.patch()`. Now uses `APIMixin.patch()`.
- `Community.delete()`. Now uses `APIMixin.delete()`.
- `APIMixin.patch()` response validation.

### Deprecated

- `APIMixin.patch()` parameter `validate`. Will be removed in 0.3.0.

## [0.2.0](https://github.com/unioslo/mreg-api/releases/tag/0.2.0) - 2026-04-16

### Added

- `MregClient(user_agent=)` parameter for setting a custom user agent.

### Changed

- **Breaking:** `MregClient.{get,post,patch,delete}()`:
  - All arguments apart from `path` are now keyword-only.
  - Replace parameter `**kwargs` with an explicit `json: Json | None = None` parameter.
- **Breaking:** `APIMixin.patch()`:
  - Renamed parameter `fields` to `data` (type changed from `Mapping[str, Any]` to `Json`)
  - Added parameter `params: QueryParams | None = None`
  - Made parameter `validate` keyword-only.
- **Breaking:** `APIMixin.create()`:
  - Renamed parameter `params` to `data` (type unchanged)
  - Made parameter `fetch_after_create` keyword-only.
- **Breaking:** `Community.patch()` (Mirrors `APIMixin.patch`):
  - Renamed parameter `fields` to `data` (type changed from `Mapping[str, Any]` to `Json`)
  - Added parameter `params: QueryParams | None = None`
  - Made parameter `validate` keyword-only.

## [0.1.5](https://github.com/unioslo/mreg-api/releases/tag/0.1.5) - 2026-03-26

### Added

- `ObjectRef.field` field to declare the name of the field the `value` pertains to. Defaults to `"id"`. This allows referencing objects by fields other than their primary ID (e.g. `field="ipaddress"`).

### Changed

- Docstrings converted from Sphinx-style to Google-style.
- `Community.remove_host()` `ipaddress` parameter now defaults to `None`.
- `ObjectRef.id` renamed to `ObjectRef.value`. Since `field` can now point to non-ID fields, `value` more accurately describes the attribute as the value of whichever field is referenced.

## [0.1.4](https://github.com/unioslo/mreg-api/releases/tag/0.1.4) - 2026-03-24

### Added

- `mreg_api.events.EventLevel` enum with values DEBUG, INFO, WARNING, ERROR, CRITICAL to represent the severity level of events.
- `mreg_api.events.EventLog.get_by_level(level: EventLevel)` method to retrieve events with exactly the given level.
- `mreg_api.events.EventLog.get_at_or_above(level: EventLevel)` method to retrieve events at or above the given severity level.

### Changed

- `mreg_api.events.Event` now has a `level` attribute of type `EventLevel` in addition to the existing `kind` attribute. This allows for more granular categorization of events by severity level in handlers.
- `mreg_api.events.EventKind` now only describes the type of the event, not its severity.
- `mreg_api.events.EventKind.INFO` renamed to `EventKind.NOTICE` to avoid ambiguity with `EventLevel.INFO`.

### Removed

- `mreg_api.events.EventKind.WARNING`. Moved to `EventLevel` enum.

## [0.1.3](https://github.com/unioslo/mreg-api/releases/tag/0.1.3) - 2026-03-23

### Added

- Event log functionality to MREG API client, including event recording and retrieval, with the ability for consumers to subscribe to events.
  - Accessed via `MregClient.events`, which is an instance of `mreg_api.events.EventLog`.
  - Event log max size can be controlled via the `event_log_size` parameter to `MregClient` (default: 100). Passing in `None` means unlimited size.

### Removed

- `FrozenModel` note system, replaced with the more comprehensive and flexible event log system.

## [0.1.2](https://github.com/unioslo/mreg-api/releases/tag/0.1.2) - 2026-03-18

### Added

- All models with `get` or `fetch` methods in `mreg_api.models.models` are now accessible as attributes of `MregClient` in lowercase form. For example, `MregClient().host` gives access to the `Host` model.
- `timeout` parameter to `MregClient` to configure request timeouts.
- `page_size` parameter to `MregClient` to configure default page size for list GET requests.
- `Host.add_mx` method to add an MX record to a host.
- `Host.remove_mx` method to remove an MX from a host.
- `MX.create_mx` convenience method to create an MX record.

## [0.1.0](https://github.com/unioslo/mreg-api/releases/tag/0.1.0) - 2026-01-27

### Added

- Initial release of MREG API client library.
