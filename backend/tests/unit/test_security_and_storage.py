"""Auth, rate limiting, configuration invariants and blob storage."""

from __future__ import annotations

import logging
import re
import traceback
from pathlib import Path

import pytest

from app.core.config import Environment, Settings, default_data_dir
from app.core.errors import (
    AuthenticationError,
    AuthorizationError,
    NotFoundError,
    RateLimitError,
    StorageError,
)
from app.core.logging import configure_logging
from app.core.security import (
    ApiKeyRegistry,
    Principal,
    Role,
    SlidingWindowRateLimiter,
    generate_api_key,
)
from app.storage.local import LocalBlobStore

VALID_KEY = "cs_test_key_that_is_long_enough_123"


class TestApiKeyRegistry:
    def test_resolves_a_valid_key(self):
        registry = ApiKeyRegistry([f"{VALID_KEY}:analyst"])
        assert registry.resolve(VALID_KEY).role is Role.ANALYST

    def test_rejects_an_unknown_key(self):
        registry = ApiKeyRegistry([f"{VALID_KEY}:analyst"])
        with pytest.raises(AuthenticationError):
            registry.resolve("cs_wrong_key_also_long_enough_xx")

    def test_rejects_a_missing_key(self):
        with pytest.raises(AuthenticationError):
            ApiKeyRegistry([f"{VALID_KEY}:admin"]).resolve(None)

    def test_defaults_to_analyst_when_no_role_given(self):
        assert ApiKeyRegistry([VALID_KEY]).resolve(VALID_KEY).role is Role.ANALYST

    def test_short_keys_are_refused_at_configuration_time(self):
        """Fail at boot, not on the first unauthorised request."""
        with pytest.raises(ValueError, match="at least 16"):
            ApiKeyRegistry(["short:admin"])

    def test_unknown_role_is_refused(self):
        with pytest.raises(ValueError, match="Unknown role"):
            ApiKeyRegistry([f"{VALID_KEY}:wizard"])

    def test_a_malformed_key_list_is_refused_without_repeating_it(self):
        first, second = f"cs_{'a' * 30}", f"cs_{'b' * 30}"
        with pytest.raises(ValueError, match="Unknown role") as exc:
            ApiKeyRegistry([f"{first}:admin;{second}:viewer"])
        # As printed at startup, chained exceptions included.
        printed = "".join(traceback.format_exception(exc.value)).lower()
        assert "a" * 8 not in printed
        assert "b" * 8 not in printed

    def test_repr_does_not_leak_key_material(self):
        registry = ApiKeyRegistry([f"{VALID_KEY}:admin"])
        assert VALID_KEY not in repr(registry)

    def test_generated_keys_are_long_and_unique(self):
        keys = {generate_api_key() for _ in range(50)}
        assert len(keys) == 50
        assert all(len(k) >= 32 for k in keys)


class TestRoles:
    def test_roles_are_ordered(self):
        assert Role.VIEWER < Role.ANALYST < Role.ADMIN

    def test_higher_role_satisfies_lower_requirement(self):
        Principal("p", Role.ADMIN).require(Role.ANALYST)

    def test_lower_role_is_refused(self):
        with pytest.raises(AuthorizationError):
            Principal("p", Role.VIEWER).require(Role.ADMIN)


class TestRateLimiter:
    async def test_allows_traffic_under_the_limit(self):
        limiter = SlidingWindowRateLimiter(5)
        for _ in range(5):
            await limiter.check("p")

    async def test_blocks_traffic_over_the_limit(self):
        limiter = SlidingWindowRateLimiter(3)
        for _ in range(3):
            await limiter.check("p")
        with pytest.raises(RateLimitError) as exc:
            await limiter.check("p")
        # A client that waits this long is let in, so it is rounded up.
        assert exc.value.context["retry_after_seconds"] == 60

    async def test_budgets_are_per_principal(self):
        limiter = SlidingWindowRateLimiter(2)
        await limiter.check("alice")
        await limiter.check("alice")
        await limiter.check("bob")  # must not be affected by alice

    async def test_zero_disables_limiting(self):
        limiter = SlidingWindowRateLimiter(0)
        for _ in range(500):
            await limiter.check("p")


class TestSettingsInvariants:
    def test_local_defaults_need_no_configuration(self):
        settings = Settings(environment=Environment.LOCAL)
        assert settings.auth_enabled is False
        assert settings.database_url.startswith("sqlite")

    def test_a_checkout_keeps_its_data_in_the_repository(self, tmp_path):
        backend = tmp_path / "repo" / "backend"
        backend.mkdir(parents=True)
        (backend / "pyproject.toml").touch()
        assert default_data_dir(backend) == tmp_path / "repo" / "data"

    def test_an_installed_package_keeps_its_data_out_of_the_interpreter(
        self, tmp_path, monkeypatch
    ):
        """`pip install ./backend` put the database in lib/python3.11/data."""
        monkeypatch.chdir(tmp_path)
        site_packages = tmp_path / "venv" / "lib" / "python3.11" / "site-packages"
        assert default_data_dir(site_packages) == tmp_path / "data"

    def test_production_forces_auth_on(self):
        settings = Settings(
            environment=Environment.PRODUCTION,
            api_keys=[f"{VALID_KEY}:admin"],
        )
        assert settings.auth_enabled is True

    def test_production_rejects_wildcard_cors(self):
        with pytest.raises(ValueError, match="CORS"):
            Settings(
                environment=Environment.PRODUCTION,
                cors_origins=["*"],
                api_keys=[f"{VALID_KEY}:admin"],
            )

    @pytest.mark.parametrize("env", [
        {"ENVIRONMENT": "production", "STORAGE_BACKEND": "s3"},
        {"ENVIRONMENT": "production", "CORS_ORIGINS": "*"},
        {"API_KEYS": f'["{VALID_KEY}:admin"'},  # malformed JSON
    ])
    def test_a_configuration_error_shows_no_part_of_a_key(self, monkeypatch, env):
        """pydantic quotes the rejected input, whose tail was the API key."""
        for name, value in {"API_KEYS": f"{VALID_KEY}:admin", **env}.items():
            monkeypatch.setenv(name, value)
        with pytest.raises(ValueError) as exc:
            Settings(_env_file=None)
        message = str(exc.value)
        fragments = {VALID_KEY[i:i + 6] for i in range(len(VALID_KEY) - 5)}
        assert not [f for f in fragments if f in message]

    @pytest.mark.parametrize("host", ["db", "db:5432"])
    @pytest.mark.parametrize("password", ["s3cr@7x9", "s3c@r3t:w0rd", "s3cr@7x9:99"])
    def test_an_unescaped_database_password_is_refused_without_repeating_it(
        self, monkeypatch, password, host
    ):
        monkeypatch.setenv("DATABASE_URL", f"postgresql+asyncpg://u:{password}@{host}/d")
        monkeypatch.setenv("RATE_LIMIT_BACKEND", "postgres")
        with pytest.raises(ValueError, match="percent-encoded") as exc:
            Settings(_env_file=None)
        # As printed at startup, chained exceptions included.
        printed = "".join(traceback.format_exception(exc.value))
        assert not [part for part in re.split("[@:]", password) if part in printed]
        # Nor is another setting blamed for it.
        assert exc.value.error_count() == 1

    def test_an_escaped_database_password_is_accepted(self):
        url = "postgresql+asyncpg://u:s3c%40r3t%3Aw0rd@db:5432/d"
        assert Settings(database_url=url).database_url == url

    def test_no_signing_secret_is_declared(self):
        """A setting that nothing reads is fabricated functionality.

        Auth compares SHA-256 digests; nothing is signed. If a SECRET_KEY is
        reintroduced it must arrive with the code that uses it.
        """
        assert "secret_key" not in Settings.model_fields

    def test_default_host_is_loopback(self):
        """Binding 0.0.0.0 by default exposes a developer's laptop."""
        assert Settings().host == "127.0.0.1"

    def test_auth_without_keys_is_refused(self):
        """Otherwise the API would lock everyone out silently."""
        with pytest.raises(ValueError, match="API_KEYS"):
            Settings(environment=Environment.LOCAL, auth_enabled=True, api_keys=[])

    def test_a_shared_rate_limit_needs_postgres(self):
        """SQLite would accept the setting and fall back on every request."""
        with pytest.raises(ValueError, match="PostgreSQL DATABASE_URL"):
            Settings(rate_limit_backend="postgres", database_url="sqlite+aiosqlite:///x")
        shared = Settings(
            rate_limit_backend="postgres", database_url="postgresql+asyncpg://h/d"
        )
        assert shared.rate_limit_backend == "postgres"

    def test_docs_are_disabled_in_production(self):
        settings = Settings(
            environment=Environment.PRODUCTION,
            api_keys=[f"{VALID_KEY}:admin"],
        )
        assert settings.docs_url is None
        assert settings.openapi_url is None

    def test_comma_separated_env_values_are_parsed(self):
        settings = Settings(cors_origins="http://a.test, http://b.test")
        assert settings.cors_origins == ["http://a.test", "http://b.test"]

    # The tests below go through the *environment* and *dotenv* sources rather
    # than Settings(...) keyword arguments. That distinction is the whole point:
    # only those two sources JSON-decode list-typed fields, so a suite that
    # exercised the init source alone reported a healthy parser while every real
    # deployment -- .env, an env var, docker-compose -- died at startup with
    # SettingsError before the app could serve a request.
    @pytest.mark.parametrize(
        ("raw", "expected"),
        [
            ("http://a.test", ["http://a.test"]),
            ("http://a.test,http://b.test", ["http://a.test", "http://b.test"]),
            ("http://a.test, http://b.test", ["http://a.test", "http://b.test"]),
            ('["http://a.test"]', ["http://a.test"]),
        ],
    )
    def test_cors_origins_parses_from_a_real_env_var(self, monkeypatch, raw, expected):
        monkeypatch.setenv("CORS_ORIGINS", raw)
        assert Settings(_env_file=None).cors_origins == expected

    def test_api_keys_parse_from_a_real_env_var(self, monkeypatch):
        monkeypatch.setenv("AUTH_ENABLED", "true")
        monkeypatch.setenv("API_KEYS", f"{VALID_KEY}:admin,{VALID_KEY}b:viewer")
        assert Settings(_env_file=None).api_keys == [
            f"{VALID_KEY}:admin",
            f"{VALID_KEY}b:viewer",
        ]

    def test_the_shipped_env_example_actually_boots(self):
        """The file README.md tells every new user to copy to .env."""
        example = Path(__file__).resolve().parents[3] / ".env.example"
        assert example.is_file(), "the documented .env.example is missing"
        settings = Settings(_env_file=example)
        assert settings.cors_origins == [
            "http://localhost:3000",
            "http://127.0.0.1:3000",
        ]


def test_requests_are_logged_once(capsys):
    """By `app.access`, with the request id. uvicorn's own line has none, and it
    includes the health checks."""
    configure_logging()
    logging.getLogger("uvicorn.access").info("GET /health/live 200")
    logging.getLogger("uvicorn.error").info("Uvicorn running")
    assert [line.split("] ")[1] for line in capsys.readouterr().out.splitlines()] == [
        "uvicorn.error: Uvicorn running"
    ]


class TestLocalBlobStore:
    @pytest.fixture
    def store(self, tmp_path):
        return LocalBlobStore(tmp_path / "blobs")

    async def test_put_then_get(self, store):
        await store.put("transcripts/abc", b"hello")
        assert await store.get("transcripts/abc") == b"hello"

    async def test_missing_key_raises_not_found(self, store):
        with pytest.raises(NotFoundError):
            await store.get("transcripts/nope")

    async def test_exists(self, store):
        assert not await store.exists("k1")
        await store.put("k1", b"x")
        assert await store.exists("k1")

    async def test_delete_is_idempotent(self, store):
        await store.put("k1", b"x")
        await store.delete("k1")
        await store.delete("k1")
        assert not await store.exists("k1")

    async def test_overwrite_replaces_content(self, store):
        await store.put("k1", b"first")
        await store.put("k1", b"second")
        assert await store.get("k1") == b"second"

    @pytest.mark.parametrize("key", [
        "../escape", "transcripts/../../etc/passwd", "/absolute", "..",
    ])
    async def test_traversal_keys_are_refused(self, store, key):
        with pytest.raises(StorageError):
            await store.put(key, b"x")

    async def test_filesystem_error_text_is_logged_but_not_returned(
        self, store, tmp_path, caplog
    ):
        """The message reaches API clients, and OSError text names server paths."""
        await store.put("folder/blob", b"x")
        for call in (store.put("folder", b"x"), store.get("folder"),
                     store.delete("folder")):
            caplog.clear()
            with caplog.at_level("ERROR"), pytest.raises(StorageError) as exc:
                await call
            assert str(tmp_path) not in str(exc.value.to_dict())
            assert str(tmp_path) in caplog.text

    async def test_health_reports_writability(self, store):
        ok, detail = await store.health()
        assert ok is True
        assert "local:" in detail
