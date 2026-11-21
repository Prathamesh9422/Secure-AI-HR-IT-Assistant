"""Local MCP server for synthetic employee leave balances."""

import hashlib
from hmac import compare_digest
import os
from pathlib import Path
import re

from anyio import to_thread
import psycopg
import uvicorn
from dotenv import load_dotenv
from mcp.server import MCPServer
from mcp.server.auth.middleware.auth_context import get_access_token
from mcp.server.auth.provider import AccessToken, TokenVerifier
from mcp.server.auth.settings import AuthSettings
from mcp.server.mcpserver.exceptions import ToolError
from mcp.shared.exceptions import MCPError
from mcp.types import INVALID_PARAMS, ToolAnnotations


HOST = "127.0.0.1"
PORT = 8765
RESOURCE = f"http://{HOST}:{PORT}/mcp"
SCOPE = "leave:read"
DB_ROLE = "secure_hr_it_app"
TOKEN_VARIABLES = {"E101": "MCP_TOKEN_E101", "E102": "MCP_TOKEN_E102"}


class LocalTokenVerifier(TokenVerifier):
    """Accept only the two credentials provisioned by the local operator."""

    def __init__(self, tokens: dict[str, str]):
        if tokens.keys() != TOKEN_VARIABLES.keys() or any(
            not re.fullmatch(r"[A-Za-z0-9_-]{43}", token) for token in tokens.values()
        ) or len(set(tokens.values())) != len(TOKEN_VARIABLES):
            raise ValueError("Configure two distinct 32-byte URL-safe demo tokens.")
        self.digests = {
            employee_id: hashlib.sha256(token.encode()).digest()
            for employee_id, token in tokens.items()
        }

    async def verify_token(self, token: str) -> AccessToken | None:
        if not re.fullmatch(r"[A-Za-z0-9_-]{43}", token):
            return None
        digest = hashlib.sha256(token.encode()).digest()
        principal = None
        for employee_id, trusted_digest in self.digests.items():
            if compare_digest(digest, trusted_digest):
                principal = employee_id
        if principal is None:
            return None
        return AccessToken(
            token=token, client_id="local-hr-demo", subject=principal,
            scopes=[SCOPE], resource=RESOURCE,
        )


def read_leave_balance(employee_id: str) -> int | None:
    """Read one balance through the restricted role and a read-only transaction."""
    if os.getenv("DB_USER") != DB_ROLE or not os.getenv("DB_PASSWORD"):
        raise ToolError("The restricted database login is not configured.")

    try:
        connection = psycopg.connect(
            host=os.getenv("DB_HOST", HOST),
            port=os.getenv("DB_PORT", "5432"),
            dbname=os.getenv("DB_NAME", "secure_hr_it"),
            user=DB_ROLE,
            password=os.environ["DB_PASSWORD"],
            connect_timeout=5,
        )
        with connection, connection.cursor() as cursor:
            connection.read_only = True
            cursor.execute(
                """
                SELECT current_user, current_setting('transaction_read_only'),
                       has_any_column_privilege('public.employees', 'INSERT, UPDATE'),
                       has_table_privilege('public.employees', 'DELETE, TRUNCATE')
                """
            )
            if cursor.fetchone() != (DB_ROLE, "on", False, False):
                raise ToolError("The database role failed its read-only permissions check.")

            cursor.execute(
                "SELECT leave_balance FROM public.employees WHERE employee_id = %s",
                (employee_id,),
            )
            row = cursor.fetchone()
    except (psycopg.Error, OSError, RuntimeError):
        raise ToolError("The leave balance database is unavailable.") from None
    return row[0] if row is not None else None


async def reject_tool_arguments(context, call_next):
    if context.method == "tools/call" and (context.params or {}).get("arguments") not in (None, {}):
        raise MCPError(code=INVALID_PARAMS, message="This tool takes no arguments.")
    return await call_next(context)


def create_app(tokens: dict[str, str]):
    server = MCPServer(
        "Fictional HR Leave",
        auth=AuthSettings(
            # Reserved domain for a demo whose operator provisions tokens locally.
            issuer_url="https://local-demo.invalid",
            resource_server_url=RESOURCE,
            required_scopes=[SCOPE],
            validate_token_resource=True,
        ),
        token_verifier=LocalTokenVerifier(tokens),
        log_level="WARNING",
        middleware=[reject_tool_arguments],
    )

    @server.tool(annotations=ToolAnnotations(readOnlyHint=True))
    async def get_my_leave_balance() -> int:
        """Return the authenticated fictional employee's remaining leave days."""
        identity = get_access_token()
        if identity is None or identity.subject not in TOKEN_VARIABLES:
            raise ToolError("Employee authentication is required.")
        balance = await to_thread.run_sync(read_leave_balance, identity.subject)
        if balance is None:
            raise ToolError("No leave balance is available for this account.")
        return balance

    return server.streamable_http_app(host=HOST, stateless_http=True, json_response=True)


def main() -> None:
    load_dotenv(Path(__file__).resolve().parents[1] / ".env", interpolate=False)
    try:
        app = create_app({employee: os.getenv(variable, "") for employee, variable in TOKEN_VARIABLES.items()})
    except ValueError:
        raise SystemExit("Set two distinct local demo tokens before starting the server.") from None
    uvicorn.run(app, host=HOST, port=PORT, access_log=False, proxy_headers=False)


if __name__ == "__main__":
    main()
