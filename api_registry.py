"""Central API registry — ONE place listing every API.

One login (`POST /api/login`) unlocks all of these; there is no per-API login
and no per-API username/password. Data APIs are authenticated separately and
server-side with `X-API-Key` (`DATA_API_KEY` / per-config key), NOT with the
app login username/password. `DATA_API_URL` is NOT used; sources come from this
registry + saved `settings.json` `api.base_url`.

Each entry is classified: `kind` (login|data) + `category` + `schema`.
  - category "finance" -> accounting APIs (balance sheet + P&L capable)
  - category "sales"   -> sales/sales-register APIs (NOT full accounting)
  - category "login"   -> auth API (not a data source)
"""

# Hosts (subdomains of globaltechsolution.com.np; all distinct)
MYOMS_HOST = "myoms.globaltechsolution.com.np"        # myoms web app (login / selection)
MYOMSAPI_HOST = "myomsapi.globaltechsolution.com.np:802"  # myoms DATA API (http, :802)
POWERBIAPI_HOST = "powerbiapi.globaltechsolution.com.np"  # Power BI data API

# ----------------------------------------------------------------------
# Registry. Exposed at GET /api/list. `kind`: "login"|"data".
# `category`: "finance"|"sales"|"login". `schema`: accounting|sales_register.
# ----------------------------------------------------------------------
API_REGISTRY = [
    # ---- Login API (myoms web; server-side check; NOT a data source) ----
    {
        "id": "myoms_login",
        "kind": "login",
        "category": "login",
        "method": "POST",
        "url": f"https://{MYOMS_HOST}/User/CheckUser",
        "page_url": f"https://{MYOMS_HOST}/user/login",
        "success_redirect": f"https://{MYOMS_HOST}/selection",
        "auth": "form (txtUserName/txtUserPassword/UserType)",
        "used_by": "/api/login",
    },
    # ---- 1) Power BI finance API (separate subdomain; no myoms web login) ----
    {
        "id": "account_transaction",
        "kind": "data",
        "category": "finance",
        "method": "GET",
        "url": f"https://{POWERBIAPI_HOST}/api/MasterList/AccountTransaction",
        "db_param": "dbname",
        "default_db": "AI00008301",
        "query": {"dbname": "AI00008301"},
        "auth": "X-API-Key optional; no myoms web login; no-key works; slow ~19MB",
        "schema": "accounting",
        "note": "Voucher-wise; Ledger/Account Group/Voucher Number/Date/Debit Amount/Credit Amount/Source -> canonical; balance sheet + P&L capable.",
    },
    # ---- 2) myomsapi finance API (:802, http; X-API-Key server-side) ----
    {
        "id": "mobile_finance_report",
        "kind": "data",
        "category": "finance",
        "method": "GET",
        "url": f"http://{MYOMSAPI_HOST}/api/MasterList/MobileFinanceReport",
        "db_param": "dbname",
        "default_db": "AI00008301",
        "query": {"dbname": "AI00008301"},
        "auth": "X-API-Key (DATA_API_KEY); server-side; no myoms web login; slow ~22MB",
        "schema": "accounting",
        "note": "Voucher-wise; VNo/VDate/Source/GlDesc/GrpDesc/Catagory/LocalDrAmt/LocalCrAmt; balance sheet + P&L capable.",
    },
    # ---- 3) myomsapi sales API (:802, http; no myoms web login) ----
    {
        "id": "datewise_monthly_sales_register",
        "kind": "data",
        "category": "sales",
        "method": "GET",
        "url": f"http://{MYOMSAPI_HOST}/api/MasterList/DatewiseMonthlySalesRegister",
        "db_param": "dbname",
        "default_db": "SAYY008201",
        "query": {"dbname": "SAYY008201", "Glcode": ""},
        "auth": "X-API-Key optional; no myoms web login; no-key works on this myoms",
        "schema": "sales_register",
        "note": "NOT full accounting: no Source/GlDesc/Dr-Cr; Grpdesc=null; monthly sales register; NOT balance sheet/P&L.",
        "hidden": True,  # hidden in UI list for now; still usable via get_api()
    },
    # ---- 4) Power BI sales API (powerbiapi host; UI preset "datewiseSalesPowerbi") ----
    {
        "id": "datewise_monthly_sales_register_powerbi",
        "kind": "data",
        "category": "sales",
        "method": "GET",
        "url": f"https://{POWERBIAPI_HOST}/api/MasterList/DatewiseMonthlySalesRegister",
        "db_param": "dbname",
        "default_db": "AI00008301",
        "query": {"dbname": "AI00008301", "Glcode": ""},
        "auth": "X-API-Key optional; no myoms web login",
        "schema": "sales_register",
        "note": "Sales register from powerbiapi host (same host as AccountTransaction); monthly sales register; NOT balance sheet/P&L.",
    },
]

# Public (no login) paths.
# Public (no login). NOTE: app keeps `/api/list` + data/chat PROTECTED;
# only `/api/login`, `/health`, static, and the app's own pre-login config
# endpoints are public so the UI can save/test a source before Step-2 login.
PUBLIC_PATHS = {
    "/api/login", "/health", "/", "/docs", "/openapi.json", "/redoc",
    # app's own config management (not data/chat); see `/api/list` for protected listing
    "/api/configs", "/api/config", "/api/config/current", "/api/config/save",
    "/api/config/test", "/api/config/switch", "/api/config/refresh",
    "/api/config/update", "/api/config/mapping", "/api/configs/clear",
}


def list_apis(kind: str | None = None, category: str | None = None) -> list[dict]:
    """Return the registry (entries flagged `hidden` are omitted), optionally filtered by kind/category."""
    out = [a for a in API_REGISTRY if not a.get("hidden")]
    if kind:
        out = [a for a in out if a.get("kind") == kind]
    if category:
        out = [a for a in out if a.get("category") == category]
    return out


def get_api(api_id: str) -> dict | None:
    return next((a for a in API_REGISTRY if a.get("id") == api_id), None)
