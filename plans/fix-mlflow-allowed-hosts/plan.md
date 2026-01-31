# Fix MLflow Host Validation Error in Docker Setup

**Branch:** `fix/mlflow-allowed-hosts`
**Description:** Fix the MLflow server rejecting Docker container requests by correcting the `--allowed-hosts` configuration syntax.

## Goal

Resolve the MLflow host validation error where the server rejects requests from the `trainmodel` Docker container despite security middleware appearing to accept "all" hosts. The root cause is that `"all"` is not a valid value for `--allowed-hosts` - MLflow expects either `"*"` (asterisk wildcard) or explicit hostnames.

## Root Cause Analysis

The error message shows:
```
[MLflow] Security middleware enabled. Allowed hosts: all.
WARNING mlflow.server.fastapi_security: Rejected request with invalid Host header: server:5000
```

The issue is that MLflow's `--allowed-hosts` option does **not** recognize `"all"` as a keyword. According to [MLflow's official documentation](https://mlflow.org/docs/latest/self-hosting/security/network/), valid values are:
- Specific hostnames: `"mlflow.company.com,192.168.1.100"`
- Wildcard patterns: `"*.company.com,192.168.*"`
- Universal wildcard: `"*"` (allows ALL hosts)

The string `"all"` is being interpreted literally as a hostname pattern, not as a special keyword to allow all hosts.

## Implementation Options

### Option A: Use Asterisk Wildcard (Recommended for Development)
Change `--allowed-hosts "all"` to `--allowed-hosts "*"` to allow all hosts.

**Pros:** Simple one-character fix, works for all Docker service names
**Cons:** Disables host validation entirely (acceptable for development)

### Option B: Use Explicit Docker Service Names
Change `--allowed-hosts "all"` to `--allowed-hosts "server:5000,localhost:5000,127.0.0.1:5000"`.

**Pros:** More secure, explicit allowlist
**Cons:** Must be updated if service names change

### Option C: Use Environment Variable in docker-compose.yml
Set `MLFLOW_SERVER_ALLOWED_HOSTS=*` in the server service environment.

**Pros:** Configuration is visible in docker-compose.yml
**Cons:** Adds another configuration location

### Option D: Disable Security Middleware Entirely
Use `--disable-security-middleware` or set `MLFLOW_SERVER_DISABLE_SECURITY_MIDDLEWARE=true`.

**Pros:** Removes all security restrictions for development
**Cons:** Disables other security features beyond host validation

## Recommended Approach

**Option A** is the simplest and most appropriate fix for a development/workshop environment. The single-character change from `"all"` to `"*"` directly addresses the issue.

## Implementation Steps

### Step 1: Fix the --allowed-hosts Syntax in runServer.sh
**Files:** `/home/alejandro-rico/Documentos/BLen360/TallerMLFlow/runServer.sh`
**What:** Change `--allowed-hosts "all"` to `--allowed-hosts "*"` on line 10. The asterisk is the correct MLflow syntax for allowing all hosts.
**Testing:**
1. Run `docker compose up server` and verify the log shows: `[MLflow] Security middleware enabled. Allowed hosts: *.`
2. Run `docker compose up` and verify the `trainmodel` container successfully connects to the server without "Invalid Host header" warnings.
3. Verify the MLflow UI is accessible at `http://localhost:8000`

## References

- [MLflow Network Security Documentation](https://mlflow.org/docs/latest/self-hosting/security/network/)
- [MLflow Environment Variables](https://mlflow.org/docs/latest/python_api/mlflow.environment_variables.html)
- [Security Middleware PR #17910](https://github.com/mlflow/mlflow/pull/17910)
