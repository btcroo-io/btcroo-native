#include "protocol.h"
#include <ctype.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#if defined(KNG_USE_CURL)
#  include <curl/curl.h>
#elif defined(_WIN32)
#  define WIN32_LEAN_AND_MEAN
#  include <windows.h>
#  include <winhttp.h>
#else
#  include <dlfcn.h>
#endif

/* ============================================================================
 * Pool HTTPS Client (`kangaroo.ddga.ltd` / Wave 38 API)
 *   - POST /api/lease      (`maxTrails: 0` — zero cloud trail bandwidth!)
 *   - POST /api/checkpoint (verified `leaseToken`, `engine: "cuda"`, Full + Micro DPs)
 *   - GET  /api/status     (auto-halt if `puzzle140SolvedOnChain: true`)
 *   - Saves Ed25519 Signed DP Receipts to local `receipts.jsonl`
 *   - Supports `--dry-run` / offline mode with ZERO network activity!
 * ============================================================================ */

typedef struct {
    char  *data;
    size_t len;
    size_t cap;
} kng_buf_t;

static bool buf_append(kng_buf_t *b, const char *s, size_t n) {
    if (b->len + n + 1 > b->cap) {
        size_t next_cap = b->cap ? b->cap * 2 : 4096;
        while (next_cap < b->len + n + 1) next_cap *= 2;
        char *p = (char *)realloc(b->data, next_cap);
        if (!p) return false;
        b->data = p;
        b->cap  = next_cap;
    }
    memcpy(b->data + b->len, s, n);
    b->len += n;
    b->data[b->len] = '\0';
    return true;
}

static bool buf_append_str(kng_buf_t *b, const char *s) {
    return buf_append(b, s, strlen(s));
}

#if defined(KNG_USE_CURL) || !defined(_WIN32)
static size_t curl_write_cb(void *ptr, size_t size, size_t nmemb, void *userdata) {
    size_t total = size * nmemb;
    kng_buf_t *b = (kng_buf_t *)userdata;
    if (!buf_append(b, (const char *)ptr, total)) return 0;
    return total;
}
#endif

#if !defined(KNG_USE_CURL) && !defined(_WIN32)
typedef void kng_curl_t;
typedef void kng_curl_slist_t;
typedef int (*pfn_curl_easy_setopt_t)(kng_curl_t *, int, ...);
typedef int (*pfn_curl_easy_getinfo_t)(kng_curl_t *, int, ...);

static struct {
    bool tried;
    bool ok;
    kng_curl_t *(*easy_init)(void);
    pfn_curl_easy_setopt_t easy_setopt;
    int (*easy_perform)(kng_curl_t *);
    pfn_curl_easy_getinfo_t easy_getinfo;
    void (*easy_cleanup)(kng_curl_t *);
    kng_curl_slist_t *(*slist_append)(kng_curl_slist_t *, const char *);
    void (*slist_free_all)(kng_curl_slist_t *);
} g_dlcurl;

static bool load_dlcurl(void) {
    if (g_dlcurl.tried) return g_dlcurl.ok;
    g_dlcurl.tried = true;
    static const char *const libs[] = {
        "libcurl.so.4", "libcurl.so", "libcurl-gnutls.so.4", "libcurl.4.dylib", NULL
    };
    void *h = NULL;
    for (int i = 0; libs[i] && !h; ++i) {
        h = dlopen(libs[i], RTLD_LAZY | RTLD_LOCAL);
    }
    if (!h) return false;
    *(void **)(&g_dlcurl.easy_init)      = dlsym(h, "curl_easy_init");
    *(void **)(&g_dlcurl.easy_setopt)    = dlsym(h, "curl_easy_setopt");
    *(void **)(&g_dlcurl.easy_perform)   = dlsym(h, "curl_easy_perform");
    *(void **)(&g_dlcurl.easy_getinfo)   = dlsym(h, "curl_easy_getinfo");
    *(void **)(&g_dlcurl.easy_cleanup)   = dlsym(h, "curl_easy_cleanup");
    *(void **)(&g_dlcurl.slist_append)   = dlsym(h, "curl_slist_append");
    *(void **)(&g_dlcurl.slist_free_all) = dlsym(h, "curl_slist_free_all");
    g_dlcurl.ok = g_dlcurl.easy_init && g_dlcurl.easy_setopt && g_dlcurl.easy_perform &&
                  g_dlcurl.easy_getinfo && g_dlcurl.easy_cleanup &&
                  g_dlcurl.slist_append && g_dlcurl.slist_free_all;
    return g_dlcurl.ok;
}
#endif

static bool http_request(
    const char *method,
    const char *url,
    const char *json_body,
    long *out_http_status,
    kng_buf_t *out_resp
) {
    *out_http_status = 0;
    memset(out_resp, 0, sizeof(*out_resp));

#if defined(KNG_USE_CURL)
    CURL *curl = curl_easy_init();
    if (!curl) return false;
    struct curl_slist *headers = NULL;
    headers = curl_slist_append(headers, "Content-Type: application/json");
    headers = curl_slist_append(headers, "Accept: application/json");

    curl_easy_setopt(curl, CURLOPT_URL, url);
    curl_easy_setopt(curl, CURLOPT_HTTPHEADER, headers);
    curl_easy_setopt(curl, CURLOPT_WRITEFUNCTION, curl_write_cb);
    curl_easy_setopt(curl, CURLOPT_WRITEDATA, out_resp);
    curl_easy_setopt(curl, CURLOPT_CONNECTTIMEOUT, 8L);
    curl_easy_setopt(curl, CURLOPT_TIMEOUT, 20L);
    curl_easy_setopt(curl, CURLOPT_USERAGENT, "kangaroo-native-cuda/3.8");

    if (strcmp(method, "POST") == 0) {
        curl_easy_setopt(curl, CURLOPT_POST, 1L);
        curl_easy_setopt(curl, CURLOPT_POSTFIELDS, json_body ? json_body : "{}");
    }

    CURLcode res = curl_easy_perform(curl);
    if (res == CURLE_OK) {
        curl_easy_getinfo(curl, CURLINFO_RESPONSE_CODE, out_http_status);
    }
    curl_slist_free_all(headers);
    curl_easy_cleanup(curl);
    return res == CURLE_OK;

#elif defined(_WIN32)
    /* WinHTTP native HTTPS client (zero external DLL dependencies on Windows) */
    bool is_https = (strncmp(url, "https://", 8) == 0);
    const char *host_start = is_https ? (url + 8) : (strncmp(url, "http://", 7) == 0 ? url + 7 : url);
    const char *path_start = strchr(host_start, '/');
    char host_buf[256];
    char path_buf[512];
    INTERNET_PORT port = is_https ? INTERNET_DEFAULT_HTTPS_PORT : INTERNET_DEFAULT_HTTP_PORT;

    size_t host_len = path_start ? (size_t)(path_start - host_start) : strlen(host_start);
    if (host_len >= sizeof(host_buf)) return false;
    memcpy(host_buf, host_start, host_len);
    host_buf[host_len] = '\0';
    char *colon = strchr(host_buf, ':');
    if (colon) {
        *colon = '\0';
        port = (INTERNET_PORT)atoi(colon + 1);
    }
    snprintf(path_buf, sizeof(path_buf), "%s", path_start ? path_start : "/");

    wchar_t w_host[256], w_path[512], w_method[16];
    MultiByteToWideChar(CP_UTF8, 0, host_buf, -1, w_host, 256);
    MultiByteToWideChar(CP_UTF8, 0, path_buf, -1, w_path, 512);
    MultiByteToWideChar(CP_UTF8, 0, method, -1, w_method, 16);

    HINTERNET hSession = WinHttpOpen(L"kangaroo-native-cuda/3.8",
                                     WINHTTP_ACCESS_TYPE_DEFAULT_PROXY,
                                     WINHTTP_NO_PROXY_NAME, WINHTTP_NO_PROXY_BYPASS, 0);
    if (!hSession) return false;
    HINTERNET hConnect = WinHttpConnect(hSession, w_host, port, 0);
    if (!hConnect) { WinHttpCloseHandle(hSession); return false; }

    DWORD flags = is_https ? WINHTTP_FLAG_SECURE : 0;
    HINTERNET hRequest = WinHttpOpenRequest(hConnect, w_method, w_path, NULL,
                                            WINHTTP_NO_REFERER, WINHTTP_DEFAULT_ACCEPT_TYPES, flags);
    if (!hRequest) {
        WinHttpCloseHandle(hConnect);
        WinHttpCloseHandle(hSession);
        return false;
    }

    const wchar_t *hdrs = L"Content-Type: application/json\r\nAccept: application/json\r\n";
    DWORD body_len = (json_body && strcmp(method, "POST") == 0) ? (DWORD)strlen(json_body) : 0;
    BOOL ok = WinHttpSendRequest(hRequest, hdrs, (DWORD)-1L,
                                 body_len ? (LPVOID)json_body : WINHTTP_NO_REQUEST_DATA,
                                 body_len, body_len, 0);
    if (ok) ok = WinHttpReceiveResponse(hRequest, NULL);
    if (ok) {
        DWORD status = 0, status_sz = sizeof(status);
        WinHttpQueryHeaders(hRequest, WINHTTP_QUERY_STATUS_CODE | WINHTTP_QUERY_FLAG_NUMBER,
                            WINHTTP_HEADER_NAME_BY_INDEX, &status, &status_sz, WINHTTP_NO_HEADER_INDEX);
        *out_http_status = (long)status;

        for (;;) {
            DWORD avail = 0;
            if (!WinHttpQueryDataAvailable(hRequest, &avail) || avail == 0) break;
            char *chunk = (char *)malloc(avail);
            if (!chunk) { ok = FALSE; break; }
            DWORD read = 0;
            if (WinHttpReadData(hRequest, chunk, avail, &read) && read > 0) {
                if (!buf_append(out_resp, chunk, read)) { free(chunk); ok = FALSE; break; }
            }
            free(chunk);
        }
    }

    WinHttpCloseHandle(hRequest);
    WinHttpCloseHandle(hConnect);
    WinHttpCloseHandle(hSession);
    return ok != FALSE;
#else
    if (!load_dlcurl()) {
        fprintf(stderr, "[pool] Could not load libcurl.so.4; use --dry-run or install libcurl.\n");
        return false;
    }
    kng_curl_t *curl = g_dlcurl.easy_init();
    if (!curl) return false;
    kng_curl_slist_t *headers = NULL;
    headers = g_dlcurl.slist_append(headers, "Content-Type: application/json");
    headers = g_dlcurl.slist_append(headers, "Accept: application/json");

    g_dlcurl.easy_setopt(curl, 10002 /* CURLOPT_URL */, url);
    g_dlcurl.easy_setopt(curl, 10023 /* CURLOPT_HTTPHEADER */, headers);
    g_dlcurl.easy_setopt(curl, 20011 /* CURLOPT_WRITEFUNCTION */, curl_write_cb);
    g_dlcurl.easy_setopt(curl, 10001 /* CURLOPT_WRITEDATA */, out_resp);
    g_dlcurl.easy_setopt(curl, 78    /* CURLOPT_CONNECTTIMEOUT */, 8L);
    g_dlcurl.easy_setopt(curl, 13    /* CURLOPT_TIMEOUT */, 20L);
    g_dlcurl.easy_setopt(curl, 10018 /* CURLOPT_USERAGENT */, "kangaroo-native-cuda/3.8");
    if (strcmp(method, "POST") == 0) {
        g_dlcurl.easy_setopt(curl, 47    /* CURLOPT_POST */, 1L);
        g_dlcurl.easy_setopt(curl, 10015 /* CURLOPT_POSTFIELDS */, json_body ? json_body : "{}");
    }
    int res = g_dlcurl.easy_perform(curl);
    if (res == 0) {
        g_dlcurl.easy_getinfo(curl, 0x200002 /* CURLINFO_RESPONSE_CODE */, out_http_status);
    }
    g_dlcurl.slist_free_all(headers);
    g_dlcurl.easy_cleanup(curl);
    return res == 0;
#endif
}

/* Minimal zero-dependency JSON field extractors */
static bool json_extract_string(const char *json, const char *key, char *out, size_t out_cap) {
    if (!json || !key || !out || out_cap == 0) return false;
    char pat[128];
    snprintf(pat, sizeof(pat), "\"%s\"", key);
    const char *p = strstr(json, pat);
    if (!p) return false;
    p += strlen(pat);
    while (*p && (*p == ' ' || *p == '\t' || *p == ':' || *p == '\r' || *p == '\n')) p++;
    if (*p != '"') return false;
    p++;
    size_t i = 0;
    while (*p && *p != '"' && i + 1 < out_cap) {
        if (*p == '\\' && p[1]) p++;
        out[i++] = *p++;
    }
    out[i] = '\0';
    return *p == '"';
}

static bool json_extract_u64(const char *json, const char *key, uint64_t *out) {
    if (!json || !key || !out) return false;
    char pat[128];
    snprintf(pat, sizeof(pat), "\"%s\"", key);
    const char *p = strstr(json, pat);
    if (!p) return false;
    p += strlen(pat);
    while (*p && (*p == ' ' || *p == '\t' || *p == ':' || *p == '\r' || *p == '\n')) p++;
    if (!isdigit((unsigned char)*p)) return false;
    *out = strtoull(p, NULL, 10);
    return true;
}

static bool json_extract_bool(const char *json, const char *key, bool *out) {
    if (!json || !key || !out) return false;
    char pat[128];
    snprintf(pat, sizeof(pat), "\"%s\"", key);
    const char *p = strstr(json, pat);
    if (!p) return false;
    p += strlen(pat);
    while (*p && (*p == ' ' || *p == '\t' || *p == ':' || *p == '\r' || *p == '\n')) p++;
    if (strncmp(p, "true", 4) == 0)  { *out = true;  return true; }
    if (strncmp(p, "false", 5) == 0) { *out = false; return true; }
    return false;
}

/* Append each JSON object inside `"receipts":[{...},{...}]` to local receipts.jsonl */
static void persist_receipts_jsonl(const char *path, const char *resp_json) {
    if (!path || !path[0] || !resp_json) return;
    const char *p = strstr(resp_json, "\"receipts\"");
    if (!p) return;
    p = strchr(p, '[');
    if (!p) return;
    p++;

    FILE *fp = NULL;
    while (*p) {
        while (*p && isspace((unsigned char)*p)) p++;
        if (*p == ']') break;
        if (*p == ',') { p++; continue; }
        if (*p != '{') break;
        const char *obj_start = p;
        int depth = 0;
        bool in_str = false;
        while (*p) {
            if (*p == '"' && (p == obj_start || p[-1] != '\\')) in_str = !in_str;
            if (!in_str) {
                if (*p == '{') depth++;
                else if (*p == '}') {
                    depth--;
                    if (depth == 0) { p++; break; }
                }
            }
            p++;
        }
        if (depth == 0) {
            if (!fp) fp = fopen(path, "ab");
            if (fp) {
                fwrite(obj_start, 1, (size_t)(p - obj_start), fp);
                fputc('\n', fp);
            }
        }
    }
    if (fp) {
        fflush(fp);
        fclose(fp);
    }
}

void kng_pool_init(
    kng_pool_client_t *client,
    const char *pool_url,
    const char *owner,
    const char *engine_name,
    const char *receipts_path,
    bool dry_run
) {
    memset(client, 0, sizeof(*client));
    snprintf(client->pool_url, sizeof(client->pool_url), "%s",
             (pool_url && pool_url[0]) ? pool_url : KNG_DEFAULT_POOL_URL);
    /* Trim trailing slash */
    size_t ulen = strlen(client->pool_url);
    while (ulen > 1 && client->pool_url[ulen - 1] == '/') {
        client->pool_url[--ulen] = '\0';
    }
    snprintf(client->owner, sizeof(client->owner), "%s", owner ? owner : KNG_DEMO_BTC_ADDRESS);
    snprintf(client->engine_name, sizeof(client->engine_name), "%s",
             (engine_name && engine_name[0]) ? engine_name : "cuda");
    snprintf(client->receipts_path, sizeof(client->receipts_path), "%s",
             (receipts_path && receipts_path[0]) ? receipts_path : "receipts.jsonl");
    client->dry_run = dry_run;
}

bool kng_pool_acquire_lease(kng_pool_client_t *client, kng_puzzle_config_t *puzzle) {
    if (client->dry_run) {
        snprintf(client->lease_id, sizeof(client->lease_id), "dry-run-local-lease");
        snprintf(client->lease_token, sizeof(client->lease_token), "dry-run-token");
        return true;
    }

    char url[320];
    snprintf(url, sizeof(url), "%s/api/lease", client->pool_url);

    char body[512];
    snprintf(body, sizeof(body),
             "{\"owner\":\"%s\",\"puzzleId\":\"%s\",\"epoch\":\"%s\",\"maxTrails\":0}",
             client->owner, puzzle->puzzle_id, puzzle->epoch);

    long status = 0;
    kng_buf_t resp;
    if (!http_request("POST", url, body, &status, &resp)) {
        free(resp.data);
        return false;
    }
    bool ok = (status >= 200 && status < 300)
           && json_extract_string(resp.data, "leaseId", client->lease_id, sizeof(client->lease_id))
           && json_extract_string(resp.data, "leaseToken", client->lease_token, sizeof(client->lease_token));
    if (!ok) {
        fprintf(stderr, "[pool] POST /api/lease failed (HTTP %ld): %.200s\n",
                status, resp.data ? resp.data : "");
    }
    free(resp.data);
    return ok;
}

bool kng_pool_submit_checkpoint(
    kng_pool_client_t *client,
    const kng_puzzle_config_t *puzzle,
    uint64_t steps_delta,
    double ops_per_sec,
    bool closing,
    const kng_dp_record_t *dps,
    size_t dp_count,
    const kng_dp_record_t *micro_dps,
    size_t micro_dp_count,
    size_t *out_accepted_dps,
    size_t *out_accepted_micro_dps
) {
    if (out_accepted_dps)       *out_accepted_dps = 0;
    if (out_accepted_micro_dps) *out_accepted_micro_dps = 0;

    if (client->dry_run) {
        if (out_accepted_dps)       *out_accepted_dps = dp_count;
        if (out_accepted_micro_dps) *out_accepted_micro_dps = micro_dp_count;
        return true;
    }

    if (dp_count > KNG_API_MAX_DPS_PER_REQ)             dp_count = KNG_API_MAX_DPS_PER_REQ;
    if (micro_dp_count > KNG_API_MAX_MICRO_DPS_PER_REQ) micro_dp_count = KNG_API_MAX_MICRO_DPS_PER_REQ;

    kng_buf_t body = {0};
    char hdr[1024];
    snprintf(hdr, sizeof(hdr),
             "{\"puzzleId\":\"%s\",\"epoch\":\"%s\",\"leaseId\":\"%s\",\"leaseToken\":\"%s\","
             "\"owner\":\"%s\",\"stepsDelta\":%llu,\"opsPerSec\":%.0f,\"engine\":\"%s\","
             "\"closing\":%s,\"dps\":[",
             puzzle->puzzle_id, puzzle->epoch, client->lease_id, client->lease_token,
             client->owner, (unsigned long long)steps_delta, ops_per_sec, client->engine_name,
             closing ? "true" : "false");
    if (!buf_append_str(&body, hdr)) { free(body.data); return false; }

    for (size_t i = 0; i < dp_count; ++i) {
        char x_hex[65], s_hex[64], rec[384];
        kng_fe_to_hex(x_hex, &dps[i].x);
        kng_s192_to_signed_hex(s_hex, &dps[i].s);
        uint64_t st = ((uint64_t)dps[i].steps_hi << 32) | dps[i].steps_lo;
        snprintf(rec, sizeof(rec),
                 "%s{\"xHex\":\"%s\",\"sHex\":\"%s\",\"species\":%d,\"owner\":\"%s\",\"steps\":%llu}",
                 i > 0 ? "," : "", x_hex, s_hex, (int)dps[i].a_cur, client->owner,
                 (unsigned long long)st);
        if (!buf_append_str(&body, rec)) { free(body.data); return false; }
    }
    if (!buf_append_str(&body, "],\"microDps\":[")) { free(body.data); return false; }

    for (size_t i = 0; i < micro_dp_count; ++i) {
        char x_hex[65], s_hex[64], rec[384];
        kng_fe_to_hex(x_hex, &micro_dps[i].x);
        kng_s192_to_signed_hex(s_hex, &micro_dps[i].s);
        snprintf(rec, sizeof(rec),
                 "%s{\"xHex\":\"%s\",\"sHex\":\"%s\",\"species\":%d,\"owner\":\"%s\",\"tier\":\"native\"}",
                 i > 0 ? "," : "", x_hex, s_hex, (int)micro_dps[i].a_cur, client->owner);
        if (!buf_append_str(&body, rec)) { free(body.data); return false; }
    }
    if (!buf_append_str(&body, "]}")) { free(body.data); return false; }

    char url[320];
    snprintf(url, sizeof(url), "%s/api/checkpoint", client->pool_url);

    long status = 0;
    kng_buf_t resp;
    bool net_ok = http_request("POST", url, body.data, &status, &resp);
    free(body.data);

    if (!net_ok || status < 200 || status >= 300) {
        /* Retain DPs on non-2xx! Caller keeps staged queue intact. */
        fprintf(stderr, "[pool] POST /api/checkpoint failed (HTTP %ld) — retaining %zu DPs for retry.\n",
                status, dp_count);
        free(resp.data);
        return false;
    }

    uint64_t acc_dp = 0, acc_micro = 0;
    json_extract_u64(resp.data, "acceptedDps", &acc_dp);
    json_extract_u64(resp.data, "acceptedMicroDps", &acc_micro);
    if (out_accepted_dps)       *out_accepted_dps = (size_t)acc_dp;
    if (out_accepted_micro_dps) *out_accepted_micro_dps = (size_t)acc_micro;

    persist_receipts_jsonl(client->receipts_path, resp.data);
    free(resp.data);
    return true;
}

bool kng_pool_check_status(kng_pool_client_t *client, bool *out_puzzle_solved) {
    if (out_puzzle_solved) *out_puzzle_solved = false;
    if (client->dry_run) return true;

    char url[320];
    snprintf(url, sizeof(url), "%s/api/status", client->pool_url);

    long status = 0;
    kng_buf_t resp;
    if (!http_request("GET", url, NULL, &status, &resp) || status < 200 || status >= 300) {
        free(resp.data);
        return false;
    }

    bool solved_on_chain = false;
    json_extract_bool(resp.data, "puzzle140SolvedOnChain", &solved_on_chain);
    uint64_t vsteps = 0;
    if (json_extract_u64(resp.data, "verifiedStepsTotal", &vsteps)) {
        client->verified_steps_total = vsteps;
    }
    bool solved_hive = (resp.data && strstr(resp.data, "\"solved\":{\"puzzleId\"") != NULL);

    client->solved_on_chain = solved_on_chain || solved_hive;
    if (out_puzzle_solved) *out_puzzle_solved = client->solved_on_chain;

    free(resp.data);
    return true;
}
