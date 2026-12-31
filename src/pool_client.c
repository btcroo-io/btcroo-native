#if defined(__APPLE__)
#  ifndef _DARWIN_C_SOURCE
#    define _DARWIN_C_SOURCE
#  endif
#elif !defined(_WIN32)
#  ifndef _POSIX_C_SOURCE
#    define _POSIX_C_SOURCE 200809L
#  endif
#endif

#include "ed25519_internal.h"
#include "protocol.h"
#include <ctype.h>
#include <errno.h>
#include <inttypes.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#if defined(KNG_USE_CURL)
#  include <curl/curl.h>
#endif

#if defined(_WIN32)
#  define WIN32_LEAN_AND_MEAN
#  include <fcntl.h>
#  include <io.h>
#  include <sys/stat.h>
#  include <windows.h>
#  include <winhttp.h>
#else
#  include <dlfcn.h>
#  include <fcntl.h>
#  include <pthread.h>
#  include <sys/stat.h>
#  include <unistd.h>
#endif

/* ============================================================================
 * Pool HTTPS Client (api.btcroo.io)
 *   - Enforces strict https:// scheme (loopback http:// only on explicit opt-in)
 *   - Disables HTTP redirects and caps response buffering at 1 MiB
 *   - Uses platform-absolute system paths for dynamic libcurl fallback
 *   - Verifies Ed25519 receipt signatures + canonical dpHash/ownerHash before
 *     dropping staged Full DPs or persisting compact single-line receipts.jsonl
 * ============================================================================ */

typedef struct {
    char  *data;
    size_t len;
    size_t cap;
} kng_buf_t;

static bool buf_append_cap(kng_buf_t *b, const char *s, size_t n, size_t max_bytes) {
    if (!b || (!s && n > 0u)) return false;
    if (n > max_bytes || b->len > max_bytes - n) return false;
    if (n > SIZE_MAX - 1u - b->len) return false;
    size_t needed = b->len + n + 1u;
    if (needed > b->cap) {
        size_t next_cap = b->cap ? b->cap : 4096u;
        while (next_cap < needed) {
            if (next_cap > max_bytes / 2u) {
                next_cap = max_bytes + 1u;
                break;
            }
            next_cap *= 2u;
        }
        if (next_cap < needed) next_cap = needed;
        char *p = (char *)realloc(b->data, next_cap);
        if (!p) return false;
        b->data = p;
        b->cap  = next_cap;
    }
    if (n > 0u) memcpy(b->data + b->len, s, n);
    b->len += n;
    b->data[b->len] = '\0';
    return true;
}

static bool buf_append(kng_buf_t *b, const char *s, size_t n) {
    return buf_append_cap(b, s, n, KNG_HTTP_MAX_RESP_BYTES);
}

static bool buf_append_str(kng_buf_t *b, const char *s) {
    if (!s) return false;
    return buf_append(b, s, strlen(s));
}

static bool buf_append_json_escaped(kng_buf_t *b, const char *s) {
    static const char HEX[] = "0123456789abcdef";
    if (!s) return false;
    if (!buf_append(b, "\"", 1u)) return false;
    for (const unsigned char *p = (const unsigned char *)s; *p; ++p) {
        unsigned char c = *p;
        if (c == '"') {
            if (!buf_append(b, "\\\"", 2u)) return false;
        } else if (c == '\\') {
            if (!buf_append(b, "\\\\", 2u)) return false;
        } else if (c == '\b') {
            if (!buf_append(b, "\\b", 2u)) return false;
        } else if (c == '\f') {
            if (!buf_append(b, "\\f", 2u)) return false;
        } else if (c == '\n') {
            if (!buf_append(b, "\\n", 2u)) return false;
        } else if (c == '\r') {
            if (!buf_append(b, "\\r", 2u)) return false;
        } else if (c == '\t') {
            if (!buf_append(b, "\\t", 2u)) return false;
        } else if (c < 0x20u || c == 0x7Fu) {
            char esc[7] = { '\\', 'u', '0', '0', HEX[c >> 4], HEX[c & 0xFu], '\0' };
            if (!buf_append(b, esc, 6u)) return false;
        } else {
            char ch = (char)c;
            if (!buf_append(b, &ch, 1u)) return false;
        }
    }
    return buf_append(b, "\"", 1u);
}

void kng_sanitize_log_ascii(char *dst, size_t dst_cap, const char *src, size_t max_src_len) {
    if (!dst || dst_cap == 0u) return;
    if (!src) {
        dst[0] = '\0';
        return;
    }
    size_t w = 0u;
    for (size_t i = 0u; i < max_src_len && src[i] != '\0' && w + 1u < dst_cap; ++i) {
        unsigned char c = (unsigned char)src[i];
        if (c == '\r' || c == '\n' || c == '\t') {
            dst[w++] = ' ';
        } else if (c < 0x20u || c >= 0x7Fu) {
            dst[w++] = '?';
        } else {
            dst[w++] = (char)c;
        }
    }
    dst[w] = '\0';
}

uint64_t kng_pool_retry_backoff_ms(uint32_t consecutive_failures, uint64_t jitter_seed) {
    uint32_t exp_step = (consecutive_failures == 0u) ? 0u
                      : (consecutive_failures - 1u < 4u) ? (consecutive_failures - 1u)
                      : 4u;
    uint64_t base_ms = 5000ULL << exp_step;
    if (base_ms > 60000ULL) base_ms = 60000ULL;

    uint64_t z = jitter_seed + ((uint64_t)(consecutive_failures + 1u) * 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    z ^= (z >> 31);

    if (base_ms >= 60000ULL) {
        /* At the 60s cap, jitter within [50000 ms .. 60000 ms] so multi-GPU rigs desynchronize. */
        return 50000ULL + (z % 10001ULL);
    }
    uint64_t span = base_ms / 4ULL;
    uint64_t out  = base_ms + (span > 0ULL ? (z % (span + 1ULL)) : 0ULL);
    if (out < 5000ULL)  out = 5000ULL;
    if (out > 60000ULL) out = 60000ULL;
    return out;
}

/* ==================== Strict URL Scheme & Authority Validation ==================== */

static bool is_loopback_host(const char *host) {
    if (!host) return false;
    return strcmp(host, "127.0.0.1") == 0
        || strcmp(host, "localhost") == 0
        || strcmp(host, "[::1]") == 0;
}

static bool parse_validate_http_url(
    const char *url,
    bool allow_insecure_http,
    bool *out_is_https,
    char *out_host,
    size_t out_host_cap,
    uint16_t *out_port,
    char *out_path,
    size_t out_path_cap
) {
    if (!url || !url[0]) return false;
    size_t url_len = strlen(url);
    if (url_len >= 512u) return false;

    for (size_t i = 0; i < url_len; ++i) {
        unsigned char c = (unsigned char)url[i];
        if (c <= 0x20u || c >= 0x7Fu) return false;
        if (c == '@' || c == '?' || c == '#' || c == '\\') return false;
    }

    bool is_https = false;
    const char *auth_start = NULL;
    if (strncmp(url, "https://", 8u) == 0) {
        is_https = true;
        auth_start = url + 8;
    } else if (allow_insecure_http && strncmp(url, "http://", 7u) == 0) {
        is_https = false;
        auth_start = url + 7;
    } else {
        return false;
    }

    const char *slash = strchr(auth_start, '/');
    size_t auth_len = slash ? (size_t)(slash - auth_start) : strlen(auth_start);
    if (auth_len == 0u || auth_len >= 256u) return false;

    char auth[256];
    memcpy(auth, auth_start, auth_len);
    auth[auth_len] = '\0';

    char host_buf[256];
    uint16_t port = is_https ? 443u : 80u;
    if (auth[0] == '[') {
        char *close_br = strchr(auth, ']');
        if (!close_br || close_br == auth + 1) return false;
        size_t hlen = (size_t)(close_br - auth + 1);
        if (hlen >= sizeof(host_buf)) return false;
        memcpy(host_buf, auth, hlen);
        host_buf[hlen] = '\0';
        if (close_br[1] != '\0') {
            if (close_br[1] != ':' || !isdigit((unsigned char)close_br[2])) return false;
            char *endp = NULL;
            errno = 0;
            unsigned long p = strtoul(close_br + 2, &endp, 10);
            if (errno != 0 || !endp || *endp != '\0' || p == 0ul || p > 65535ul) return false;
            port = (uint16_t)p;
        }
    } else {
        char *colon = strchr(auth, ':');
        if (colon) {
            if (colon == auth || !isdigit((unsigned char)colon[1])) return false;
            if (strchr(colon + 1, ':') != NULL) return false;
            char *endp = NULL;
            errno = 0;
            unsigned long p = strtoul(colon + 1, &endp, 10);
            if (errno != 0 || !endp || *endp != '\0' || p == 0ul || p > 65535ul) return false;
            port = (uint16_t)p;
            size_t hlen = (size_t)(colon - auth);
            if (hlen >= sizeof(host_buf)) return false;
            memcpy(host_buf, auth, hlen);
            host_buf[hlen] = '\0';
        } else {
            snprintf(host_buf, sizeof(host_buf), "%s", auth);
        }
    }

    if (!host_buf[0]) return false;
    if (!is_https && !is_loopback_host(host_buf)) return false;

    if (out_is_https) *out_is_https = is_https;
    if (out_port)     *out_port = port;
    if (out_host) {
        if (strlen(host_buf) + 1u > out_host_cap) return false;
        snprintf(out_host, out_host_cap, "%s", host_buf);
    }
    if (out_path) {
        const char *pstr = slash ? slash : "/";
        if (strlen(pstr) + 1u > out_path_cap) return false;
        snprintf(out_path, out_path_cap, "%s", pstr);
    }
    return true;
}

/* ==================== Transport Layer (libcurl / WinHTTP / dlopen) ==================== */

#if defined(KNG_USE_CURL) || !defined(_WIN32)
static size_t curl_write_cb(void *ptr, size_t size, size_t nmemb, void *userdata) {
    if (size != 0u && nmemb > SIZE_MAX / size) return 0u;
    size_t total = size * nmemb;
    if (total == 0u) return 0u;
    kng_buf_t *b = (kng_buf_t *)userdata;
    if (!buf_append(b, (const char *)ptr, total)) return 0u;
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
    void *handle;
    int (*global_init)(long);
    kng_curl_t *(*easy_init)(void);
    pfn_curl_easy_setopt_t easy_setopt;
    int (*easy_perform)(kng_curl_t *);
    pfn_curl_easy_getinfo_t easy_getinfo;
    void (*easy_cleanup)(kng_curl_t *);
    kng_curl_slist_t *(*slist_append)(kng_curl_slist_t *, const char *);
    void (*slist_free_all)(kng_curl_slist_t *);
} g_dlcurl;

static pthread_mutex_t g_dlcurl_lock = PTHREAD_MUTEX_INITIALIZER;

static bool load_dlcurl(void) {
    pthread_mutex_lock(&g_dlcurl_lock);
    if (g_dlcurl.tried) {
        bool ok = g_dlcurl.ok;
        pthread_mutex_unlock(&g_dlcurl_lock);
        return ok;
    }
    g_dlcurl.tried = true;
    static const char *const libs[] = {
#if defined(__APPLE__)
        "/usr/lib/libcurl.4.dylib",
        NULL
#else
        "/usr/lib/x86_64-linux-gnu/libcurl.so.4",
        "/usr/lib/aarch64-linux-gnu/libcurl.so.4",
        "/usr/lib64/libcurl.so.4",
        "/usr/lib/libcurl.so.4",
        "/lib/x86_64-linux-gnu/libcurl.so.4",
        "/lib/aarch64-linux-gnu/libcurl.so.4",
        "/lib64/libcurl.so.4",
        "/lib/libcurl.so.4",
        "/usr/lib/x86_64-linux-gnu/libcurl-gnutls.so.4",
        "/usr/lib/aarch64-linux-gnu/libcurl-gnutls.so.4",
        NULL
#endif
    };
    void *h = NULL;
    for (int i = 0; libs[i] && !h; ++i) {
        h = dlopen(libs[i], RTLD_LAZY | RTLD_LOCAL);
    }
    if (!h) {
        pthread_mutex_unlock(&g_dlcurl_lock);
        return false;
    }
    void *sym = NULL;
    sym = dlsym(h, "curl_global_init");    memcpy(&g_dlcurl.global_init,    &sym, sizeof(sym));
    sym = dlsym(h, "curl_easy_init");      memcpy(&g_dlcurl.easy_init,      &sym, sizeof(sym));
    sym = dlsym(h, "curl_easy_setopt");    memcpy(&g_dlcurl.easy_setopt,    &sym, sizeof(sym));
    sym = dlsym(h, "curl_easy_perform");   memcpy(&g_dlcurl.easy_perform,   &sym, sizeof(sym));
    sym = dlsym(h, "curl_easy_getinfo");   memcpy(&g_dlcurl.easy_getinfo,   &sym, sizeof(sym));
    sym = dlsym(h, "curl_easy_cleanup");   memcpy(&g_dlcurl.easy_cleanup,   &sym, sizeof(sym));
    sym = dlsym(h, "curl_slist_append");   memcpy(&g_dlcurl.slist_append,   &sym, sizeof(sym));
    sym = dlsym(h, "curl_slist_free_all"); memcpy(&g_dlcurl.slist_free_all, &sym, sizeof(sym));
    g_dlcurl.ok = g_dlcurl.easy_init && g_dlcurl.easy_setopt && g_dlcurl.easy_perform &&
                  g_dlcurl.easy_getinfo && g_dlcurl.easy_cleanup &&
                  g_dlcurl.slist_append && g_dlcurl.slist_free_all;
    if (g_dlcurl.ok && g_dlcurl.global_init) {
        if (g_dlcurl.global_init(3L /* CURL_GLOBAL_DEFAULT */) != 0) {
            g_dlcurl.ok = false;
        }
    }
    if (!g_dlcurl.ok) {
        dlclose(h);
        memset(&g_dlcurl, 0, sizeof(g_dlcurl));
        g_dlcurl.tried = true;
        pthread_mutex_unlock(&g_dlcurl_lock);
        return false;
    }
    g_dlcurl.handle = h;
    pthread_mutex_unlock(&g_dlcurl_lock);
    return true;
}
#endif

static bool http_request_opts(
    const char *method,
    const char *url,
    const char *json_body,
    bool allow_insecure_http,
    long connect_timeout_sec,
    long total_timeout_sec,
    long *out_http_status,
    kng_buf_t *out_resp
) {
    *out_http_status = 0;
    memset(out_resp, 0, sizeof(*out_resp));
    if (connect_timeout_sec <= 0L) connect_timeout_sec = 5L;
    if (total_timeout_sec <= 0L)   total_timeout_sec   = 10L;

    bool is_https = false;
    char host_buf[256];
    char path_buf[512];
    uint16_t port = 0u;
    if (!parse_validate_http_url(url, allow_insecure_http, &is_https,
                                 host_buf, sizeof(host_buf), &port,
                                 path_buf, sizeof(path_buf))) {
        return false;
    }

#if defined(KNG_USE_CURL)
    CURL *curl = curl_easy_init();
    if (!curl) return false;
    struct curl_slist *headers = NULL;
    struct curl_slist *h1 = curl_slist_append(headers, "Content-Type: application/json");
    if (!h1) {
        curl_easy_cleanup(curl);
        return false;
    }
    headers = h1;
    struct curl_slist *h2 = curl_slist_append(headers, "Accept: application/json");
    if (!h2) {
        curl_slist_free_all(headers);
        curl_easy_cleanup(curl);
        return false;
    }
    headers = h2;
    struct curl_slist *resolve_list = NULL;
    const char *env_resolve = getenv("KNG_CURL_RESOLVE");
    if (env_resolve && env_resolve[0]) {
        resolve_list = curl_slist_append(resolve_list, env_resolve);
        if (!resolve_list || curl_easy_setopt(curl, CURLOPT_RESOLVE, resolve_list) != CURLE_OK) {
            if (resolve_list) curl_slist_free_all(resolve_list);
            curl_slist_free_all(headers);
            curl_easy_cleanup(curl);
            return false;
        }
    }

    bool proto_ok = false;
#  if defined(CURL_AT_LEAST_VERSION) && CURL_AT_LEAST_VERSION(7, 85, 0)
    {
        const char *proto_str = is_https ? "https" : "http";
        CURLcode p1 = curl_easy_setopt(curl, CURLOPT_PROTOCOLS_STR, proto_str);
        CURLcode p2 = curl_easy_setopt(curl, CURLOPT_REDIR_PROTOCOLS_STR, proto_str);
        if (p1 == CURLE_OK && p2 == CURLE_OK) {
            proto_ok = true;
        }
    }
#  else
    {
        long proto_mask = is_https ? (long)CURLPROTO_HTTPS : (long)CURLPROTO_HTTP;
        if (curl_easy_setopt(curl, CURLOPT_PROTOCOLS, proto_mask) == CURLE_OK &&
            curl_easy_setopt(curl, CURLOPT_REDIR_PROTOCOLS, proto_mask) == CURLE_OK) {
            proto_ok = true;
        }
    }
#  endif
    bool opts_ok = proto_ok
        && (curl_easy_setopt(curl, CURLOPT_URL, url) == CURLE_OK)
        && (curl_easy_setopt(curl, CURLOPT_HTTPHEADER, headers) == CURLE_OK)
        && (curl_easy_setopt(curl, CURLOPT_FOLLOWLOCATION, 0L) == CURLE_OK)
        && (curl_easy_setopt(curl, CURLOPT_MAXFILESIZE_LARGE, (curl_off_t)KNG_HTTP_MAX_RESP_BYTES) == CURLE_OK)
        && (curl_easy_setopt(curl, CURLOPT_WRITEFUNCTION, curl_write_cb) == CURLE_OK)
        && (curl_easy_setopt(curl, CURLOPT_WRITEDATA, out_resp) == CURLE_OK)
        && (curl_easy_setopt(curl, CURLOPT_NOSIGNAL, 1L) == CURLE_OK)
        && (curl_easy_setopt(curl, CURLOPT_CONNECTTIMEOUT, connect_timeout_sec) == CURLE_OK)
        && (curl_easy_setopt(curl, CURLOPT_TIMEOUT, total_timeout_sec) == CURLE_OK)
        && (curl_easy_setopt(curl, CURLOPT_USERAGENT, "btcroo-native/" KNG_NATIVE_CLIENT_VERSION) == CURLE_OK);
    if (opts_ok && is_https) {
        opts_ok = (curl_easy_setopt(curl, CURLOPT_SSL_VERIFYPEER, 1L) == CURLE_OK)
               && (curl_easy_setopt(curl, CURLOPT_SSL_VERIFYHOST, 2L) == CURLE_OK)
               && (curl_easy_setopt(curl, CURLOPT_SSLVERSION, (long)CURL_SSLVERSION_TLSv1_2) == CURLE_OK);
    }
    if (opts_ok && strcmp(method, "POST") == 0) {
        opts_ok = (curl_easy_setopt(curl, CURLOPT_POST, 1L) == CURLE_OK)
               && (curl_easy_setopt(curl, CURLOPT_POSTFIELDS, json_body ? json_body : "{}") == CURLE_OK);
    }
    if (!opts_ok) {
        if (resolve_list) curl_slist_free_all(resolve_list);
        curl_slist_free_all(headers);
        curl_easy_cleanup(curl);
        return false;
    }

    CURLcode res = curl_easy_perform(curl);
    if (res == CURLE_OK) {
        curl_easy_getinfo(curl, CURLINFO_RESPONSE_CODE, out_http_status);
    } else {
        free(out_resp->data);
        memset(out_resp, 0, sizeof(*out_resp));
    }
    if (resolve_list) curl_slist_free_all(resolve_list);
    curl_slist_free_all(headers);
    curl_easy_cleanup(curl);
    return res == CURLE_OK;

#elif defined(_WIN32)
    /* WinHTTP native HTTPS client (zero external DLL dependencies on Windows) */
    wchar_t w_url[512], w_host[256], w_path[512], w_method[16];
    if (MultiByteToWideChar(CP_UTF8, 0, url, -1, w_url, 512) <= 0 ||
        MultiByteToWideChar(CP_UTF8, 0, method, -1, w_method, 16) <= 0) {
        return false;
    }

    URL_COMPONENTS uc;
    memset(&uc, 0, sizeof(uc));
    uc.dwStructSize     = sizeof(uc);
    uc.lpszHostName     = w_host;
    uc.dwHostNameLength = 256;
    uc.lpszUrlPath      = w_path;
    uc.dwUrlPathLength  = 512;
    if (!WinHttpCrackUrl(w_url, 0, 0, &uc)) {
        return false;
    }
    if (uc.nScheme != (is_https ? INTERNET_SCHEME_HTTPS : INTERNET_SCHEME_HTTP) ||
        uc.dwHostNameLength == 0 || uc.dwHostNameLength >= 256 ||
        uc.dwUserNameLength != 0 || uc.dwPasswordLength != 0 || uc.dwExtraInfoLength != 0) {
        return false;
    }
    if (uc.dwUrlPathLength == 0) {
        w_path[0] = L'/';
        w_path[1] = L'\0';
    }
    (void)host_buf;
    (void)path_buf;
    (void)port;

    wchar_t w_ua[64];
    if (MultiByteToWideChar(CP_UTF8, 0, "btcroo-native/" KNG_NATIVE_CLIENT_VERSION, -1, w_ua, 64) <= 0) {
        return false;
    }
#  ifndef WINHTTP_ACCESS_TYPE_AUTOMATIC_PROXY
#    define WINHTTP_ACCESS_TYPE_AUTOMATIC_PROXY 4
#  endif
    HINTERNET hSession = WinHttpOpen(w_ua,
                                     WINHTTP_ACCESS_TYPE_AUTOMATIC_PROXY,
                                     WINHTTP_NO_PROXY_NAME, WINHTTP_NO_PROXY_BYPASS, 0);
    if (!hSession) {
        hSession = WinHttpOpen(w_ua,
                               WINHTTP_ACCESS_TYPE_DEFAULT_PROXY,
                               WINHTTP_NO_PROXY_NAME, WINHTTP_NO_PROXY_BYPASS, 0);
    }
    if (!hSession) return false;
    int resolve_ms = (total_timeout_sec <= 3L) ? 1000 : (int)(connect_timeout_sec * 1000L);
    int connect_ms = (total_timeout_sec <= 3L) ? 1000 : (int)(connect_timeout_sec * 1000L);
    int send_ms    = (total_timeout_sec <= 3L) ? 1000 : (int)(connect_timeout_sec * 1000L);
    int recv_ms    = (total_timeout_sec <= 3L) ? 1500 : (int)(total_timeout_sec * 1000L);
    if (!WinHttpSetTimeouts(hSession, resolve_ms, connect_ms, send_ms, recv_ms)) {
        WinHttpCloseHandle(hSession);
        return false;
    }
#  ifndef WINHTTP_FLAG_SECURE_PROTOCOL_TLS1_2
#    define WINHTTP_FLAG_SECURE_PROTOCOL_TLS1_2 0x00000800
#  endif
#  ifndef WINHTTP_FLAG_SECURE_PROTOCOL_TLS1_3
#    define WINHTTP_FLAG_SECURE_PROTOCOL_TLS1_3 0x00002000
#  endif
    if (is_https) {
        DWORD secure_protos = WINHTTP_FLAG_SECURE_PROTOCOL_TLS1_2 | WINHTTP_FLAG_SECURE_PROTOCOL_TLS1_3;
        if (!WinHttpSetOption(hSession, WINHTTP_OPTION_SECURE_PROTOCOLS,
                              &secure_protos, sizeof(secure_protos))) {
            DWORD tls12_only = WINHTTP_FLAG_SECURE_PROTOCOL_TLS1_2;
            if (!WinHttpSetOption(hSession, WINHTTP_OPTION_SECURE_PROTOCOLS,
                                  &tls12_only, sizeof(tls12_only))) {
                WinHttpCloseHandle(hSession);
                return false;
            }
        }
    }
    HINTERNET hConnect = WinHttpConnect(hSession, w_host, uc.nPort, 0);
    if (!hConnect) {
        WinHttpCloseHandle(hSession);
        return false;
    }

    DWORD flags = is_https ? WINHTTP_FLAG_SECURE : 0;
    HINTERNET hRequest = WinHttpOpenRequest(hConnect, w_method, w_path, NULL,
                                            WINHTTP_NO_REFERER, WINHTTP_DEFAULT_ACCEPT_TYPES, flags);
    if (!hRequest) {
        WinHttpCloseHandle(hConnect);
        WinHttpCloseHandle(hSession);
        return false;
    }

    DWORD disable_redir = WINHTTP_DISABLE_REDIRECTS;
    if (!WinHttpSetOption(hRequest, WINHTTP_OPTION_DISABLE_FEATURE,
                          &disable_redir, sizeof(disable_redir))) {
        WinHttpCloseHandle(hRequest);
        WinHttpCloseHandle(hConnect);
        WinHttpCloseHandle(hSession);
        return false;
    }
#  ifdef WINHTTP_OPTION_REDIRECT_POLICY_NEVER
    {
        DWORD redir_policy = WINHTTP_OPTION_REDIRECT_POLICY_NEVER;
        (void)WinHttpSetOption(hRequest, WINHTTP_OPTION_REDIRECT_POLICY,
                               &redir_policy, sizeof(redir_policy));
    }
#  endif
#  ifdef WINHTTP_ENABLE_SSL_REVOCATION
    if (is_https) {
        DWORD enable_revocation = WINHTTP_ENABLE_SSL_REVOCATION;
        if (!WinHttpSetOption(hRequest, WINHTTP_OPTION_ENABLE_FEATURE,
                              &enable_revocation, sizeof(enable_revocation))) {
            WinHttpCloseHandle(hRequest);
            WinHttpCloseHandle(hConnect);
            WinHttpCloseHandle(hSession);
            return false;
        }
    }
#  endif

    const wchar_t *hdrs = L"Content-Type: application/json\r\nAccept: application/json\r\n";
    size_t raw_body_len = (json_body && strcmp(method, "POST") == 0) ? strlen(json_body) : 0u;
    if (raw_body_len > 0x7FFFFFFFu) {
        WinHttpCloseHandle(hRequest);
        WinHttpCloseHandle(hConnect);
        WinHttpCloseHandle(hSession);
        return false;
    }
    DWORD body_len = (DWORD)raw_body_len;
    BOOL ok = WinHttpSendRequest(hRequest, hdrs, (DWORD)-1L,
                                 body_len ? (LPVOID)json_body : WINHTTP_NO_REQUEST_DATA,
                                 body_len, body_len, 0);
    if (ok) ok = WinHttpReceiveResponse(hRequest, NULL);
    if (ok) {
        DWORD status = 0, status_sz = sizeof(status);
        if (!WinHttpQueryHeaders(hRequest, WINHTTP_QUERY_STATUS_CODE | WINHTTP_QUERY_FLAG_NUMBER,
                                 WINHTTP_HEADER_NAME_BY_INDEX, &status, &status_sz,
                                 WINHTTP_NO_HEADER_INDEX)) {
            ok = FALSE;
        } else {
            *out_http_status = (long)status;
            for (;;) {
                DWORD avail = 0;
                if (!WinHttpQueryDataAvailable(hRequest, &avail)) {
                    ok = FALSE;
                    break;
                }
                if (avail == 0) break;
                if (avail > KNG_HTTP_MAX_RESP_BYTES ||
                    out_resp->len > KNG_HTTP_MAX_RESP_BYTES - (size_t)avail) {
                    ok = FALSE;
                    break;
                }
                char *chunk = (char *)malloc(avail);
                if (!chunk) { ok = FALSE; break; }
                DWORD read = 0;
                if (!WinHttpReadData(hRequest, chunk, avail, &read)) {
                    free(chunk);
                    ok = FALSE;
                    break;
                }
                if (read == 0) {
                    free(chunk);
                    break;
                }
                if (!buf_append(out_resp, chunk, (size_t)read)) {
                    free(chunk);
                    ok = FALSE;
                    break;
                }
                free(chunk);
            }
        }
    }

    if (!ok) {
        free(out_resp->data);
        memset(out_resp, 0, sizeof(*out_resp));
    }
    WinHttpCloseHandle(hRequest);
    WinHttpCloseHandle(hConnect);
    WinHttpCloseHandle(hSession);
    return ok != FALSE;
#else
    if (!load_dlcurl()) {
        fprintf(stderr, "[pool] Could not load system libcurl; use --dry-run or install libcurl.\n");
        return false;
    }
    kng_curl_t *curl = g_dlcurl.easy_init();
    if (!curl) return false;
    kng_curl_slist_t *headers = NULL;
    kng_curl_slist_t *h1 = g_dlcurl.slist_append(headers, "Content-Type: application/json");
    if (!h1) {
        g_dlcurl.easy_cleanup(curl);
        return false;
    }
    headers = h1;
    kng_curl_slist_t *h2 = g_dlcurl.slist_append(headers, "Accept: application/json");
    if (!h2) {
        g_dlcurl.slist_free_all(headers);
        g_dlcurl.easy_cleanup(curl);
        return false;
    }
    headers = h2;
    kng_curl_slist_t *resolve_list = NULL;
    const char *env_resolve = getenv("KNG_CURL_RESOLVE");
    if (env_resolve && env_resolve[0]) {
        resolve_list = g_dlcurl.slist_append(resolve_list, env_resolve);
        if (!resolve_list || g_dlcurl.easy_setopt(curl, 10203 /* CURLOPT_RESOLVE */, resolve_list) != 0) {
            if (resolve_list) g_dlcurl.slist_free_all(resolve_list);
            g_dlcurl.slist_free_all(headers);
            g_dlcurl.easy_cleanup(curl);
            return false;
        }
    }

    const char *proto_str = is_https ? "https" : "http";
    bool proto_ok = (g_dlcurl.easy_setopt(curl, 10318 /* CURLOPT_PROTOCOLS_STR */, proto_str) == 0 &&
                     g_dlcurl.easy_setopt(curl, 10319 /* CURLOPT_REDIR_PROTOCOLS_STR */, proto_str) == 0);
    if (!proto_ok) {
        long proto_mask = is_https ? 2L /* CURLPROTO_HTTPS */ : 1L /* CURLPROTO_HTTP */;
        proto_ok = (g_dlcurl.easy_setopt(curl, 181 /* CURLOPT_PROTOCOLS */, proto_mask) == 0 &&
                    g_dlcurl.easy_setopt(curl, 182 /* CURLOPT_REDIR_PROTOCOLS */, proto_mask) == 0);
    }
    bool opts_ok = proto_ok
        && (g_dlcurl.easy_setopt(curl, 10002 /* CURLOPT_URL */, url) == 0)
        && (g_dlcurl.easy_setopt(curl, 10023 /* CURLOPT_HTTPHEADER */, headers) == 0)
        && (g_dlcurl.easy_setopt(curl, 52    /* CURLOPT_FOLLOWLOCATION */, 0L) == 0)
        && (g_dlcurl.easy_setopt(curl, 30117 /* CURLOPT_MAXFILESIZE_LARGE */, (int64_t)KNG_HTTP_MAX_RESP_BYTES) == 0)
        && (g_dlcurl.easy_setopt(curl, 20011 /* CURLOPT_WRITEFUNCTION */, curl_write_cb) == 0)
        && (g_dlcurl.easy_setopt(curl, 10001 /* CURLOPT_WRITEDATA */, out_resp) == 0)
        && (g_dlcurl.easy_setopt(curl, 99    /* CURLOPT_NOSIGNAL */, 1L) == 0)
        && (g_dlcurl.easy_setopt(curl, 78    /* CURLOPT_CONNECTTIMEOUT */, connect_timeout_sec) == 0)
        && (g_dlcurl.easy_setopt(curl, 13    /* CURLOPT_TIMEOUT */, total_timeout_sec) == 0)
        && (g_dlcurl.easy_setopt(curl, 10018 /* CURLOPT_USERAGENT */, "btcroo-native/" KNG_NATIVE_CLIENT_VERSION) == 0);
    if (opts_ok && is_https) {
        opts_ok = (g_dlcurl.easy_setopt(curl, 64 /* CURLOPT_SSL_VERIFYPEER */, 1L) == 0)
               && (g_dlcurl.easy_setopt(curl, 81 /* CURLOPT_SSL_VERIFYHOST */, 2L) == 0)
               && (g_dlcurl.easy_setopt(curl, 32 /* CURLOPT_SSLVERSION */, 6L /* CURL_SSLVERSION_TLSv1_2 */) == 0);
    }
    if (opts_ok && strcmp(method, "POST") == 0) {
        opts_ok = (g_dlcurl.easy_setopt(curl, 47    /* CURLOPT_POST */, 1L) == 0)
               && (g_dlcurl.easy_setopt(curl, 10015 /* CURLOPT_POSTFIELDS */, json_body ? json_body : "{}") == 0);
    }
    if (!opts_ok) {
        if (resolve_list) g_dlcurl.slist_free_all(resolve_list);
        g_dlcurl.slist_free_all(headers);
        g_dlcurl.easy_cleanup(curl);
        return false;
    }
    int res = g_dlcurl.easy_perform(curl);
    if (res == 0) {
        g_dlcurl.easy_getinfo(curl, 0x200002 /* CURLINFO_RESPONSE_CODE */, out_http_status);
    } else {
        free(out_resp->data);
        memset(out_resp, 0, sizeof(*out_resp));
    }
    if (resolve_list) g_dlcurl.slist_free_all(resolve_list);
    g_dlcurl.slist_free_all(headers);
    g_dlcurl.easy_cleanup(curl);
    return res == 0;
#endif
}

static bool http_request(
    const char *method,
    const char *url,
    const char *json_body,
    long *out_http_status,
    kng_buf_t *out_resp
) {
    return http_request_opts(method, url, json_body, false, 5L, 10L, out_http_status, out_resp);
}

/* ==================== Strict RFC 8259 JSON Scanner & Helpers ==================== */

static const char *json_skip_ws(const char *p, const char *end) {
    while (p < end && (*p == ' ' || *p == '\t' || *p == '\r' || *p == '\n')) p++;
    return p;
}

static bool json_parse_string(const char **pp, const char *end, char *out, size_t out_cap) {
    const char *p = *pp;
    if (p >= end || *p != '"') return false;
    p++;
    size_t len = 0u;
    bool escaped = false;
    while (p < end) {
        unsigned char c = (unsigned char)*p;
        if (c < 0x20u) return false; /* Reject unescaped control chars incl. CR/LF/TAB */
        if (escaped) {
            char decoded = 0;
            if (c == '"' || c == '\\' || c == '/') decoded = (char)c;
            else if (c == 'b') decoded = '\b';
            else if (c == 'f') decoded = '\f';
            else if (c == 'n') decoded = '\n';
            else if (c == 'r') decoded = '\r';
            else if (c == 't') decoded = '\t';
            else if (c == 'u') {
                if ((size_t)(end - p) < 5u) return false;
                uint32_t cp = 0u;
                for (int k = 1; k <= 4; ++k) {
                    unsigned char h = (unsigned char)p[k];
                    uint32_t nib;
                    if (h >= '0' && h <= '9') nib = (uint32_t)(h - '0');
                    else if (h >= 'a' && h <= 'f') nib = (uint32_t)(h - 'a' + 10);
                    else if (h >= 'A' && h <= 'F') nib = (uint32_t)(h - 'A' + 10);
                    else return false;
                    cp = (cp << 4) | nib;
                }
                p += 4;
                if (cp < 0x20u || cp >= 0x7Fu) {
                    decoded = '?'; /* Non-ASCII / control escape marker for safe rejection by token checks */
                } else {
                    decoded = (char)cp;
                }
            } else {
                return false;
            }
            if (out) {
                if (len + 1u >= out_cap) return false;
                out[len++] = decoded;
            }
            escaped = false;
            p++;
            continue;
        }
        if (c == '\\') {
            escaped = true;
            p++;
            continue;
        }
        if (c == '"') {
            if (out && out_cap > 0u) out[len] = '\0';
            *pp = p + 1;
            return true;
        }
        if (out) {
            if (len + 1u >= out_cap) return false;
            out[len++] = (char)c;
        }
        p++;
    }
    return false;
}

static bool json_skip_value(const char **pp, const char *end, int depth) {
    if (depth > 32) return false;
    const char *p = json_skip_ws(*pp, end);
    if (p >= end) return false;
    char ch = *p;
    if (ch == '"') {
        if (!json_parse_string(&p, end, NULL, 0u)) return false;
        *pp = p;
        return true;
    }
    if (ch == '{' || ch == '[') {
        char close_ch = (ch == '{') ? '}' : ']';
        p = json_skip_ws(p + 1, end);
        if (p < end && *p == close_ch) {
            *pp = p + 1;
            return true;
        }
        for (;;) {
            if (ch == '{') {
                p = json_skip_ws(p, end);
                if (!json_parse_string(&p, end, NULL, 0u)) return false;
                p = json_skip_ws(p, end);
                if (p >= end || *p != ':') return false;
                p++;
            }
            if (!json_skip_value(&p, end, depth + 1)) return false;
            p = json_skip_ws(p, end);
            if (p >= end) return false;
            if (*p == close_ch) {
                *pp = p + 1;
                return true;
            }
            if (*p != ',') return false;
            p++;
        }
    }
    if ((size_t)(end - p) >= 4u && strncmp(p, "true", 4u) == 0) {
        *pp = p + 4;
        return true;
    }
    if ((size_t)(end - p) >= 5u && strncmp(p, "false", 5u) == 0) {
        *pp = p + 5;
        return true;
    }
    if ((size_t)(end - p) >= 4u && strncmp(p, "null", 4u) == 0) {
        *pp = p + 4;
        return true;
    }
    /* JSON number */
    const char *start = p;
    if (*p == '-') p++;
    if (p >= end || !isdigit((unsigned char)*p)) return false;
    while (p < end && isdigit((unsigned char)*p)) p++;
    if (p < end && *p == '.') {
        p++;
        if (p >= end || !isdigit((unsigned char)*p)) return false;
        while (p < end && isdigit((unsigned char)*p)) p++;
    }
    if (p < end && (*p == 'e' || *p == 'E')) {
        p++;
        if (p < end && (*p == '+' || *p == '-')) p++;
        if (p >= end || !isdigit((unsigned char)*p)) return false;
        while (p < end && isdigit((unsigned char)*p)) p++;
    }
    if (p == start) return false;
    *pp = p;
    return true;
}

static bool json_obj_find_field(
    const char *obj_start,
    const char *obj_end,
    const char *target_key,
    const char **out_val_start,
    const char **out_val_end
) {
    if (!obj_start || !obj_end || obj_start >= obj_end || !target_key) return false;
    const char *p = json_skip_ws(obj_start, obj_end);
    if (p >= obj_end || *p != '{') return false;
    p = json_skip_ws(p + 1, obj_end);
    if (p < obj_end && *p == '}') return false;

    while (p < obj_end) {
        char key_buf[128];
        const char *kp = p;
        bool key_fits = json_parse_string(&kp, obj_end, key_buf, sizeof(key_buf));
        if (!key_fits) {
            /* Key may simply exceed 127 chars; validate string syntax and skip */
            kp = p;
            if (!json_parse_string(&kp, obj_end, NULL, 0u)) return false;
            key_buf[0] = '\0';
        }
        p = json_skip_ws(kp, obj_end);
        if (p >= obj_end || *p != ':') return false;
        p = json_skip_ws(p + 1, obj_end);
        const char *val_start = p;
        if (!json_skip_value(&p, obj_end, 1)) return false;
        const char *val_end = p;
        if (key_fits && strcmp(key_buf, target_key) == 0) {
            *out_val_start = val_start;
            *out_val_end   = val_end;
            return true;
        }
        p = json_skip_ws(p, obj_end);
        if (p >= obj_end) return false;
        if (*p == '}') return false;
        if (*p != ',') return false;
        p = json_skip_ws(p + 1, obj_end);
    }
    return false;
}

static bool json_obj_extract_string(
    const char *obj_start,
    const char *obj_end,
    const char *key,
    char *out,
    size_t out_cap
) {
    const char *vs = NULL, *ve = NULL;
    if (!json_obj_find_field(obj_start, obj_end, key, &vs, &ve)) return false;
    return json_parse_string(&vs, ve, out, out_cap) && json_skip_ws(vs, ve) == ve;
}

static bool json_obj_extract_i64(
    const char *obj_start,
    const char *obj_end,
    const char *key,
    int64_t *out
) {
    const char *vs = NULL, *ve = NULL;
    if (!json_obj_find_field(obj_start, obj_end, key, &vs, &ve)) return false;
    size_t n = (size_t)(ve - vs);
    if (n == 0u || n >= 32u) return false;
    char buf[32];
    memcpy(buf, vs, n);
    buf[n] = '\0';
    if (buf[0] != '-' && !isdigit((unsigned char)buf[0])) return false;
    for (size_t i = 1; i < n; ++i) {
        if (!isdigit((unsigned char)buf[i])) return false;
    }
    char *endp = NULL;
    errno = 0;
    long long v = strtoll(buf, &endp, 10);
    if (errno != 0 || !endp || *endp != '\0') return false;
    *out = (int64_t)v;
    return true;
}

static bool json_obj_extract_u64(
    const char *obj_start,
    const char *obj_end,
    const char *key,
    uint64_t *out
) {
    const char *vs = NULL, *ve = NULL;
    if (!json_obj_find_field(obj_start, obj_end, key, &vs, &ve)) return false;
    size_t n = (size_t)(ve - vs);
    if (n == 0u || n >= 32u) return false;
    char buf[32];
    memcpy(buf, vs, n);
    buf[n] = '\0';
    for (size_t i = 0; i < n; ++i) {
        if (!isdigit((unsigned char)buf[i])) return false;
    }
    char *endp = NULL;
    errno = 0;
    unsigned long long v = strtoull(buf, &endp, 10);
    if (errno != 0 || !endp || *endp != '\0') return false;
    *out = (uint64_t)v;
    return true;
}

static bool json_obj_extract_bool(
    const char *obj_start,
    const char *obj_end,
    const char *key,
    bool *out
) {
    const char *vs = NULL, *ve = NULL;
    if (!json_obj_find_field(obj_start, obj_end, key, &vs, &ve)) return false;
    size_t n = (size_t)(ve - vs);
    if (n == 4u && strncmp(vs, "true", 4u) == 0)  { *out = true;  return true; }
    if (n == 5u && strncmp(vs, "false", 5u) == 0) { *out = false; return true; }
    return false;
}

static bool json_extract_u64(const char *json, const char *key, uint64_t *out) {
    if (!json || !key || !out) return false;
    return json_obj_extract_u64(json, json + strlen(json), key, out);
}

static bool json_extract_bool(const char *json, const char *key, bool *out) {
    if (!json || !key || !out) return false;
    return json_obj_extract_bool(json, json + strlen(json), key, out);
}

/* ==================== Token, Hex, & Canonical DP Hashing ==================== */

static bool is_valid_token_str(const char *s, size_t max_len) {
    if (!s || !s[0]) return false;
    size_t len = strlen(s);
    if (len == 0u || len >= max_len) return false;
    for (size_t i = 0; i < len; ++i) {
        unsigned char c = (unsigned char)s[i];
        bool ok = (c >= 'A' && c <= 'Z')
               || (c >= 'a' && c <= 'z')
               || (c >= '0' && c <= '9')
               || c == '.' || c == '_' || c == ':' || c == '-';
        if (!ok) return false;
    }
    return true;
}

static bool is_lower_hex_exact(const char *s, size_t expected_len) {
    if (!s || strlen(s) != expected_len) return false;
    for (size_t i = 0; i < expected_len; ++i) {
        char c = s[i];
        if (!((c >= '0' && c <= '9') || (c >= 'a' && c <= 'f'))) return false;
    }
    return true;
}

static void canonicalize_dp_fields(
    const kng_dp_record_t *dp,
    char out_x_hex[65],
    int32_t *out_species,
    char out_s_hex[64],
    char out_dp_hash[65]
) {
    kng_fe_to_hex(out_x_hex, &dp->x);
    int32_t sp = dp->a_cur;
    kng_s192_t s = dp->s;
    bool s_zero = kng_s192_is_zero(&s);
    bool s_neg  = !s_zero && kng_s192_is_neg(&s);
    /* Quotient EC negation: (species < 0 || (species == 0 && s < 0)) -> (-species, -s) */
    if (sp < 0 || (sp == 0 && s_neg)) {
        sp = -sp;
        if (!s_zero) kng_s192_neg(&s, &s);
    }
    *out_species = sp;
    kng_s192_to_signed_hex(out_s_hex, &s);
    /* Guarantee "-0" -> "0" */
    if (strcmp(out_s_hex, "-0") == 0) {
        out_s_hex[0] = '0';
        out_s_hex[1] = '\0';
    }
    char preimage[160];
    int n = snprintf(preimage, sizeof(preimage), "%s:%d:%s", out_x_hex, (int)sp, out_s_hex);
    if (n > 0 && (size_t)n < sizeof(preimage)) {
        ed_sha256_hex(out_dp_hash, (const uint8_t *)preimage, (size_t)n);
    } else {
        memset(out_dp_hash, '0', 64u);
        out_dp_hash[64] = '\0';
    }
}

/* ==================== Safe Receipt File Open & Ed25519 Verification ==================== */

static FILE *open_receipts_append_safe(const char *path) {
    if (!path || !path[0]) return NULL;
#if defined(_WIN32)
    DWORD attrs = GetFileAttributesA(path);
    if (attrs != INVALID_FILE_ATTRIBUTES && (attrs & FILE_ATTRIBUTE_REPARSE_POINT) != 0u) {
        return NULL;
    }
    HANDLE hFile = CreateFileA(path, FILE_APPEND_DATA, FILE_SHARE_READ, NULL,
                               OPEN_ALWAYS, FILE_ATTRIBUTE_NORMAL | FILE_FLAG_OPEN_REPARSE_POINT, NULL);
    if (hFile == INVALID_HANDLE_VALUE) return NULL;
    BY_HANDLE_FILE_INFORMATION info;
    if (!GetFileInformationByHandle(hFile, &info) ||
        (info.dwFileAttributes & FILE_ATTRIBUTE_REPARSE_POINT) != 0u ||
        (info.dwFileAttributes & FILE_ATTRIBUTE_DIRECTORY) != 0u) {
        CloseHandle(hFile);
        return NULL;
    }
    int fd = _open_osfhandle((intptr_t)hFile, _O_WRONLY | _O_APPEND | _O_BINARY);
    if (fd < 0) { CloseHandle(hFile); return NULL; }
    FILE *fp = _fdopen(fd, "ab");
    if (!fp) { _close(fd); return NULL; }
    return fp;
#else
    int fd = open(path, O_WRONLY | O_CREAT | O_APPEND | O_NOFOLLOW, 0600);
    if (fd < 0) return NULL;
    struct stat st;
    if (fstat(fd, &st) != 0 || !S_ISREG(st.st_mode)) {
        close(fd);
        return NULL;
    }
    FILE *fp = fdopen(fd, "ab");
    if (!fp) {
        close(fd);
        return NULL;
    }
    return fp;
#endif
}

typedef struct {
    char    dp_hash[65];
    char    owner_hash[65];
    char    x_prefix[17];
    char    epoch[64];
    int64_t issued_at;
    char    sig_b64[128];
    char    key_id[64];
} kng_verified_receipt_t;

static bool verify_receipt_object(
    const char *obj_start,
    const char *obj_end,
    const char *expected_epoch,
    const char *expected_owner_hash,
    const uint8_t pinned_pk[32],
    kng_verified_receipt_t *out_rec
) {
    memset(out_rec, 0, sizeof(*out_rec));
    if (!json_obj_extract_string(obj_start, obj_end, "dpHash", out_rec->dp_hash, sizeof(out_rec->dp_hash)) ||
        !json_obj_extract_string(obj_start, obj_end, "ownerHash", out_rec->owner_hash, sizeof(out_rec->owner_hash)) ||
        !json_obj_extract_string(obj_start, obj_end, "xPrefix", out_rec->x_prefix, sizeof(out_rec->x_prefix)) ||
        !json_obj_extract_string(obj_start, obj_end, "epoch", out_rec->epoch, sizeof(out_rec->epoch)) ||
        !json_obj_extract_i64(obj_start, obj_end, "issuedAt", &out_rec->issued_at) ||
        !json_obj_extract_string(obj_start, obj_end, "signatureB64", out_rec->sig_b64, sizeof(out_rec->sig_b64)) ||
        !json_obj_extract_string(obj_start, obj_end, "keyId", out_rec->key_id, sizeof(out_rec->key_id))) {
        return false;
    }
    if (!is_lower_hex_exact(out_rec->dp_hash, 64u) ||
        !is_lower_hex_exact(out_rec->owner_hash, 64u) ||
        !is_lower_hex_exact(out_rec->x_prefix, 16u)) {
        return false;
    }
    if (!is_valid_token_str(out_rec->epoch, sizeof(out_rec->epoch)) ||
        !is_valid_token_str(out_rec->key_id, sizeof(out_rec->key_id))) {
        return false;
    }
    if (strcmp(out_rec->key_id, KNG_RECEIPT_KEY_ID) != 0) return false;
    if (expected_epoch && strcmp(out_rec->epoch, expected_epoch) != 0) return false;
    if (expected_owner_hash && strcmp(out_rec->owner_hash, expected_owner_hash) != 0) return false;
    if (out_rec->issued_at < 0LL || out_rec->issued_at > 8640000000000000LL) return false;

    uint8_t sig_bytes[64];
    size_t sig_len = 0u;
    if (!ed_b64_decode(out_rec->sig_b64, strlen(out_rec->sig_b64),
                       sig_bytes, sizeof(sig_bytes), &sig_len) ||
        sig_len != 64u) {
        return false;
    }

    char msg[256];
    int mlen = snprintf(msg, sizeof(msg), "v3|%s|%s|%s|%lld",
                        out_rec->epoch, out_rec->dp_hash, out_rec->owner_hash,
                        (long long)out_rec->issued_at);
    if (mlen <= 0 || (size_t)mlen >= sizeof(msg)) return false;

    return ed_verify_sig(sig_bytes, (const uint8_t *)msg, (size_t)mlen, pinned_pk);
}

static size_t verify_and_persist_receipts(
    const char *path,
    const char *resp_json,
    const char *expected_epoch,
    const char *expected_owner,
    const kng_dp_record_t *submitted_dps,
    size_t submitted_count,
    bool require_submitted_match,
    uint64_t *out_confirmed_mask
) {
    if (out_confirmed_mask) *out_confirmed_mask = 0ULL;
    if (!resp_json || !resp_json[0]) return 0u;
    if (require_submitted_match && (!submitted_dps || submitted_count == 0u)) return 0u;

    uint8_t pinned_pk[32];
    size_t pk_len = 0u;
    if (!ed_b64_decode(KNG_RECEIPT_PUBKEY_B64, strlen(KNG_RECEIPT_PUBKEY_B64),
                       pinned_pk, sizeof(pinned_pk), &pk_len) ||
        pk_len != 32u) {
        return 0u;
    }

    char owner_hash_buf[65];
    const char *owner_hash_ptr = NULL;
    if (expected_owner && expected_owner[0]) {
        ed_sha256_hex(owner_hash_buf, (const uint8_t *)expected_owner, strlen(expected_owner));
        owner_hash_ptr = owner_hash_buf;
    }

    char dp_hashes[KNG_API_MAX_DPS_PER_REQ][65];
    char dp_x_hex[KNG_API_MAX_DPS_PER_REQ][65];
    size_t n_sub = (submitted_dps && submitted_count > 0u)
        ? ((submitted_count > KNG_API_MAX_DPS_PER_REQ) ? KNG_API_MAX_DPS_PER_REQ : submitted_count)
        : 0u;
    for (size_t i = 0; i < n_sub; ++i) {
        int32_t canon_sp = 0;
        char canon_s[64];
        canonicalize_dp_fields(&submitted_dps[i], dp_x_hex[i], &canon_sp, canon_s, dp_hashes[i]);
    }

    const char *json_end = resp_json + strlen(resp_json);
    const char *arr_start = NULL, *arr_end = NULL;
    if (!json_obj_find_field(resp_json, json_end, "receipts", &arr_start, &arr_end)) {
        return 0u;
    }
    const char *p = json_skip_ws(arr_start, arr_end);
    if (p >= arr_end || *p != '[') return 0u;
    p = json_skip_ws(p + 1, arr_end);
    if (p < arr_end && *p == ']') return 0u;

    FILE *fp = NULL;
    bool open_failed_logged = false;
    bool write_failed       = false;
    size_t verified_count = 0u;
    uint64_t confirmed_mask = 0ULL;

    while (p < arr_end) {
        const char *obj_start = json_skip_ws(p, arr_end);
        if (obj_start >= arr_end || *obj_start != '{') break;
        const char *obj_end = obj_start;
        if (!json_skip_value(&obj_end, arr_end, 1)) break;

        kng_verified_receipt_t rec;
        if (verify_receipt_object(obj_start, obj_end,
                                  expected_epoch ? expected_epoch : KNG_EPOCH,
                                  owner_hash_ptr, pinned_pk, &rec)) {
            bool matched = !require_submitted_match;
            for (size_t i = 0; i < n_sub; ++i) {
                if (strcmp(rec.dp_hash, dp_hashes[i]) == 0 &&
                    strncmp(rec.x_prefix, dp_x_hex[i], 16u) == 0) {
                    if ((confirmed_mask & (1ULL << i)) == 0ULL) {
                        confirmed_mask |= (1ULL << i);
                        verified_count++;
                    }
                    matched = true;
                    break;
                }
            }
            if (matched && path && path[0]) {
                if (!require_submitted_match) verified_count++;
                if (!fp && !open_failed_logged) {
                    fp = open_receipts_append_safe(path);
                    if (!fp) {
                        open_failed_logged = true;
                        fprintf(stderr,
                                "[pool] WARNING: Failed to open receipts log \"%s\" for append (errno=%d); "
                                "verified Ed25519 receipt(s) could not be saved locally!\n",
                                path, errno);
                    }
                }
                if (fp) {
                    char line[512];
                    int ln = snprintf(
                        line, sizeof(line),
                        "{\"dpHash\":\"%s\",\"ownerHash\":\"%s\",\"xPrefix\":\"%s\","
                        "\"epoch\":\"%s\",\"issuedAt\":%lld,\"signatureB64\":\"%s\",\"keyId\":\"%s\"}\n",
                        rec.dp_hash, rec.owner_hash, rec.x_prefix, rec.epoch,
                        (long long)rec.issued_at, rec.sig_b64, rec.key_id);
                    if (ln > 0 && (size_t)ln < sizeof(line)) {
                        if (fwrite(line, 1u, (size_t)ln, fp) != (size_t)ln) {
                            write_failed = true;
                        }
                    } else {
                        write_failed = true;
                    }
                }
            }
        }

        p = json_skip_ws(obj_end, arr_end);
        if (p >= arr_end || *p == ']') break;
        if (*p != ',') break;
        p++;
    }

    if (fp) {
        if (fflush(fp) != 0) write_failed = true;
        if (fclose(fp) != 0) write_failed = true;
        if (write_failed) {
            fprintf(stderr,
                    "[pool] WARNING: Failed to write/flush verified Ed25519 receipt(s) to \"%s\" (errno=%d)!\n",
                    path, errno);
        }
    }
    if (out_confirmed_mask) *out_confirmed_mask = confirmed_mask;
    return verified_count;
}

/* ==================== Public Pool API & Semver Check ==================== */

typedef struct {
    uint64_t major;
    uint64_t minor;
    uint64_t patch;
    bool     has_prerelease;
    char     prerelease[64];
} kng_semver_t;

static bool parse_semver_part(const char **pp, uint64_t *out) {
    const char *p = *pp;
    if (!isdigit((unsigned char)*p)) return false;
    uint64_t val = 0u;
    while (isdigit((unsigned char)*p)) {
        uint64_t d = (uint64_t)(*p - '0');
        if (val > (UINT64_MAX - d) / 10ULL) return false;
        val = val * 10ULL + d;
        p++;
    }
    *out = val;
    *pp = p;
    return true;
}

static bool parse_semver(const char *s, kng_semver_t *out) {
    if (!s || !s[0] || !out) return false;
    memset(out, 0, sizeof(*out));
    const char *p = s;
    if (*p == 'v' || *p == 'V') p++;
    if (!parse_semver_part(&p, &out->major)) return false;
    if (*p == '.') {
        p++;
        if (!parse_semver_part(&p, &out->minor)) return false;
        if (*p == '.') {
            p++;
            if (!parse_semver_part(&p, &out->patch)) return false;
        }
    }
    if (*p == '-') {
        p++;
        if (*p == '\0' || *p == '+') return false;
        out->has_prerelease = true;
        size_t len = 0u;
        while (*p && *p != '+') {
            unsigned char c = (unsigned char)*p;
            if (!(isalnum(c) || c == '.' || c == '-')) return false;
            if (len + 1u < sizeof(out->prerelease)) out->prerelease[len++] = *p;
            p++;
        }
        out->prerelease[len] = '\0';
    }
    if (*p == '+') {
        p++;
        if (*p == '\0') return false;
        while (*p) {
            unsigned char c = (unsigned char)*p;
            if (!(isalnum(c) || c == '.' || c == '-')) return false;
            p++;
        }
    }
    return *p == '\0';
}

static int compare_prerelease(const char *a, const char *b) {
    const char *pa = a;
    const char *pb = b;
    while (*pa || *pb) {
        if (!*pa) return -1;
        if (!*pb) return 1;
        const char *na = strchr(pa, '.');
        const char *nb = strchr(pb, '.');
        size_t la = na ? (size_t)(na - pa) : strlen(pa);
        size_t lb = nb ? (size_t)(nb - pb) : strlen(pb);

        bool num_a = (la > 0u);
        for (size_t i = 0; i < la && num_a; ++i) {
            if (!isdigit((unsigned char)pa[i])) num_a = false;
        }
        bool num_b = (lb > 0u);
        for (size_t i = 0; i < lb && num_b; ++i) {
            if (!isdigit((unsigned char)pb[i])) num_b = false;
        }

        if (num_a && num_b) {
            /* Strip leading zeros, then compare length and digits */
            const char *sa = pa;
            size_t sla = la;
            while (sla > 1u && *sa == '0') { sa++; sla--; }
            const char *sb = pb;
            size_t slb = lb;
            while (slb > 1u && *sb == '0') { sb++; slb--; }
            if (sla != slb) return (sla < slb) ? -1 : 1;
            int cmp = memcmp(sa, sb, sla);
            if (cmp != 0) return (cmp < 0) ? -1 : 1;
        } else if (num_a != num_b) {
            return num_a ? -1 : 1;
        } else {
            size_t min_l = (la < lb) ? la : lb;
            int cmp = memcmp(pa, pb, min_l);
            if (cmp != 0) return (cmp < 0) ? -1 : 1;
            if (la != lb) return (la < lb) ? -1 : 1;
        }

        pa = na ? (na + 1) : (pa + la);
        pb = nb ? (nb + 1) : (pb + lb);
    }
    return 0;
}

int kng_semver_compare(const char *a, const char *b) {
    kng_semver_t va, vb;
    bool ok_a = parse_semver(a, &va);
    bool ok_b = parse_semver(b, &vb);
    if (!ok_a && !ok_b) return 0;
    if (!ok_a) return -1;
    if (!ok_b) return 1;

    if (va.major != vb.major) return (va.major < vb.major) ? -1 : 1;
    if (va.minor != vb.minor) return (va.minor < vb.minor) ? -1 : 1;
    if (va.patch != vb.patch) return (va.patch < vb.patch) ? -1 : 1;

    if (va.has_prerelease != vb.has_prerelease) {
        return va.has_prerelease ? -1 : 1;
    }
    if (va.has_prerelease) {
        return compare_prerelease(va.prerelease, vb.prerelease);
    }
    return 0;
}

static bool parse_client_version_obj(
    const char *obj_start,
    const char *obj_end,
    kng_client_version_info_t *out
) {
    if (!obj_start || !obj_end || obj_start >= obj_end || !out) return false;
    kng_client_version_info_t info;
    memset(&info, 0, sizeof(info));

    if (!json_obj_extract_string(obj_start, obj_end, "latestVersion",
                                 info.latest_version, sizeof(info.latest_version))) {
        return false;
    }
    kng_semver_t parsed_latest;
    if (!parse_semver(info.latest_version, &parsed_latest)) {
        return false;
    }

    char raw_min[sizeof(info.min_version)];
    memset(raw_min, 0, sizeof(raw_min));
    if (json_obj_extract_string(obj_start, obj_end, "minVersion", raw_min, sizeof(raw_min))) {
        kng_semver_t parsed_min_chk;
        if (parse_semver(raw_min, &parsed_min_chk)) {
            snprintf(info.min_version, sizeof(info.min_version), "%s", raw_min);
        }
    }

    char raw_dl[sizeof(info.download_url)];
    memset(raw_dl, 0, sizeof(raw_dl));
    if (json_obj_extract_string(obj_start, obj_end, "downloadUrl", raw_dl, sizeof(raw_dl))) {
        char san_dl[sizeof(info.download_url)];
        kng_sanitize_log_ascii(san_dl, sizeof(san_dl), raw_dl, sizeof(raw_dl));
        bool dl_https = false;
        if (parse_validate_http_url(san_dl, false, &dl_https, NULL, 0u, NULL, NULL, 0u) && dl_https) {
            snprintf(info.download_url, sizeof(info.download_url), "%s", san_dl);
        }
    }

    const char *ns = NULL, *ne = NULL;
    if (json_obj_find_field(obj_start, obj_end, "releaseNotes", &ns, &ne) && ns < ne && *ns == '"') {
        char notes_tmp[512];
        if (json_parse_string(&ns, ne, notes_tmp, sizeof(notes_tmp))) {
            kng_sanitize_log_ascii(info.release_notes, sizeof(info.release_notes),
                                   notes_tmp, strlen(notes_tmp));
        }
    }

    info.available = true;
    kng_semver_t parsed_cur;
    if (parse_semver(KNG_NATIVE_CLIENT_VERSION, &parsed_cur)) {
        info.update_available = (kng_semver_compare(KNG_NATIVE_CLIENT_VERSION, info.latest_version) < 0);
        if (info.min_version[0] != '\0') {
            info.below_minimum = (kng_semver_compare(KNG_NATIVE_CLIENT_VERSION, info.min_version) < 0);
        }
    }

    *out = info;
    return true;
}

bool kng_pool_parse_client_version_json(const char *json, kng_client_version_info_t *out) {
    if (!json || !json[0] || !out) return false;
    const char *root_start = json;
    const char *root_end   = json + strlen(json);
    if (parse_client_version_obj(root_start, root_end, out)) {
        return true;
    }
    const char *vcs = NULL, *vce = NULL;
    if (json_obj_find_field(root_start, root_end, "nativeClient", &vcs, &vce) && vcs < vce && *vcs == '{') {
        return parse_client_version_obj(vcs, vce, out);
    }
    return false;
}

bool kng_pool_init_with_opts(
    kng_pool_client_t *client,
    const char *pool_url,
    const char *owner,
    const char *engine_name,
    const char *receipts_path,
    bool dry_run,
    bool allow_insecure_http
) {
    if (!client) return false;
    memset(client, 0, sizeof(*client));
    const char *raw_url = (pool_url && pool_url[0]) ? pool_url : KNG_DEFAULT_POOL_URL;
    if (strlen(raw_url) >= sizeof(client->pool_url)) return false;
    snprintf(client->pool_url, sizeof(client->pool_url), "%s", raw_url);
    /* Trim trailing slash */
    size_t ulen = strlen(client->pool_url);
    while (ulen > 1u && client->pool_url[ulen - 1u] == '/') {
        client->pool_url[--ulen] = '\0';
    }

    if (!parse_validate_http_url(client->pool_url, allow_insecure_http,
                                 NULL, NULL, 0u, NULL, NULL, 0u)) {
        memset(client, 0, sizeof(*client));
        return false;
    }

    snprintf(client->owner, sizeof(client->owner), "%s", owner ? owner : KNG_DEMO_BTC_ADDRESS);
    snprintf(client->engine_name, sizeof(client->engine_name), "%s",
             (engine_name && engine_name[0]) ? engine_name : "cuda");
    snprintf(client->receipts_path, sizeof(client->receipts_path), "%s",
             (receipts_path && receipts_path[0]) ? receipts_path : "receipts.jsonl");
    snprintf(client->species_policy, sizeof(client->species_policy), "balanced");
    client->dry_run = dry_run;
    client->allow_insecure_http = allow_insecure_http;
    return true;
}

bool kng_pool_init(
    kng_pool_client_t *client,
    const char *pool_url,
    const char *owner,
    const char *engine_name,
    const char *receipts_path,
    bool dry_run
) {
    return kng_pool_init_with_opts(client, pool_url, owner, engine_name, receipts_path, dry_run, false);
}

static bool parse_blinded_species_array(
    const char *arr_start,
    const char *arr_end,
    char out_hex[3][68]
) {
    if (!arr_start || !arr_end || arr_start >= arr_end || !out_hex) return false;
    const char *p = json_skip_ws(arr_start, arr_end);
    if (p >= arr_end || *p != '[') return false;
    p = json_skip_ws(p + 1, arr_end);

    for (int i = 0; i < 3; ++i) {
        char raw[72];
        if (!json_parse_string(&p, arr_end, raw, sizeof(raw))) return false;
        if (strlen(raw) != 66u) return false;
        if (raw[0] != '0' || (raw[1] != '2' && raw[1] != '3')) return false;
        for (size_t j = 0; j < 66u; ++j) {
            unsigned char c = (unsigned char)raw[j];
            if (!isxdigit(c)) return false;
            out_hex[i][j] = (char)tolower(c);
        }
        out_hex[i][66] = '\0';

        p = json_skip_ws(p, arr_end);
        if (i < 2) {
            if (p >= arr_end || *p != ',') return false;
            p = json_skip_ws(p + 1, arr_end);
        }
    }
    if (p >= arr_end || *p != ']') return false;
    p = json_skip_ws(p + 1, arr_end);
    if (p != arr_end) return false;

    kng_affine_t sp_chk[4];
    return kng_build_species_points_from_blinded(sp_chk, (const char (*)[68])out_hex);
}

bool kng_pool_parse_lease_response_json(const char *json, kng_pool_lease_info_t *out) {
    if (!json || !json[0] || !out) return false;
    kng_pool_lease_info_t info;
    memset(&info, 0, sizeof(info));

    const char *root_start = json;
    const char *root_end   = json + strlen(json);

    if (!json_obj_extract_string(root_start, root_end, "leaseId",
                                 info.lease_id, sizeof(info.lease_id)) ||
        !json_obj_extract_string(root_start, root_end, "leaseToken",
                                 info.lease_token, sizeof(info.lease_token)) ||
        !is_valid_token_str(info.lease_id, sizeof(info.lease_id)) ||
        !is_valid_token_str(info.lease_token, sizeof(info.lease_token))) {
        return false;
    }

    const char *vs = NULL, *ve = NULL;
    if (json_obj_find_field(root_start, root_end, "speciesPolicy", &vs, &ve)) {
        if (!json_obj_extract_string(root_start, root_end, "speciesPolicy",
                                     info.species_policy, sizeof(info.species_policy)) ||
            !is_valid_token_str(info.species_policy, sizeof(info.species_policy))) {
            return false;
        }
    } else {
        snprintf(info.species_policy, sizeof(info.species_policy), "balanced");
    }

    const char *bs = NULL, *be = NULL;
    if (json_obj_find_field(root_start, root_end, "blindedSpeciesHex", &bs, &be) &&
        !(bs < be && (size_t)(be - bs) == 4u && strncmp(bs, "null", 4u) == 0)) {
        if (!parse_blinded_species_array(bs, be, info.blinded_species_hex)) {
            return false;
        }
        info.has_blinded_targets = true;

        const char *cs = NULL, *ce = NULL;
        if (json_obj_find_field(root_start, root_end, "cohortId", &cs, &ce) &&
            !(cs < ce && (size_t)(ce - cs) == 4u && strncmp(cs, "null", 4u) == 0)) {
            uint64_t cid64 = 0ULL;
            if (!json_obj_extract_u64(root_start, root_end, "cohortId", &cid64) ||
                cid64 > (uint64_t)UINT32_MAX) {
                return false;
            }
            info.cohort_id = (uint32_t)cid64;
        } else {
            info.cohort_id = 0u;
        }
    } else {
        info.has_blinded_targets = false;
        info.cohort_id = 0u;
    }

    *out = info;
    return true;
}

bool kng_pool_acquire_lease(kng_pool_client_t *client, const kng_puzzle_config_t *puzzle) {
    if (!client || !puzzle) return false;
    client->epoch_conflict = false;
    client->last_http_status = 0L;
    if (client->dry_run) {
        snprintf(client->lease_id, sizeof(client->lease_id), "dry-run-local-lease");
        snprintf(client->lease_token, sizeof(client->lease_token), "dry-run-token");
        snprintf(client->species_policy, sizeof(client->species_policy), "balanced");
        client->has_blinded_targets = false;
        client->cohort_id = 0u;
        client->last_http_status = 200L;
        memset(client->blinded_species_hex, 0, sizeof(client->blinded_species_hex));
        return true;
    }

    char url[320];
    int un = snprintf(url, sizeof(url), "%s/api/lease", client->pool_url);
    if (un <= 0 || (size_t)un >= sizeof(url)) return false;

    kng_buf_t req = {0};
    if (!buf_append_str(&req, "{\"owner\":") ||
        !buf_append_json_escaped(&req, client->owner) ||
        !buf_append_str(&req, ",\"puzzleId\":") ||
        !buf_append_json_escaped(&req, puzzle->puzzle_id) ||
        !buf_append_str(&req, ",\"epoch\":") ||
        !buf_append_json_escaped(&req, puzzle->epoch) ||
        !buf_append_str(&req, ",\"clientVersion\":") ||
        !buf_append_json_escaped(&req, KNG_NATIVE_CLIENT_VERSION) ||
        !buf_append_str(&req, ",\"supportsBlindedTargets\":true,\"maxTrails\":0}")) {
        free(req.data);
        return false;
    }

    long status = 0;
    kng_buf_t resp;
    bool net_ok = client->allow_insecure_http
        ? http_request_opts("POST", url, req.data, true, 5L, 10L, &status, &resp)
        : http_request("POST", url, req.data, &status, &resp);
    free(req.data);
    client->last_http_status = status;
    if (!net_ok) {
        free(resp.data);
        return false;
    }
    if (status == 410) {
        client->solved_on_chain = true;
        fprintf(stderr, "[pool] Active puzzle reported SOLVED/HALTED by pool (HTTP 410) — stopping.\n");
        free(resp.data);
        return false;
    }
    if (status == 409) {
        client->epoch_conflict = true;
        fprintf(stderr, "[pool] Target parameters/epoch updated (HTTP 409 Conflict) — stopping cleanly.\n");
        free(resp.data);
        return false;
    }

    kng_pool_lease_info_t lease_info;
    memset(&lease_info, 0, sizeof(lease_info));
    bool ok = (status >= 200 && status < 300)
           && kng_pool_parse_lease_response_json(resp.data, &lease_info);

    if (ok) {
        snprintf(client->lease_id, sizeof(client->lease_id), "%s", lease_info.lease_id);
        snprintf(client->lease_token, sizeof(client->lease_token), "%s", lease_info.lease_token);
        snprintf(client->species_policy, sizeof(client->species_policy), "%s", lease_info.species_policy);
        client->has_blinded_targets = lease_info.has_blinded_targets;
        client->cohort_id           = lease_info.cohort_id;
        memcpy(client->blinded_species_hex, lease_info.blinded_species_hex,
               sizeof(client->blinded_species_hex));
        if (client->has_blinded_targets) {
            printf("[pool] Lease acquired: id=%.12s... policy=%s cohort=%u blinded=yes\n",
                   client->lease_id, client->species_policy, client->cohort_id);
        } else {
            printf("[pool] Lease acquired: id=%.12s... policy=%s\n",
                   client->lease_id, client->species_policy);
        }
        fflush(stdout);
    } else {
        char err_preview[208];
        kng_sanitize_log_ascii(err_preview, sizeof(err_preview), resp.data, 200u);
        fprintf(stderr, "[pool] POST /api/lease failed (HTTP %ld): %s\n",
                status, err_preview);
    }
    free(resp.data);
    return ok;
}

static bool build_checkpoint_body(
    kng_buf_t *body,
    const kng_pool_client_t *client,
    const kng_puzzle_config_t *puzzle,
    uint64_t steps_delta,
    double ops_per_sec,
    bool closing,
    const kng_dp_record_t *dps,
    size_t dp_count,
    const kng_dp_record_t *micro_dps,
    size_t micro_dp_count
) {
    memset(body, 0, sizeof(*body));
    double safe_ops = (isfinite(ops_per_sec) && ops_per_sec >= 0.0 && ops_per_sec <= 1e15)
        ? ops_per_sec : 0.0;

    char num_buf[64];
    int nn;

    if (!buf_append_str(body, "{\"puzzleId\":") ||
        !buf_append_json_escaped(body, puzzle->puzzle_id) ||
        !buf_append_str(body, ",\"epoch\":") ||
        !buf_append_json_escaped(body, puzzle->epoch) ||
        !buf_append_str(body, ",\"leaseId\":") ||
        !buf_append_json_escaped(body, client->lease_id) ||
        !buf_append_str(body, ",\"leaseToken\":") ||
        !buf_append_json_escaped(body, client->lease_token) ||
        !buf_append_str(body, ",\"owner\":") ||
        !buf_append_json_escaped(body, client->owner)) {
        goto fail;
    }

    nn = snprintf(num_buf, sizeof(num_buf), ",\"stepsDelta\":%llu,\"opsPerSec\":%.0f,\"engine\":",
                  (unsigned long long)steps_delta, safe_ops);
    if (nn <= 0 || (size_t)nn >= sizeof(num_buf)) goto fail;
    if (!buf_append_str(body, num_buf) ||
        !buf_append_json_escaped(body, client->engine_name)) {
        goto fail;
    }
    nn = snprintf(num_buf, sizeof(num_buf), ",\"closing\":%s,\"dps\":[", closing ? "true" : "false");
    if (nn <= 0 || (size_t)nn >= sizeof(num_buf)) goto fail;
    if (!buf_append_str(body, num_buf)) goto fail;

    for (size_t i = 0; i < dp_count; ++i) {
        char x_hex[65], s_hex[64], dp_hash[65];
        int32_t canon_sp = 0;
        canonicalize_dp_fields(&dps[i], x_hex, &canon_sp, s_hex, dp_hash);
        (void)dp_hash;
        uint64_t st = ((uint64_t)dps[i].steps_hi << 32) | dps[i].steps_lo;
        char prefix[256];
        int pn = snprintf(prefix, sizeof(prefix), "%s{\"xHex\":\"%s\",\"sHex\":\"%s\",\"species\":%d,\"owner\":",
                          i > 0u ? "," : "", x_hex, s_hex, (int)canon_sp);
        if (pn <= 0 || (size_t)pn >= sizeof(prefix)) goto fail;
        if (!buf_append_str(body, prefix) || !buf_append_json_escaped(body, client->owner)) goto fail;
        nn = snprintf(num_buf, sizeof(num_buf), ",\"steps\":%llu}", (unsigned long long)st);
        if (nn <= 0 || (size_t)nn >= sizeof(num_buf)) goto fail;
        if (!buf_append_str(body, num_buf)) goto fail;
    }
    if (!buf_append_str(body, "],\"microDps\":[")) goto fail;

    for (size_t i = 0; i < micro_dp_count; ++i) {
        char x_hex[65], s_hex[64], dp_hash[65];
        int32_t canon_sp = 0;
        canonicalize_dp_fields(&micro_dps[i], x_hex, &canon_sp, s_hex, dp_hash);
        (void)dp_hash;
        char prefix[256];
        int pn = snprintf(prefix, sizeof(prefix), "%s{\"xHex\":\"%s\",\"sHex\":\"%s\",\"species\":%d,\"owner\":",
                          i > 0u ? "," : "", x_hex, s_hex, (int)canon_sp);
        if (pn <= 0 || (size_t)pn >= sizeof(prefix)) goto fail;
        if (!buf_append_str(body, prefix) ||
            !buf_append_json_escaped(body, client->owner) ||
            !buf_append_str(body, ",\"tier\":\"native\"}")) {
            goto fail;
        }
    }
    if (!buf_append_str(body, "]}")) goto fail;
    return true;

fail:
    free(body->data);
    body->data = NULL;
    body->len  = 0u;
    body->cap  = 0u;
    return false;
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
    if (out_accepted_dps)       *out_accepted_dps = 0u;
    if (out_accepted_micro_dps) *out_accepted_micro_dps = 0u;
    if (!client || !puzzle) return false;
    client->last_confirmed_dp_mask = 0ULL;
    client->last_steps_accepted    = false;
    client->last_http_status       = 0L;

    if (client->dry_run) {
        if (dp_count > KNG_API_MAX_DPS_PER_REQ) dp_count = KNG_API_MAX_DPS_PER_REQ;
        for (size_t i = 0; i < dp_count; ++i) client->last_confirmed_dp_mask |= (1ULL << i);
        client->last_steps_accepted = true;
        client->last_http_status    = 200L;
        if (out_accepted_dps)       *out_accepted_dps = dp_count;
        if (out_accepted_micro_dps) *out_accepted_micro_dps = micro_dp_count;
        return true;
    }

    if (client->epoch_conflict || !client->lease_id[0] || !client->lease_token[0]) {
        return false;
    }

    if (dp_count > KNG_API_MAX_DPS_PER_REQ)             dp_count = KNG_API_MAX_DPS_PER_REQ;
    if (micro_dp_count > KNG_API_MAX_MICRO_DPS_PER_REQ) micro_dp_count = KNG_API_MAX_MICRO_DPS_PER_REQ;

    char url[320];
    int un = snprintf(url, sizeof(url), "%s/api/checkpoint", client->pool_url);
    if (un <= 0 || (size_t)un >= sizeof(url)) return false;

    long conn_to = closing ? 2L : 5L;
    long tot_to  = closing ? 3L : 10L;
    int max_attempts = closing ? 1 : 2;

    for (int attempt = 0; attempt < max_attempts; ++attempt) {
        kng_buf_t body = {0};
        if (!build_checkpoint_body(&body, client, puzzle, steps_delta, ops_per_sec, closing,
                                   dps, dp_count, micro_dps, micro_dp_count)) {
            return false;
        }

        long status = 0;
        kng_buf_t resp;
        bool net_ok = http_request_opts("POST", url, body.data, client->allow_insecure_http,
                                        conn_to, tot_to, &status, &resp);
        free(body.data);
        if (net_ok) client->last_http_status = status;

        if (net_ok && status >= 200 && status < 300) {
            bool resp_ok = false;
            if (!resp.data || !json_extract_bool(resp.data, "ok", &resp_ok) || !resp_ok) {
                fprintf(stderr, "[pool] POST /api/checkpoint returned HTTP %ld without ok:true — retaining %zu DP.\n",
                        status, dp_count);
                free(resp.data);
                return false;
            }
            client->last_steps_accepted = true;
            uint64_t acc_micro = 0u;
            (void)json_extract_u64(resp.data, "acceptedMicroDps", &acc_micro);
            if (acc_micro > (uint64_t)micro_dp_count) acc_micro = (uint64_t)micro_dp_count;

            uint64_t confirmed_mask = 0ULL;
            size_t confirmed_dps = verify_and_persist_receipts(
                client->receipts_path,
                resp.data,
                puzzle->epoch,
                client->owner,
                dps,
                dp_count,
                true,
                &confirmed_mask
            );
            client->last_confirmed_dp_mask = confirmed_mask;
            if (out_accepted_dps)       *out_accepted_dps = confirmed_dps;
            if (out_accepted_micro_dps) *out_accepted_micro_dps = (size_t)acc_micro;
            free(resp.data);

            if (dp_count > 0u && confirmed_dps < dp_count) {
                fprintf(stderr,
                        "[pool] Warning: only %zu/%zu Full DPs confirmed by valid Ed25519 receipts — retaining unconfirmed DPs.\n",
                        confirmed_dps, dp_count);
                return false;
            }
            return true;
        }

        if (net_ok && status == 410) {
            client->solved_on_chain = true;
            fprintf(stderr, "[pool] Active puzzle reported SOLVED/HALTED (HTTP 410) — halting.\n");
            free(resp.data);
            return false;
        }

        if (net_ok && status == 409) {
            client->epoch_conflict = true;
            fprintf(stderr, "[pool] Target parameters/epoch updated (HTTP 409 Conflict) — halting cleanly.\n");
            free(resp.data);
            return false;
        }

        if (net_ok && status == 401 && attempt == 0 && !closing) {
            fprintf(stderr, "[pool] Lease token expired/invalid (HTTP 401) — re-acquiring lease...\n");
            free(resp.data);
            bool prev_blinded = client->has_blinded_targets;
            uint32_t prev_cohort = client->cohort_id;
            char prev_hex[3][68];
            memcpy(prev_hex, client->blinded_species_hex, sizeof(prev_hex));
            if (kng_pool_acquire_lease(client, puzzle)) {
                bool cohort_same = (prev_blinded == client->has_blinded_targets)
                    && (!prev_blinded || (prev_cohort == client->cohort_id &&
                        memcmp(prev_hex, client->blinded_species_hex, sizeof(prev_hex)) == 0));
                if (!cohort_same) {
                    client->lease_id[0] = '\0';
                    memset(client->lease_token, 0, sizeof(client->lease_token));
                    client->epoch_conflict = true;
                    fprintf(stderr, "[pool] Blinded target cohort changed on lease renewal — halting cleanly.\n");
                    return false;
                }
                continue;
            }
            return false;
        }

        /* Retain DPs on non-2xx! Caller keeps staged queue intact. */
        char err_preview[168];
        kng_sanitize_log_ascii(err_preview, sizeof(err_preview), resp.data, 160u);
        fprintf(stderr,
                "[pool] POST /api/checkpoint failed (HTTP %ld) — retaining %zu DP / %zu uDP for retry: %s\n",
                status, dp_count, micro_dp_count, err_preview);
        free(resp.data);
        return false;
    }
    return false;
}

bool kng_pool_check_status(kng_pool_client_t *client, bool *out_puzzle_solved) {
    if (out_puzzle_solved) *out_puzzle_solved = false;
    if (!client) return false;
    if (client->dry_run) return true;

    char url[320];
    int un = snprintf(url, sizeof(url), "%s/api/status", client->pool_url);
    if (un <= 0 || (size_t)un >= sizeof(url)) return false;

    long status = 0;
    kng_buf_t resp;
    if (!http_request_opts("GET", url, NULL, client->allow_insecure_http, 5L, 10L, &status, &resp) ||
        status < 200 || status >= 300 || !resp.data) {
        free(resp.data);
        return false;
    }

    const char *root_start = resp.data;
    const char *root_end   = resp.data + strlen(resp.data);
    bool solved_on_chain = false;
    bool solved_merge    = false;

    /* Check network.puzzle140SolvedOnChain (and top-level fallback) */
    const char *ns = NULL, *ne = NULL;
    if (json_obj_find_field(root_start, root_end, "network", &ns, &ne) && ns < ne && *ns == '{') {
        (void)json_obj_extract_bool(ns, ne, "puzzle140SolvedOnChain", &solved_on_chain);
    } else {
        (void)json_obj_extract_bool(root_start, root_end, "puzzle140SolvedOnChain", &solved_on_chain);
    }

    /* Check relay.verifiedStepsTotal (and top-level fallback) */
    uint64_t vsteps = 0u;
    const char *rs = NULL, *re = NULL;
    if (json_obj_find_field(root_start, root_end, "relay", &rs, &re) && rs < re && *rs == '{') {
        if (json_obj_extract_u64(rs, re, "verifiedStepsTotal", &vsteps)) {
            client->verified_steps_total = vsteps;
        }
    } else if (json_obj_extract_u64(root_start, root_end, "verifiedStepsTotal", &vsteps)) {
        client->verified_steps_total = vsteps;
    }

    /* Check merge.solved (non-null object) */
    const char *ms = NULL, *me = NULL;
    if (json_obj_find_field(root_start, root_end, "merge", &ms, &me) && ms < me && *ms == '{') {
        const char *ss = NULL, *se = NULL;
        if (json_obj_find_field(ms, me, "solved", &ss, &se) && ss < se && *ss == '{') {
            solved_merge = true;
        }
    }

    client->solved_on_chain = solved_on_chain || solved_merge;
    if (out_puzzle_solved) *out_puzzle_solved = client->solved_on_chain;

    /* Parse optional nativeClient version object */
    const char *vcs = NULL, *vce = NULL;
    if (json_obj_find_field(root_start, root_end, "nativeClient", &vcs, &vce) && vcs < vce && *vcs == '{') {
        kng_client_version_info_t info;
        if (parse_client_version_obj(vcs, vce, &info)) {
            client->version_info = info;
        }
    }

    free(resp.data);
    return true;
}

bool kng_pool_check_client_version(kng_pool_client_t *client) {
    if (!client) return false;
    if (client->dry_run) return true;

    char url[320];
    int un = snprintf(url, sizeof(url), "%s/api/client-version", client->pool_url);
    if (un <= 0 || (size_t)un >= sizeof(url)) return false;

    long status = 0;
    kng_buf_t resp;
    if (!http_request_opts("GET", url, NULL, client->allow_insecure_http, 5L, 10L, &status, &resp)) {
        free(resp.data);
        return false;
    }
    if (status == 404) {
        free(resp.data);
        return kng_pool_check_status(client, NULL);
    }
    if (status < 200 || status >= 300 || !resp.data) {
        free(resp.data);
        return false;
    }

    kng_client_version_info_t info;
    bool parsed = kng_pool_parse_client_version_json(resp.data, &info);
    if (parsed) {
        client->version_info = info;
    }
    free(resp.data);
    return parsed;
}
