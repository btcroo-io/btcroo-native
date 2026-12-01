#define _POSIX_C_SOURCE 200809L

#include "protocol.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#if defined(_WIN32)
#  define WIN32_LEAN_AND_MEAN
#  include <io.h>
#  include <windows.h>
#else
#  include <unistd.h>
#endif

/* ============================================================================
 * Atomic Local Walker Checkpoint (`checkpoint.bin`)
 *   - 0 cloud trail bandwidth (local write-tmp -> fsync -> atomic rename)
 *   - Magic "KNGC", version 1, puzzleId + epoch lock, Castagnoli CRC32C
 * ============================================================================ */

#define KNG_CKPT_MAGIC   0x43474e4bu /* "KNGC" little-endian */
#define KNG_CKPT_VERSION 1u

typedef struct {
    uint32_t magic;
    uint32_t version;
    char     puzzle_id[32];
    char     epoch[64];
    uint32_t num_walkers;
    uint32_t pts_words_per_walker;
    uint32_t meta_words_per_walker;
    uint32_t reserved;
    uint64_t batch_base;
    uint64_t total_steps;
    uint64_t total_dps;
    uint64_t total_micro_dps;
    uint64_t payload_bytes;
    uint32_t crc32c;
    uint32_t pad;
} kng_ckpt_header_t;

/* Castagnoli CRC32C (polynomial 0x82F63B78) */
uint32_t kng_crc32c(uint32_t init_crc, const uint8_t *data, size_t len) {
    uint32_t crc = ~init_crc;
    for (size_t i = 0; i < len; ++i) {
        crc ^= (uint32_t)data[i];
        for (int b = 0; b < 8; ++b) {
            uint32_t mask = -(crc & 1u);
            crc = (crc >> 1u) ^ (0x82f63b78u & mask);
        }
    }
    return ~crc;
}

static bool flush_and_sync_file(FILE *fp) {
    if (fflush(fp) != 0) return false;
#if defined(_WIN32)
    return _commit(_fileno(fp)) == 0;
#else
    return fsync(fileno(fp)) == 0;
#endif
}

static bool atomic_rename_file(const char *tmp_path, const char *dst_path) {
#if defined(_WIN32)
    return MoveFileExA(tmp_path, dst_path, MOVEFILE_REPLACE_EXISTING | MOVEFILE_WRITE_THROUGH) != 0;
#else
    return rename(tmp_path, dst_path) == 0;
#endif
}

bool kng_checkpoint_save(
    const char *path,
    const kng_checkpoint_meta_t *meta,
    const uint32_t *pts_words,
    size_t pts_word_count,
    const uint32_t *meta_words,
    size_t meta_word_count
) {
    if (!path || !path[0] || !meta || !pts_words || !meta_words) return false;

    size_t expected_pts  = (size_t)meta->num_walkers * KNG_WALKER_PTS_WORDS_PER_WALKER;
    size_t expected_meta = (size_t)meta->num_walkers * KNG_WALKER_META_WORDS;
    if (pts_word_count != expected_pts || meta_word_count != expected_meta) return false;

    kng_ckpt_header_t hdr;
    memset(&hdr, 0, sizeof(hdr));
    hdr.magic                 = KNG_CKPT_MAGIC;
    hdr.version               = KNG_CKPT_VERSION;
    snprintf(hdr.puzzle_id, sizeof(hdr.puzzle_id), "%s", meta->puzzle_id);
    snprintf(hdr.epoch, sizeof(hdr.epoch), "%s", meta->epoch);
    hdr.num_walkers           = meta->num_walkers;
    hdr.pts_words_per_walker  = KNG_WALKER_PTS_WORDS_PER_WALKER;
    hdr.meta_words_per_walker = KNG_WALKER_META_WORDS;
    hdr.batch_base            = meta->batch_base;
    hdr.total_steps           = meta->total_steps;
    hdr.total_dps             = meta->total_dps;
    hdr.total_micro_dps       = meta->total_micro_dps;
    hdr.payload_bytes         = (uint64_t)(pts_word_count + meta_word_count) * sizeof(uint32_t);

    /* Compute CRC32C over header (with crc32c=0) + pts_words + meta_words */
    uint32_t crc = 0u;
    crc = kng_crc32c(crc, (const uint8_t *)&hdr, sizeof(hdr));
    crc = kng_crc32c(crc, (const uint8_t *)pts_words, pts_word_count * sizeof(uint32_t));
    crc = kng_crc32c(crc, (const uint8_t *)meta_words, meta_word_count * sizeof(uint32_t));
    hdr.crc32c = crc;

    char tmp_path[1024];
    int n = snprintf(tmp_path, sizeof(tmp_path), "%s.tmp", path);
    if (n <= 0 || (size_t)n >= sizeof(tmp_path)) return false;

    FILE *fp = fopen(tmp_path, "wb");
    if (!fp) return false;

    bool ok = true;
    if (fwrite(&hdr, 1, sizeof(hdr), fp) != sizeof(hdr)) ok = false;
    if (ok && fwrite(pts_words, sizeof(uint32_t), pts_word_count, fp) != pts_word_count) ok = false;
    if (ok && fwrite(meta_words, sizeof(uint32_t), meta_word_count, fp) != meta_word_count) ok = false;
    if (ok && !flush_and_sync_file(fp)) ok = false;
    if (fclose(fp) != 0) ok = false;

    if (!ok) {
        remove(tmp_path);
        return false;
    }
    if (!atomic_rename_file(tmp_path, path)) {
        remove(tmp_path);
        return false;
    }
    return true;
}

bool kng_checkpoint_load(
    const char *path,
    const char *expected_puzzle_id,
    const char *expected_epoch,
    kng_checkpoint_meta_t *out_meta,
    uint32_t **out_pts_words,
    size_t *out_pts_word_count,
    uint32_t **out_meta_words,
    size_t *out_meta_word_count
) {
    if (!path || !out_meta || !out_pts_words || !out_pts_word_count
        || !out_meta_words || !out_meta_word_count) {
        return false;
    }
    *out_pts_words = NULL;
    *out_pts_word_count = 0;
    *out_meta_words = NULL;
    *out_meta_word_count = 0;

    FILE *fp = fopen(path, "rb");
    if (!fp) return false;

    kng_ckpt_header_t hdr;
    if (fread(&hdr, 1, sizeof(hdr), fp) != sizeof(hdr)) {
        fclose(fp);
        return false;
    }
    hdr.puzzle_id[sizeof(hdr.puzzle_id) - 1] = '\0';
    hdr.epoch[sizeof(hdr.epoch) - 1] = '\0';

    if (hdr.magic != KNG_CKPT_MAGIC || hdr.version != KNG_CKPT_VERSION) {
        fclose(fp);
        return false;
    }
    if (expected_puzzle_id && strcmp(hdr.puzzle_id, expected_puzzle_id) != 0) {
        fclose(fp);
        return false;
    }
    if (expected_epoch && strcmp(hdr.epoch, expected_epoch) != 0) {
        fclose(fp);
        return false;
    }
    if (hdr.num_walkers == 0u || hdr.num_walkers > (1u << 24u)
        || hdr.pts_words_per_walker != KNG_WALKER_PTS_WORDS_PER_WALKER
        || hdr.meta_words_per_walker != KNG_WALKER_META_WORDS) {
        fclose(fp);
        return false;
    }

    size_t pts_cnt  = (size_t)hdr.num_walkers * KNG_WALKER_PTS_WORDS_PER_WALKER;
    size_t meta_cnt = (size_t)hdr.num_walkers * KNG_WALKER_META_WORDS;
    uint64_t expected_payload = (uint64_t)(pts_cnt + meta_cnt) * sizeof(uint32_t);
    if (hdr.payload_bytes != expected_payload) {
        fclose(fp);
        return false;
    }

    uint32_t *pts  = (uint32_t *)malloc(pts_cnt * sizeof(uint32_t));
    uint32_t *meta = (uint32_t *)malloc(meta_cnt * sizeof(uint32_t));
    if (!pts || !meta) {
        free(pts); free(meta); fclose(fp);
        return false;
    }

    bool read_ok = (fread(pts, sizeof(uint32_t), pts_cnt, fp) == pts_cnt)
                && (fread(meta, sizeof(uint32_t), meta_cnt, fp) == meta_cnt);
    /* Verify no trailing garbage */
    uint8_t extra = 0;
    if (read_ok && fread(&extra, 1, 1, fp) != 0) {
        read_ok = false;
    }
    fclose(fp);

    if (!read_ok) {
        free(pts); free(meta);
        return false;
    }

    uint32_t stored_crc = hdr.crc32c;
    kng_ckpt_header_t hdr_zero = hdr;
    hdr_zero.crc32c = 0u;
    uint32_t calc_crc = 0u;
    calc_crc = kng_crc32c(calc_crc, (const uint8_t *)&hdr_zero, sizeof(hdr_zero));
    calc_crc = kng_crc32c(calc_crc, (const uint8_t *)pts, pts_cnt * sizeof(uint32_t));
    calc_crc = kng_crc32c(calc_crc, (const uint8_t *)meta, meta_cnt * sizeof(uint32_t));

    if (calc_crc != stored_crc) {
        free(pts); free(meta);
        return false;
    }

    memset(out_meta, 0, sizeof(*out_meta));
    snprintf(out_meta->puzzle_id, sizeof(out_meta->puzzle_id), "%s", hdr.puzzle_id);
    snprintf(out_meta->epoch, sizeof(out_meta->epoch), "%s", hdr.epoch);
    out_meta->num_walkers     = hdr.num_walkers;
    out_meta->batch_base      = hdr.batch_base;
    out_meta->total_steps     = hdr.total_steps;
    out_meta->total_dps       = hdr.total_dps;
    out_meta->total_micro_dps = hdr.total_micro_dps;

    *out_pts_words      = pts;
    *out_pts_word_count = pts_cnt;
    *out_meta_words     = meta;
    *out_meta_word_count = meta_cnt;
    return true;
}
