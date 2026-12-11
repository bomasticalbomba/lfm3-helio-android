#define LFM3_LIB 1
#include "lfm3_helio_g81.c"
#include <jni.h>
#include <android/log.h>

#define LOGI(...) __android_log_print(ANDROID_LOG_INFO, "LFM3_HELIO", __VA_ARGS__)

static Lfm3Engine g_engine;
static bool g_loaded = false;
static bool g_pool_ready = false;
static atomic_bool g_abort = false;

static int *g_cached_tokens = NULL;
static int g_cached_len = 0;
static int g_cached_cap = 0;

static void reset_kv_and_conv(void) {
    g_cached_len = 0;
    for (int l = 0; l < LFM3_NUM_LAYERS; l++) {
        g_engine.conv_pos[l] = 0;
        if (g_engine.conv_states[l]) {
            memset(g_engine.conv_states[l], 0,
                   (size_t)LFM3_CONV_L_CACHE * LFM3_HIDDEN_SIZE * sizeof(float));
        }
    }
}

static void push_cached_token(int tok) {
    if (g_cached_len >= g_cached_cap) {
        g_cached_cap = g_cached_cap == 0 ? 4096 : g_cached_cap * 2;
        g_cached_tokens = (int *)realloc(g_cached_tokens, (size_t)g_cached_cap * sizeof(int));
    }
    g_cached_tokens[g_cached_len++] = tok;
}

JNIEXPORT jint JNICALL
Java_com_lfm3_heliog81_Lfm3Native_loadFromFd(JNIEnv *env, jclass cls, jint fd, jint maxSeq) {
    (void)env;
    (void)cls;
    if (g_loaded) {
        engine_free(&g_engine);
        g_loaded = false;
    }
    if (!g_pool_ready) {
        pool_init(&g_pool, 8);
        g_pool_ready = true;
    }
    if (engine_load_fd(&g_engine, (int)fd, (int)maxSeq) != 0) {
        return -1;
    }
    g_loaded = true;
    reset_kv_and_conv();
    LOGI("Loaded .lfm3 model via mmap FD=%d (%d threads)", (int)fd, g_pool.num_threads);
    return 0;
}

JNIEXPORT void JNICALL
Java_com_lfm3_heliog81_Lfm3Native_resetConversation(JNIEnv *env, jclass cls) {
    (void)env;
    (void)cls;
    if (g_loaded) reset_kv_and_conv();
}

JNIEXPORT void JNICALL
Java_com_lfm3_heliog81_Lfm3Native_abortGeneration(JNIEnv *env, jclass cls) {
    (void)env;
    (void)cls;
    atomic_store(&g_abort, true);
}

JNIEXPORT void JNICALL
Java_com_lfm3_heliog81_Lfm3Native_unload(JNIEnv *env, jclass cls) {
    (void)env;
    (void)cls;
    atomic_store(&g_abort, true);
    if (g_loaded) {
        engine_free(&g_engine);
        g_loaded = false;
    }
    if (g_pool_ready) {
        pool_destroy(&g_pool);
        g_pool_ready = false;
    }
}

JNIEXPORT jstring JNICALL
Java_com_lfm3_heliog81_Lfm3Native_generate(
    JNIEnv *env,
    jclass cls,
    jstring jPrompt,
    jint maxNewTokens,
    jfloat temp,
    jfloat topP,
    jobject callback
) {
    (void)cls;
    if (!g_loaded) return (*env)->NewStringUTF(env, "Error: no model loaded.");

    atomic_store(&g_abort, false);
    const char *prompt = (*env)->GetStringUTFChars(env, jPrompt, NULL);

    jclass cbClass = (*env)->GetObjectClass(env, callback);
    jmethodID onTokenMethod = (*env)->GetMethodID(env, cbClass, "onTokenBytes", "([B)V");

    int *prompt_tokens = (int *)malloc(4096 * sizeof(int));
    int n_prompt = encode_bpe(&g_engine.tok, prompt, prompt_tokens, 4096);
    (*env)->ReleaseStringUTFChars(env, jPrompt, prompt);

    if (n_prompt <= 0) {
        prompt_tokens[0] = (int)g_engine.hdr.bos_token_id;
        n_prompt = 1;
    }

    // Prefix cache check so follow-up turns skip re-prefilling earlier messages
    int prefix_match = (g_cached_len <= n_prompt);
    if (prefix_match) {
        for (int i = 0; i < g_cached_len; i++) {
            if (g_cached_tokens[i] != prompt_tokens[i]) {
                prefix_match = 0;
                break;
            }
        }
    }

    int start_idx = 0;
    if (prefix_match && g_cached_len > 0) {
        start_idx = g_cached_len;
    } else {
        reset_kv_and_conv();
    }

    double t0 = now_sec();
    float *logits = NULL;
    int pos = g_cached_len;
    for (int i = start_idx; i < n_prompt; i++) {
        if (atomic_load(&g_abort)) break;
        logits = forward_token(&g_engine, prompt_tokens[i], pos++, i == n_prompt - 1);
        push_cached_token(prompt_tokens[i]);
    }
    double t_prefill = now_sec();

    int generated = 0;
    double t_gen0 = now_sec();
    if (!atomic_load(&g_abort) && logits) {
        int next = sample_token(logits, (int)g_engine.hdr.vocab_size, (float)temp, (float)topP);
        while (generated < (int)maxNewTokens && pos < g_engine.max_seq_len && !atomic_load(&g_abort)) {
            if ((uint32_t)next == g_engine.hdr.eos_token_id) {
                push_cached_token(next);
                forward_token(&g_engine, next, pos++, false);
                break;
            }
            const char *piece = g_engine.tok.tokens[next];
            if (strcmp(piece, "<|im_end|>") == 0) {
                push_cached_token(next);
                forward_token(&g_engine, next, pos++, false);
                break;
            }
            jsize plen = (jsize)strlen(piece);
            jbyteArray jBytes = (*env)->NewByteArray(env, plen);
            if (jBytes) {
                (*env)->SetByteArrayRegion(env, jBytes, 0, plen, (const jbyte *)piece);
                (*env)->CallVoidMethod(env, callback, onTokenMethod, jBytes);
                (*env)->DeleteLocalRef(env, jBytes);
            }
            generated++;
            push_cached_token(next);

            logits = forward_token(&g_engine, next, pos++, true);
            next = sample_token(logits, (int)g_engine.hdr.vocab_size, (float)temp, (float)topP);
        }
    }
    double gen_sec = now_sec() - t_gen0;
    if (gen_sec < 1e-4) gen_sec = 1e-4;

    char stats[128];
    snprintf(stats, sizeof(stats), "TTFT %.2fs · %.1f tok/s · %d tok",
             t_prefill - t0, (double)generated / gen_sec, generated);
    free(prompt_tokens);
    return (*env)->NewStringUTF(env, stats);
}
