#include <jni.h>
#include <string>
#include <vector>
#include <android/log.h>
#include "whisper.h"

#define TAG "WhisperJNI"
#define LOGI(...) __android_log_print(ANDROID_LOG_INFO, TAG, __VA_ARGS__)
#define LOGE(...) __android_log_print(ANDROID_LOG_ERROR, TAG, __VA_ARGS__)

extern "C" {

JNIEXPORT jlong JNICALL
Java_com_voicepad_app_OfflineWhisperPlugin_initContext(
        JNIEnv *env,
        jobject /* this */,
        jstring modelPathStr) {
    const char *modelPath = env->GetStringUTFChars(modelPathStr, nullptr);
    if (!modelPath) {
        return 0;
    }

    struct whisper_context_params cparams = whisper_context_default_params();
    cparams.use_gpu = false;

    struct whisper_context *ctx = whisper_init_from_file_with_params(modelPath, cparams);
    env->ReleaseStringUTFChars(modelPathStr, modelPath);

    if (!ctx) {
        LOGE("Failed to initialize whisper context from file");
        return 0;
    }

    LOGI("Initialized whisper context successfully");
    return reinterpret_cast<jlong>(ctx);
}

JNIEXPORT void JNICALL
Java_com_voicepad_app_OfflineWhisperPlugin_freeContext(
        JNIEnv * /* env */,
        jobject /* this */,
        jlong ctxPtr) {
    auto *ctx = reinterpret_cast<struct whisper_context *>(ctxPtr);
    if (ctx) {
        whisper_free(ctx);
    }
}

JNIEXPORT jstring JNICALL
Java_com_voicepad_app_OfflineWhisperPlugin_transcribeAudio(
        JNIEnv *env,
        jobject /* this */,
        jlong ctxPtr,
        jfloatArray audioData,
        jint numThreads) {
    auto *ctx = reinterpret_cast<struct whisper_context *>(ctxPtr);
    if (!ctx || !audioData) {
        return env->NewStringUTF("");
    }

    jsize len = env->GetArrayLength(audioData);
    if (len <= 0) {
        return env->NewStringUTF("");
    }

    std::vector<float> pcm(static_cast<size_t>(len));
    env->GetFloatArrayRegion(audioData, 0, len, pcm.data());

    struct whisper_full_params params = whisper_full_default_params(WHISPER_SAMPLING_GREEDY);
    params.n_threads = numThreads > 0 ? numThreads : 2;
    params.language = "en";
    params.translate = false;
    params.no_context = true;
    params.single_segment = true;
    params.print_special = false;
    params.print_progress = false;
    params.print_realtime = false;
    params.print_timestamps = false;
    params.suppress_blank = true;
    params.suppress_non_speech_tokens = true;
    params.max_tokens = 32;

    if (whisper_full(ctx, params, pcm.data(), len) != 0) {
        LOGE("whisper_full failed");
        return env->NewStringUTF("");
    }

    std::string result;
    const int n_segments = whisper_full_n_segments(ctx);
    for (int i = 0; i < n_segments; ++i) {
        const char *text = whisper_full_get_segment_text(ctx, i);
        if (text) {
            result += text;
        }
    }

    return env->NewStringUTF(result.c_str());
}

} // extern "C"
