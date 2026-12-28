package com.voicepad.app;

import android.Manifest;
import android.media.AudioFormat;
import android.media.AudioRecord;
import android.media.MediaRecorder;
import android.util.Log;
import com.getcapacitor.JSObject;
import com.getcapacitor.PermissionState;
import com.getcapacitor.Plugin;
import com.getcapacitor.PluginCall;
import com.getcapacitor.PluginMethod;
import com.getcapacitor.annotation.CapacitorPlugin;
import com.getcapacitor.annotation.Permission;
import com.getcapacitor.annotation.PermissionCallback;
import org.json.JSONObject;
import org.vosk.Model;
import org.vosk.Recognizer;
import java.io.File;
import java.io.FileOutputStream;
import java.io.InputStream;
import java.util.ArrayDeque;
import java.util.ArrayList;
import java.util.List;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;
import java.util.concurrent.atomic.AtomicInteger;

@CapacitorPlugin(
    name = "OfflineWhisper",
    permissions = { @Permission(strings = { Manifest.permission.RECORD_AUDIO }, alias = "microphone") }
)
public class OfflineWhisperPlugin extends Plugin {

    private static final String TAG = "OfflineWhisperPlugin";
    private static final String VOSK_ASSET_DIR = "vosk-model-small-en-us-0.15";
    private static final String SILERO_ASSET = "models/silero_vad.onnx";

    private static final int SAMPLE_RATE = 16000;
    private static final int FRAME_SIZE = SileroVadDetector.WINDOW_SAMPLES; // 512 samples = 32ms
    private static final float VAD_THRESHOLD = 0.30f;
    private static final float ENERGY_FALLBACK_RMS = 0.008f;
    private static final int PRE_SPEECH_FRAMES = 10;      // ~320ms pre-roll
    private static final int TRAILING_SILENCE_FRAMES = 22; // ~704ms after speech
    private static final int NO_SPEECH_TIMEOUT_FRAMES = 125; // ~4000ms complete silence
    private static final int MAX_CAPTURE_FRAMES = 250;     // ~8000ms hard cap

    private final ExecutorService workerExecutor = Executors.newSingleThreadExecutor();
    private volatile Model voskModel = null;
    private SileroVadDetector vadDetector = null;
    private final Object modelLock = new Object();

    private volatile boolean isCapturing = false;
    private volatile boolean manualStopRequested = false;
    private volatile boolean cancelRequested = false;
    private final AtomicInteger sessionSeq = new AtomicInteger(0);

    @PluginMethod
    public void prewarm(PluginCall call) {
        workerExecutor.execute(() -> {
            try {
                ensureModelsLoaded();
                JSObject ret = new JSObject();
                ret.put("ready", voskModel != null && vadDetector != null);
                call.resolve(ret);
            } catch (Throwable ex) {
                Log.e(TAG, "Failed to prewarm native Whisper + Silero VAD", ex);
                call.reject("Failed to initialize offline speech models: " + ex.getMessage());
            }
        });
    }

    @PluginMethod
    public void startListening(PluginCall call) {
        if (getPermissionState("microphone") != PermissionState.GRANTED) {
            requestPermissionForAlias("microphone", call, "microphonePermCallback");
            return;
        }
        beginCaptureSession(call);
    }

    @PermissionCallback
    private void microphonePermCallback(PluginCall call) {
        if (getPermissionState("microphone") == PermissionState.GRANTED) {
            beginCaptureSession(call);
        } else {
            call.reject("Microphone permission was denied.");
        }
    }

    @PluginMethod
    public void stopListening(PluginCall call) {
        manualStopRequested = true;
        call.resolve();
    }

    @PluginMethod
    public void cancel(PluginCall call) {
        sessionSeq.incrementAndGet();
        cancelRequested = true;
        manualStopRequested = true;
        call.resolve();
    }

    private void beginCaptureSession(PluginCall call) {
        final int mySeq = sessionSeq.incrementAndGet();
        if (isCapturing) {
            cancelRequested = true;
            manualStopRequested = true;
        } else {
            cancelRequested = false;
            manualStopRequested = false;
        }

        workerExecutor.execute(() -> {
            if (mySeq != sessionSeq.get()) {
                JSObject cancelledRes = new JSObject();
                cancelledRes.put("text", "");
                cancelledRes.put("noSpeech", true);
                call.resolve(cancelledRes);
                return;
            }
            try {
                ensureModelsLoaded();
                if (whisperCtxPtr == 0L || vadDetector == null) {
                    call.reject("Offline Whisper model is not loaded.");
                    return;
                }
                if (mySeq != sessionSeq.get()) {
                    JSObject cancelledRes = new JSObject();
                    cancelledRes.put("text", "");
                    cancelledRes.put("noSpeech", true);
                    call.resolve(cancelledRes);
                    return;
                }

                isCapturing = true;
                manualStopRequested = false;
                cancelRequested = false;
                vadDetector.reset();

                int minBufBytes = AudioRecord.getMinBufferSize(
                    SAMPLE_RATE,
                    AudioFormat.CHANNEL_IN_MONO,
                    AudioFormat.ENCODING_PCM_16BIT
                );
                int bufferBytes = Math.max(minBufBytes, FRAME_SIZE * 2 * 8);

                AudioRecord recorder = new AudioRecord(
                    MediaRecorder.AudioSource.VOICE_RECOGNITION,
                    SAMPLE_RATE,
                    AudioFormat.CHANNEL_IN_MONO,
                    AudioFormat.ENCODING_PCM_16BIT,
                    bufferBytes
                );

                if (recorder.getState() != AudioRecord.STATE_INITIALIZED) {
                    recorder.release();
                    recorder = new AudioRecord(
                        MediaRecorder.AudioSource.MIC,
                        SAMPLE_RATE,
                        AudioFormat.CHANNEL_IN_MONO,
                        AudioFormat.ENCODING_PCM_16BIT,
                        bufferBytes
                    );
                }

                if (recorder.getState() != AudioRecord.STATE_INITIALIZED) {
                    recorder.release();
                    isCapturing = false;
                    call.reject("Could not initialize Android AudioRecord.");
                    return;
                }

                short[] shortFrame = new short[FRAME_SIZE];
                ArrayDeque<short[]> preSpeechRing = new ArrayDeque<>(PRE_SPEECH_FRAMES + 1);
                boolean speechDetected = false;
                float maxFrameRms = 0.0f;
                int silenceFrames = 0;
                int totalFrames = 0;

                try (Recognizer recognizer = new Recognizer(voskModel, SAMPLE_RATE)) {
                    try {
                        recorder.startRecording();
                        notifyListeningState("started");

                        while (!cancelRequested && !manualStopRequested && totalFrames < MAX_CAPTURE_FRAMES) {
                            int read = recorder.read(shortFrame, 0, FRAME_SIZE, AudioRecord.READ_BLOCKING);
                            if (read <= 0) {
                                continue;
                            }
                            totalFrames++;

                            float[] floatFrame = new float[FRAME_SIZE];
                            double sq = 0.0;
                            for (int i = 0; i < read; i++) {
                                float sample = shortFrame[i] / 32768.0f;
                                floatFrame[i] = sample;
                                sq += sample * sample;
                            }
                            float frameRms = (float) Math.sqrt(sq / Math.max(1, read));
                            if (frameRms > maxFrameRms) {
                                maxFrameRms = frameRms;
                            }

                            float prob = 0.0f;
                            try {
                                prob = vadDetector.getSpeechProbability(floatFrame);
                            } catch (Exception vadEx) {
                                Log.w(TAG, "Silero VAD frame error, using RMS fallback", vadEx);
                                prob = frameRms >= ENERGY_FALLBACK_RMS ? VAD_THRESHOLD : 0.0f;
                            }

                            if (prob >= VAD_THRESHOLD || (manualStopRequested && frameRms >= 0.005f)) {
                                if (!speechDetected) {
                                    speechDetected = true;
                                    while (!preSpeechRing.isEmpty()) {
                                        short[] pre = preSpeechRing.pollFirst();
                                        recognizer.acceptWaveForm(pre, pre.length);
                                    }
                                }
                                recognizer.acceptWaveForm(shortFrame, read);
                                silenceFrames = 0;
                            } else {
                                if (!speechDetected) {
                                    if (preSpeechRing.size() >= PRE_SPEECH_FRAMES) {
                                        preSpeechRing.pollFirst();
                                    }
                                    short[] copy = new short[read];
                                    System.arraycopy(shortFrame, 0, copy, 0, read);
                                    preSpeechRing.addLast(copy);
                                    if (totalFrames >= NO_SPEECH_TIMEOUT_FRAMES) {
                                        break;
                                    }
                                } else {
                                    recognizer.acceptWaveForm(shortFrame, read);
                                    silenceFrames++;
                                    if (silenceFrames >= TRAILING_SILENCE_FRAMES) {
                                        break;
                                    }
                                }
                            }
                        }
                    } finally {
                        try {
                            recorder.stop();
                        } catch (Exception ignored) {
                        }
                        recorder.release();
                        isCapturing = false;
                    }

                    if (cancelRequested) {
                        notifyListeningState("stopped");
                        JSObject cancelledRes = new JSObject();
                        cancelledRes.put("text", "");
                        cancelledRes.put("noSpeech", true);
                        call.resolve(cancelledRes);
                        return;
                    }

                    notifyListeningState("stopped");

                    String finalJson = recognizer.getFinalResult();
                    String rawText = new JSONObject(finalJson).optString("text", "").trim();

                    JSObject res = new JSObject();
                    res.put("text", rawText);
                    res.put("noSpeech", !speechDetected && rawText.isEmpty());
                    call.resolve(res);
                }
            } catch (Throwable ex) {
                isCapturing = false;
                Log.e(TAG, "OfflineWhisper capture/transcribe failed", ex);
                call.reject("Offline Whisper failed: " + ex.getMessage());
            }
        });
    }

    private static void normalizePcmInPlace(float[] pcm) {
        if (pcm == null || pcm.length == 0) return;
        double sum = 0.0;
        for (float v : pcm) sum += v;
        float mean = (float) (sum / pcm.length);
        float peak = 0.0f;
        for (int i = 0; i < pcm.length; i++) {
            float v = pcm[i] - mean;
            pcm[i] = v;
            float abs = Math.abs(v);
            if (abs > peak) peak = abs;
        }
        if (peak > 0.002f && peak < 0.35f) {
            float gain = Math.min(8.0f, 0.5f / peak);
            for (int i = 0; i < pcm.length; i++) {
                float scaled = pcm[i] * gain;
                pcm[i] = scaled > 1.0f ? 1.0f : (scaled < -1.0f ? -1.0f : scaled);
            }
        }
    }

    private void notifyListeningState(String status) {
        JSObject ret = new JSObject();
        ret.put("status", status);
        notifyListeners("listeningState", ret);
    }

    private void notifyPrewarmProgress(int progress) {
        JSObject ret = new JSObject();
        ret.put("progress", progress);
        notifyListeners("prewarmProgress", ret);
    }

    private void ensureModelsLoaded() throws Exception {
        synchronized (modelLock) {
            if (voskModel == null) {
                notifyPrewarmProgress(20);
                File voskDir = copyAssetDirToFilesIfMissing(VOSK_ASSET_DIR);
                notifyPrewarmProgress(55);
                voskModel = new Model(voskDir.getAbsolutePath());
            }
            if (vadDetector == null) {
                notifyPrewarmProgress(80);
                File sileroFile = copyAssetToFilesIfMissing(SILERO_ASSET);
                vadDetector = new SileroVadDetector(sileroFile.getAbsolutePath());
            }
            notifyPrewarmProgress(100);
        }
    }

    private File copyAssetDirToFilesIfMissing(String assetDir) throws Exception {
        File outDir = new File(getContext().getFilesDir(), assetDir);
        File marker = new File(outDir, ".copied");
        if (marker.exists()) {
            return outDir;
        }
        copyAssetDirRecursive(assetDir, outDir);
        //noinspection ResultOfMethodCallIgnored
        marker.createNewFile();
        return outDir;
    }

    private void copyAssetDirRecursive(String assetPath, File outFile) throws Exception {
        String[] children = getContext().getAssets().list(assetPath);
        if (children != null && children.length > 0) {
            if (!outFile.exists()) {
                //noinspection ResultOfMethodCallIgnored
                outFile.mkdirs();
            }
            for (String child : children) {
                copyAssetDirRecursive(assetPath + "/" + child, new File(outFile, child));
            }
        } else {
            copyAssetToFilesIfMissing(assetPath);
        }
    }

    private File copyAssetToFilesIfMissing(String assetRelativePath) throws Exception {
        File outFile = new File(getContext().getFilesDir(), assetRelativePath);
        if (outFile.exists() && outFile.length() > 0) {
            return outFile;
        }
        File parent = outFile.getParentFile();
        if (parent != null && !parent.exists()) {
            //noinspection ResultOfMethodCallIgnored
            parent.mkdirs();
        }
        try (InputStream in = getContext().getAssets().open(assetRelativePath);
             FileOutputStream out = new FileOutputStream(outFile)) {
            byte[] buf = new byte[65536];
            int read;
            while ((read = in.read(buf)) != -1) {
                out.write(buf, 0, read);
            }
            out.flush();
        }
        return outFile;
    }

    @Override
    protected void handleOnDestroy() {
        cancelRequested = true;
        manualStopRequested = true;
        workerExecutor.shutdownNow();
        synchronized (modelLock) {
            if (vadDetector != null) {
                vadDetector.close();
                vadDetector = null;
            }
            if (whisperCtxPtr != 0L) {
                freeContext(whisperCtxPtr);
                whisperCtxPtr = 0L;
            }
        }
        super.handleOnDestroy();
    }
}
