package com.voicepad.app;

import ai.onnxruntime.OnnxTensor;
import ai.onnxruntime.OrtEnvironment;
import ai.onnxruntime.OrtException;
import ai.onnxruntime.OrtSession;
import java.nio.FloatBuffer;
import java.nio.LongBuffer;
import java.util.HashMap;
import java.util.Map;
import java.util.Set;

/**
 * Lightweight Silero VAD wrapper over ONNX Runtime Android.
 * Processes 512-sample (32ms) 16kHz mono float frames in <1ms.
 */
public class SileroVadDetector implements AutoCloseable {

    public static final int SAMPLE_RATE = 16000;
    public static final int WINDOW_SAMPLES = 512;
    private static final int CONTEXT_SAMPLES = 64;

    private final OrtEnvironment env;
    private final OrtSession session;
    private final boolean usesV5State;
    private float[][][] state;
    private float[] context;
    private float[][][] h;
    private float[][][] c;

    public SileroVadDetector(String modelPath) throws OrtException {
        this.env = OrtEnvironment.getEnvironment();
        OrtSession.SessionOptions opts = new OrtSession.SessionOptions();
        opts.setIntraOpNumThreads(1);
        opts.setInterOpNumThreads(1);
        this.session = env.createSession(modelPath, opts);
        Set<String> inputs = this.session.getInputNames();
        this.usesV5State = inputs.contains("state");
        reset();
    }

    public synchronized void reset() {
        if (usesV5State) {
            state = new float[2][1][128];
            context = new float[CONTEXT_SAMPLES];
        } else {
            h = new float[2][1][64];
            c = new float[2][1][64];
        }
    }

    public synchronized float getSpeechProbability(float[] frame512) throws OrtException {
        if (frame512 == null || frame512.length != WINDOW_SAMPLES) {
            return 0.0f;
        }

        final float[] modelInput;
        if (usesV5State) {
            modelInput = new float[CONTEXT_SAMPLES + WINDOW_SAMPLES];
            System.arraycopy(context, 0, modelInput, 0, CONTEXT_SAMPLES);
            System.arraycopy(frame512, 0, modelInput, CONTEXT_SAMPLES, WINDOW_SAMPLES);
            System.arraycopy(frame512, WINDOW_SAMPLES - CONTEXT_SAMPLES, context, 0, CONTEXT_SAMPLES);
        } else {
            modelInput = frame512;
        }

        long[] inputShape = new long[] { 1, modelInput.length };
        long[] srShape = new long[0];

        Map<String, OnnxTensor> inputs = new HashMap<>();
        OnnxTensor inputTensor = OnnxTensor.createTensor(env, FloatBuffer.wrap(modelInput), inputShape);
        OnnxTensor srTensor = OnnxTensor.createTensor(env, LongBuffer.wrap(new long[] { SAMPLE_RATE }), srShape);
        inputs.put("input", inputTensor);
        inputs.put("sr", srTensor);

        OnnxTensor stateTensor = null;
        OnnxTensor hTensor = null;
        OnnxTensor cTensor = null;

        try {
            if (usesV5State) {
                stateTensor = OnnxTensor.createTensor(env, state);
                inputs.put("state", stateTensor);
            } else {
                hTensor = OnnxTensor.createTensor(env, h);
                cTensor = OnnxTensor.createTensor(env, c);
                inputs.put("h", hTensor);
                inputs.put("c", cTensor);
            }

            try (OrtSession.Result result = session.run(inputs)) {
                float[][] outProb = (float[][]) result.get(0).getValue();
                if (usesV5State) {
                    state = (float[][][]) result.get(1).getValue();
                } else {
                    h = (float[][][]) result.get(1).getValue();
                    c = (float[][][]) result.get(2).getValue();
                }
                return outProb[0][0];
            }
        } finally {
            inputTensor.close();
            srTensor.close();
            if (stateTensor != null) stateTensor.close();
            if (hTensor != null) hTensor.close();
            if (cTensor != null) cTensor.close();
        }
    }

    @Override
    public synchronized void close() {
        try {
            session.close();
        } catch (Exception ignored) {
        }
    }
}
