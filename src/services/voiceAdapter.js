import { Capacitor } from "@capacitor/core";
import { VoiceRecorder } from "capacitor-voice-recorder";

/**
 * Microphone manager:
 * - On Native Phone: Uses capacitor-voice-recorder with OS hardware audio permissions
 * - On Laptop / Browser: Uses standard Web SpeechRecognition / getUserMedia
 */
export const voiceAdapter = {
  isNative: Capacitor.isNativePlatform(),

  async hasPermission() {
    if (Capacitor.isNativePlatform()) {
      const { value } = await VoiceRecorder.hasAudioRecordingPermission();
      return Boolean(value);
    }
    return true;
  },

  async requestPermission() {
    if (Capacitor.isNativePlatform()) {
      const { value } = await VoiceRecorder.requestAudioRecordingPermission();
      return value;
    }
    return true; // Browser handles this on mic activation
  },

  async startRecording() {
    if (Capacitor.isNativePlatform()) {
      const hasPermission = await VoiceRecorder.hasAudioRecordingPermission();
      if (!hasPermission.value) {
        await VoiceRecorder.requestAudioRecordingPermission();
      }
      return await VoiceRecorder.startRecording();
    }
    // Web fallback handled by existing Web SpeechRecognition / Web Audio
  },

  async stopRecording() {
    if (Capacitor.isNativePlatform()) {
      const result = await VoiceRecorder.stopRecording();
      // result.value contains: { recordDataBase64, mimeType, msDuration }
      return result.value;
    }
  },

  /**
   * Decodes a base64 audio recording from capacitor-voice-recorder into mono Float32Array PCM
   * along with its sampleRate so it can be resampled to 16kHz for Whisper.
   */
  async decodeRecordingToPcm(recording) {
    if (!recording?.recordDataBase64) return null;
    const AudioCtx = window.AudioContext || window.webkitAudioContext;
    if (!AudioCtx) return null;

    const binary = atob(recording.recordDataBase64);
    const bytes = new Uint8Array(binary.length);
    for (let i = 0; i < binary.length; i++) {
      bytes[i] = binary.charCodeAt(i);
    }

    const ctx = new AudioCtx();
    try {
      const audioBuffer = await ctx.decodeAudioData(bytes.buffer.slice(0));
      const channel = audioBuffer.getChannelData(0);
      return {
        pcm: new Float32Array(channel),
        sampleRate: audioBuffer.sampleRate || 16000,
      };
    } finally {
      if (ctx.state !== "closed") {
        await ctx.close().catch(() => {});
      }
    }
  },
};