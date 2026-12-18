// src/workers/imagePrepWorker.js
// Offloads image decoding, 1440px storage optimization, and 400px thumbnail generation
// from the main UI thread so mobile live capture stays responsive.

async function toBlob(imageSource) {
  if (imageSource instanceof Blob) return imageSource;
  const res = await fetch(imageSource);
  return res.blob();
}

async function prepareImage(imageSource, includeThumbnail = true) {
  const blob = await toBlob(imageSource);
  const bitmap = await createImageBitmap(blob);
  try {
    const origW = bitmap.width;
    const origH = bitmap.height;
    const maxDim = 1440;
    const scale = Math.min(1, maxDim / Math.max(origW, origH));
    const width = Math.max(1, Math.round(origW * scale));
    const height = Math.max(1, Math.round(origH * scale));

    let optimizedBlob = blob;
    if (scale < 1 || blob.size > 600 * 1024) {
      const canvas = new OffscreenCanvas(width, height);
      const ctx = canvas.getContext("2d");
      if (ctx) {
        ctx.drawImage(bitmap, 0, 0, width, height);
        optimizedBlob = await canvas.convertToBlob({ type: "image/jpeg", quality: 0.82 });
      }
    }

    let thumbnailBlob = null;
    if (includeThumbnail) {
      const thumbMax = 400;
      const thumbScale = Math.min(1, thumbMax / Math.max(origW, origH));
      const thumbW = Math.max(1, Math.round(origW * thumbScale));
      const thumbH = Math.max(1, Math.round(origH * thumbScale));
      const thumbCanvas = new OffscreenCanvas(thumbW, thumbH);
      const thumbCtx = thumbCanvas.getContext("2d");
      if (thumbCtx) {
        thumbCtx.drawImage(bitmap, 0, 0, thumbW, thumbH);
        thumbnailBlob = await thumbCanvas.convertToBlob({ type: "image/jpeg", quality: 0.75 });
      }
    }

    return {
      optimizedBlob: optimizedBlob || blob,
      thumbnailBlob: thumbnailBlob || optimizedBlob || blob,
    };
  } finally {
    bitmap.close();
  }
}

self.onmessage = async ({ data }) => {
  try {
    const result = await prepareImage(data.imageSource, data.includeThumbnail !== false);
    self.postMessage({ id: data.id, result });
  } catch (error) {
    self.postMessage({ id: data.id, error: error?.message || "Image prep failed." });
  }
};
