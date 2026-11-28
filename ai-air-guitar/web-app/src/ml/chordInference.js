import * as ort from 'onnxruntime-web';

// Prevent multi-threaded WASM worker memory spike in Chrome
ort.env.wasm.numThreads = 1;
ort.env.wasm.simd = true;

const LABELS = ['A_MIN', 'C_MAJ', 'E_MIN', 'F_MAJ', 'G_MAJ', 'MUTE'];

class ChordPredictor {
  constructor() {
    this.session = null;
    this.history = [];
    this.windowSize = 5;
  }

  async loadModel(modelUrl = '/models/chord_model.onnx') {
    try {
      this.session = await ort.InferenceSession.create(modelUrl, {
        executionProviders: ['wasm']
      });
      console.log('Custom ONNX chord model loaded.');
    } catch (err) {
      console.warn('No ONNX model found at /models/chord_model.onnx — using geometric fallback.', err);
      this.session = null;
    }
  }

  normalizeLandmarks(landmarks) {
    const wx = landmarks[0].x;
    const wy = landmarks[0].y;
    const wz = landmarks[0].z;

    const shifted = landmarks.map((lm) => [lm.x - wx, lm.y - wy, lm.z - wz]);
    let maxNorm = 1e-6;
    for (const [x, y, z] of shifted) {
      const dist = Math.hypot(x, y, z);
      if (dist > maxNorm) maxNorm = dist;
    }

    const flat = new Float32Array(63);
    shifted.forEach(([x, y, z], i) => {
      flat[i * 3] = x / maxNorm;
      flat[i * 3 + 1] = y / maxNorm;
      flat[i * 3 + 2] = z / maxNorm;
    });
    return flat;
  }

  fallbackHeuristic(landmarks) {
    const tipIds = [8, 12, 16, 20];
    const pipIds = [6, 10, 14, 18];
    const count = tipIds.filter((tip, i) => landmarks[tip].y < landmarks[pipIds[i]].y).length;

    if (count === 0) return 'MUTE';
    if (count === 1) return 'E_MIN';
    if (count === 2) return 'A_MIN';
    if (count === 3) return 'G_MAJ';
    if (count === 4) return 'C_MAJ';
    return 'F_MAJ';
  }

  smoothPrediction(rawChord) {
    this.history.push(rawChord);
    if (this.history.length > this.windowSize) this.history.shift();

    const counts = {};
    let best = rawChord;
    let maxCount = 0;
    for (const item of this.history) {
      counts[item] = (counts[item] || 0) + 1;
      if (counts[item] > maxCount) {
        maxCount = counts[item];
        best = item;
      }
    }
    return best;
  }

  async predict(rawLandmarks) {
    let rawChord = 'C_MAJ';

    if (this.session) {
      const features = this.normalizeLandmarks(rawLandmarks);
      const inputName = this.session.inputNames[0];
      const outputName = this.session.outputNames[0];
      const tensor = new ort.Tensor('float32', features, [1, 63]);

      try {
        const results = await this.session.run({ [inputName]: tensor });
        const outTensor = results[outputName];
        const output = outTensor.data;
        rawChord = typeof output[0] === 'string' ? output[0] : LABELS[Number(output[0])] || 'C_MAJ';

        // Explicitly free WASM tensor memory every frame
        if (outTensor?.dispose) outTensor.dispose();
        if (results[this.session.outputNames[1]]?.dispose) {
          results[this.session.outputNames[1]].dispose();
        }
      } finally {
        if (tensor?.dispose) tensor.dispose();
      }
    } else {
      rawChord = this.fallbackHeuristic(rawLandmarks);
    }

    return this.smoothPrediction(rawChord);
  }
}

export const chordPredictor = new ChordPredictor();