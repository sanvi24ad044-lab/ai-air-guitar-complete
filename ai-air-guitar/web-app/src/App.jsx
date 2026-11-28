import React, { useRef, useState } from 'react';
import { FilesetResolver, HandLandmarker } from '@mediapipe/tasks-vision';
import { Volume2, Flame, Sparkles, Waves, Guitar, Play, Video, Square } from 'lucide-react';
import { guitarEngine, CHORDS } from './audio/guitarEngine';
import { chordPredictor } from './ml/chordInference';

export default function App() {
  const videoRef = useRef(null);
  const canvasRef = useRef(null);
  const mediaRecorderRef = useRef(null);

  const [started, setStarted] = useState(false);
  const [loading, setLoading] = useState(false);
  const [activeChord, setActiveChord] = useState('C_MAJ');
  const [distortion, setDistortion] = useState(false);
  const [reverb, setReverb] = useState(true);
  const [chorus, setChorus] = useState(false);
  const [recording, setRecording] = useState(false);

  const stateRef = useRef({
    chord: 'C_MAJ',
    prevStrumY: null,
    strings: Array.from({ length: 6 }, () => ({ amplitude: 0, phase: 0 })),
    particles: [],
    shockwaves: [],
    pickTrail: [],
    shake: 0
  });

  const startStage = async () => {
    setLoading(true);
    await guitarEngine.init();
    await chordPredictor.loadModel('/models/chord_model.onnx');

    const vision = await FilesetResolver.forVisionTasks(
      'https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.14/wasm'
    );
    const handLandmarker = await HandLandmarker.createFromOptions(vision, {
      baseOptions: {
        modelAssetPath:
          'https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task',
        delegate: 'GPU'
      },
      runningMode: 'VIDEO',
      numHands: 2
    });

    const stream = await navigator.mediaDevices.getUserMedia({
      video: { width: 1280, height: 720, facingMode: 'user' }
    });
    videoRef.current.srcObject = stream;
    await videoRef.current.play();

    setLoading(false);
    setStarted(true);
    renderLoop(handLandmarker);
  };

  const toggleRecording = () => {
    if (recording) {
      mediaRecorderRef.current?.stop();
      setRecording(false);
      return;
    }

    const canvasStream = canvasRef.current.captureStream(60);
    const audioStream = guitarEngine.getAudioStream();
    const combinedTracks = [
      ...canvasStream.getVideoTracks(),
      ...(audioStream ? audioStream.getAudioTracks() : [])
    ];
    const combinedStream = new MediaStream(combinedTracks);

    const recorder = new MediaRecorder(combinedStream, { mimeType: 'video/webm' });
    const chunks = [];

    recorder.ondataavailable = (e) => {
      if (e.data.size > 0) chunks.push(e.data);
    };
    recorder.onstop = () => {
      const blob = new Blob(chunks, { type: 'video/webm' });
      const url = URL.createObjectURL(blob);
      const a = document.createElement('a');
      a.href = url;
      a.download = `air-guitar-session-${Date.now()}.webm`;
      a.click();
      URL.revokeObjectURL(url);
    };

    recorder.start();
    mediaRecorderRef.current = recorder;
    setRecording(true);
  };

  const spawnSparks = (x, y, color, count = 14) => {
    for (let i = 0; i < count; i++) {
      const angle = Math.random() * Math.PI * 2;
      const speed = 2 + Math.random() * 6;
      stateRef.current.particles.push({
        x,
        y,
        vx: Math.cos(angle) * speed,
        vy: Math.sin(angle) * speed,
        life: 1.0,
        color
      });
    }
  };

  const renderLoop = (landmarker) => {
    const video = videoRef.current;
    const canvas = canvasRef.current;
    if (!video || !canvas) return;
    const ctx = canvas.getContext('2d');

    const tick = async () => {
      canvas.width = window.innerWidth;
      canvas.height = window.innerHeight;
      const W = canvas.width;
      const H = canvas.height;

      const results = landmarker.detectForVideo(video, performance.now());
      const st = stateRef.current;

      ctx.save();
      if (st.shake > 0.2) {
        ctx.translate((Math.random() - 0.5) * st.shake, (Math.random() - 0.5) * st.shake);
        st.shake *= 0.85;
      }

      // 1. Darkened high-contrast cyberpunk webcam feed
      ctx.save();
      ctx.scale(-1, 1);
      ctx.filter = 'contrast(1.25) brightness(0.4) saturate(1.25)';
      ctx.drawImage(video, -W, 0, W, H);
      ctx.restore();

      const grad = ctx.createRadialGradient(W / 2, H / 2, H * 0.25, W / 2, H / 2, W * 0.7);
      grad.addColorStop(0, 'rgba(0,0,0,0)');
      grad.addColorStop(1, 'rgba(5,5,12,0.82)');
      ctx.fillStyle = grad;
      ctx.fillRect(0, 0, W, H);

      let fretHandMirrored = null;
      let fretHandRaw = null;
      let strumHandMirrored = null;

      if (results.landmarks) {
        results.landmarks.forEach((lm) => {
          const mirrored = lm.map((p) => ({ x: (1 - p.x) * W, y: p.y * H, z: p.z }));
          if (mirrored[0].x > W * 0.5) {
            fretHandMirrored = mirrored;
            fretHandRaw = lm;
          } else {
            strumHandMirrored = mirrored;
          }
        });
      }

      // 2. Predict Chord using ONNX / Fallback Classifier
      if (fretHandRaw) {
        const detected = await chordPredictor.predict(fretHandRaw);
        if (detected !== st.chord) {
          st.chord = detected;
          setActiveChord(detected);
        }
      }

      const chordInfo = CHORDS[st.chord];
      const themeColor = chordInfo.color;

      // 3. Holographic Guitar Neck & Body Frame
      const anchorLeft = { x: W * 0.26, y: H * 0.68 };
      const anchorRight = fretHandMirrored
        ? { x: fretHandMirrored[0].x, y: fretHandMirrored[0].y }
        : { x: W * 0.74, y: H * 0.44 };

      const angle = Math.atan2(anchorRight.y - anchorLeft.y, anchorRight.x - anchorLeft.x);
      const perpX = -Math.sin(angle);
      const perpY = Math.cos(angle);
      const stringSpacing = 16;
      const neckHalfWidth = stringSpacing * 3.2;

      ctx.save();
      ctx.fillStyle = `${themeColor}14`;
      ctx.strokeStyle = `${themeColor}55`;
      ctx.lineWidth = 1.5;
      ctx.beginPath();
      ctx.moveTo(anchorLeft.x + perpX * neckHalfWidth, anchorLeft.y + perpY * neckHalfWidth);
      ctx.lineTo(anchorRight.x + perpX * neckHalfWidth, anchorRight.y + perpY * neckHalfWidth);
      ctx.lineTo(anchorRight.x - perpX * neckHalfWidth, anchorRight.y - perpY * neckHalfWidth);
      ctx.lineTo(anchorLeft.x - perpX * neckHalfWidth, anchorLeft.y - perpY * neckHalfWidth);
      ctx.closePath();
      ctx.fill();
      ctx.stroke();

      for (let f = 1; f <= 12; f++) {
        const ratio = f / 13;
        const fx = anchorLeft.x + (anchorRight.x - anchorLeft.x) * ratio;
        const fy = anchorLeft.y + (anchorRight.y - anchorLeft.y) * ratio;
        ctx.beginPath();
        ctx.moveTo(fx + perpX * neckHalfWidth, fy + perpY * neckHalfWidth);
        ctx.lineTo(fx - perpX * neckHalfWidth, fy - perpY * neckHalfWidth);
        ctx.stroke();
      }
      ctx.restore();

      // 4. Right-Hand Strum & Individual String Pluck Physics
      if (strumHandMirrored) {
        const pick = strumHandMirrored[8];
        const prevY = st.prevStrumY ?? pick.y;
        const velocity = Math.min(Math.abs(pick.y - prevY) / 26, 1.0);

        st.pickTrail.push({ x: pick.x, y: pick.y, life: 1.0 });
        if (st.pickTrail.length > 14) st.pickTrail.shift();

        st.strings.forEach((s, idx) => {
          const offset = (idx - 2.5) * stringSpacing;
          const sx1 = anchorLeft.x + perpX * offset;
          const sy1 = anchorLeft.y + perpY * offset;
          const sx2 = anchorRight.x + perpX * offset;
          const sy2 = anchorRight.y + perpY * offset;

          const t = (pick.x - sx1) / (sx2 - sx1 || 1);
          if (t >= 0 && t <= 1) {
            const stringYAtPick = sy1 + t * (sy2 - sy1);
            const crossedDown = prevY < stringYAtPick && pick.y >= stringYAtPick;
            const crossedUp = prevY > stringYAtPick && pick.y <= stringYAtPick;

            if ((crossedDown || crossedUp) && velocity > 0.12) {
              s.amplitude = (crossedDown ? 1 : -1) * (18 + velocity * 28);
              s.phase = 0;

              guitarEngine.pluckString(st.chord, idx, velocity);
              spawnSparks(pick.x, stringYAtPick, themeColor, 14);

              if (velocity > 0.65) {
                st.shake = 10;
                st.shockwaves.push({
                  x: pick.x,
                  y: stringYAtPick,
                  radius: 10,
                  alpha: 0.9,
                  color: themeColor
                });
              }
            }
          }
        });

        st.prevStrumY = pick.y;

        st.pickTrail.forEach((pt, idx) => {
          pt.life *= 0.88;
          ctx.save();
          ctx.globalAlpha = pt.life * 0.7;
          ctx.fillStyle = themeColor;
          ctx.beginPath();
          ctx.arc(pt.x, pt.y, idx * 0.8, 0, Math.PI * 2);
          ctx.fill();
          ctx.restore();
        });

        ctx.save();
        ctx.shadowBlur = 28;
        ctx.shadowColor = themeColor;
        ctx.fillStyle = '#ffffff';
        ctx.beginPath();
        ctx.arc(pick.x, pick.y, 10, 0, Math.PI * 2);
        ctx.fill();
        ctx.restore();
      } else {
        st.prevStrumY = null;
        st.pickTrail = [];
      }

      // 5. Render 6 Damped Harmonic Vibrating Strings
      st.strings.forEach((s, idx) => {
        const offset = (idx - 2.5) * stringSpacing;
        const x1 = anchorLeft.x + perpX * offset;
        const y1 = anchorLeft.y + perpY * offset;
        const x2 = anchorRight.x + perpX * offset;
        const y2 = anchorRight.y + perpY * offset;

        const midX = (x1 + x2) / 2 + perpX * Math.sin(s.phase) * s.amplitude;
        const midY = (y1 + y2) / 2 + perpY * Math.sin(s.phase) * s.amplitude;

        s.phase += 0.88;
        s.amplitude *= 0.915;

        ctx.save();
        ctx.strokeStyle = Math.abs(s.amplitude) > 1.2 ? '#ffffff' : themeColor;
        ctx.lineWidth = 1.5 + (5 - idx) * 0.35 + Math.abs(s.amplitude) * 0.14;
        ctx.shadowBlur = 18 + Math.abs(s.amplitude);
        ctx.shadowColor = themeColor;

        ctx.beginPath();
        ctx.moveTo(x1, y1);
        ctx.quadraticCurveTo(midX, midY, x2, y2);
        ctx.stroke();
        ctx.restore();
      });

      // 6. Fretboard Hand Neon Rays & Fingertip Nodes
      if (fretHandMirrored) {
        ctx.save();
        ctx.strokeStyle = themeColor;
        ctx.fillStyle = '#ffffff';
        ctx.shadowBlur = 22;
        ctx.shadowColor = themeColor;
        ctx.lineWidth = 2.5;
        [4, 8, 12, 16, 20].forEach((tipIdx) => {
          ctx.beginPath();
          ctx.moveTo(fretHandMirrored[0].x, fretHandMirrored[0].y);
          ctx.lineTo(fretHandMirrored[tipIdx].x, fretHandMirrored[tipIdx].y);
          ctx.stroke();

          ctx.beginPath();
          ctx.arc(fretHandMirrored[tipIdx].x, fretHandMirrored[tipIdx].y, 5, 0, Math.PI * 2);
          ctx.fill();
        });
        ctx.restore();
      }

      // 7. Sparks & Shockwaves
      st.particles = st.particles.filter((p) => p.life > 0.03);
      st.particles.forEach((p) => {
        p.x += p.vx;
        p.y += p.vy;
        p.vy += 0.16;
        p.life *= 0.92;

        ctx.save();
        ctx.globalAlpha = p.life;
        ctx.fillStyle = p.color;
        ctx.shadowBlur = 14;
        ctx.shadowColor = p.color;
        ctx.beginPath();
        ctx.arc(p.x, p.y, 3.8 * p.life, 0, Math.PI * 2);
        ctx.fill();
        ctx.restore();
      });

      st.shockwaves = st.shockwaves.filter((sw) => sw.alpha > 0.03);
      st.shockwaves.forEach((sw) => {
        sw.radius += 15;
        sw.alpha *= 0.9;
        ctx.save();
        ctx.strokeStyle = sw.color;
        ctx.globalAlpha = sw.alpha;
        ctx.lineWidth = 3;
        ctx.beginPath();
        ctx.arc(sw.x, sw.y, sw.radius, 0, Math.PI * 2);
        ctx.stroke();
        ctx.restore();
      });

      // 8. Live Bottom FFT Audio Spectrum Visualizer
      const fft = guitarEngine.getFFTData();
      const barWidth = W / fft.length;
      fft.forEach((db, i) => {
        const norm = Math.max(0, (db + 100) / 100);
        const barH = norm * 120;
        ctx.fillStyle = themeColor;
        ctx.globalAlpha = 0.5;
        ctx.fillRect(i * barWidth, H - barH, barWidth - 3, barH);
      });

      ctx.restore();
      requestAnimationFrame(tick);
    };

    requestAnimationFrame(tick);
  };

  return (
    <div className="relative w-screen h-screen bg-[#050508] select-none overflow-hidden">
      <video ref={videoRef} className="hidden" playsInline muted />
      <canvas ref={canvasRef} className="absolute inset-0 w-full h-full" />

      {started && (
        <div className="absolute top-6 inset-x-8 flex flex-wrap items-center justify-between gap-4 pointer-events-auto">
          <div className="flex items-center gap-3 bg-white/5 backdrop-blur-xl border border-white/10 px-5 py-3 rounded-2xl">
            <Guitar className="w-6 h-6 text-amber-400" />
            <div>
              <p className="text-[11px] uppercase tracking-widest text-zinc-400">Active Chord</p>
              <h1
                className="text-2xl font-black tracking-tight transition-colors"
                style={{ color: CHORDS[activeChord].color }}
              >
                {CHORDS[activeChord].name}
              </h1>
            </div>
          </div>

          <div className="flex items-center gap-2.5 bg-white/5 backdrop-blur-xl border border-white/10 p-2 rounded-2xl">
            <button
              onClick={() => setDistortion(guitarEngine.toggleDistortion())}
              className={`flex items-center gap-2 px-4 py-2.5 rounded-xl font-semibold text-sm transition ${
                distortion
                  ? 'bg-rose-500 text-white shadow-lg shadow-rose-500/40'
                  : 'bg-white/5 text-zinc-300 hover:bg-white/10'
              }`}
            >
              <Flame className="w-4 h-4" /> Overdrive
            </button>

            <button
              onClick={() => setChorus(guitarEngine.toggleChorus())}
              className={`flex items-center gap-2 px-4 py-2.5 rounded-xl font-semibold text-sm transition ${
                chorus
                  ? 'bg-violet-500 text-white shadow-lg shadow-violet-500/40'
                  : 'bg-white/5 text-zinc-300 hover:bg-white/10'
              }`}
            >
              <Waves className="w-4 h-4" /> Chorus
            </button>

            <button
              onClick={() => setReverb(guitarEngine.toggleReverb())}
              className={`flex items-center gap-2 px-4 py-2.5 rounded-xl font-semibold text-sm transition ${
                reverb
                  ? 'bg-sky-500 text-white shadow-lg shadow-sky-500/40'
                  : 'bg-white/5 text-zinc-300 hover:bg-white/10'
              }`}
            >
              <Sparkles className="w-4 h-4" /> Reverb
            </button>

            <div className="w-px h-6 bg-white/15 mx-1" />

            <button
              onClick={toggleRecording}
              className={`flex items-center gap-2 px-4 py-2.5 rounded-xl font-bold text-sm transition ${
                recording
                  ? 'bg-red-600 text-white animate-pulse shadow-lg shadow-red-600/50'
                  : 'bg-amber-400 hover:bg-amber-300 text-black'
              }`}
            >
              {recording ? <Square className="w-4 h-4 fill-white" /> : <Video className="w-4 h-4" />}
              {recording ? 'Stop & Save Clip' : 'Record Clip'}
            </button>
          </div>
        </div>
      )}

      {started && (
        <div className="absolute bottom-6 left-8 flex gap-3 bg-black/60 backdrop-blur-md border border-white/10 px-4 py-2 rounded-xl text-xs text-zinc-300">
          <span>Fist: Mute</span> • <span>1 Finger: Em</span> • <span>2: Am</span> •{' '}
          <span>3: G</span> • <span>4: C</span> • <span>5: F</span>
        </div>
      )}

      {!started && (
        <div className="absolute inset-0 flex flex-col items-center justify-center bg-gradient-to-b from-zinc-950 via-[#090912] to-black z-20 px-6 text-center">
          <div className="p-4 rounded-3xl bg-amber-400/10 border border-amber-400/20 mb-6">
            <Volume2 className="w-12 h-12 text-amber-400" />
          </div>
          <h1 className="text-5xl font-black tracking-tight mb-3 bg-gradient-to-r from-amber-300 via-white to-sky-400 bg-clip-text text-transparent">
            NEON AIR GUITAR
          </h1>
          <p className="text-zinc-400 max-w-md mb-8">
            Shape chords with your left hand, strum across the holographic strings with your right index finger, and record 60 FPS clips.
          </p>
          <button
            onClick={startStage}
            disabled={loading}
            className="flex items-center gap-3 px-8 py-4 rounded-2xl bg-amber-400 hover:bg-amber-300 text-black font-bold text-lg shadow-xl shadow-amber-400/25 transition active:scale-95"
          >
            <Play className="w-5 h-5 fill-black" />
            {loading ? 'Loading Soundfonts & Vision AI...' : 'Enter Stage'}
          </button>
        </div>
      )}
    </div>
  );
}
