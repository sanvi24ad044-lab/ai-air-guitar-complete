import React, { useRef, useState } from 'react';
import { FilesetResolver, HandLandmarker } from '@mediapipe/tasks-vision';
import {
  Volume2, Flame, Sparkles, Waves, Guitar, Play, Video, Square,
  GraduationCap, Music, CheckCircle2, RotateCcw, Upload, Edit3
} from 'lucide-react';
import { guitarEngine, CHORDS } from './audio/guitarEngine';
import { chordPredictor } from './ml/chordInference';
import { BEGINNER_LESSONS, PRESET_SONGS, parseSongLyrics } from './data/learningData';

export default function App() {
  const videoRef = useRef(null);
  const canvasRef = useRef(null);
  const bgAudioRef = useRef(null);
  const mediaRecorderRef = useRef(null);

  const [started, setStarted] = useState(false);
  const [loading, setLoading] = useState(false);
  const [mode, setMode] = useState('jam'); // 'jam' | 'learn' | 'song'
  const [activeChord, setActiveChord] = useState('C_MAJ');

  // Pedals & Recorder
  const [distortion, setDistortion] = useState(false);
  const [reverb, setReverb] = useState(true);
  const [chorus, setChorus] = useState(false);
  const [recording, setRecording] = useState(false);

  // Beginner Academy State
  const [lessonIdx, setLessonIdx] = useState(0);
  const [lessonStep, setLessonStep] = useState(0);
  const [lessonDone, setLessonDone] = useState(false);

  // Song Studio & Lyrics State
  const [selectedSongId, setSelectedSongId] = useState(PRESET_SONGS[0].id);
  const [songTitle, setSongTitle] = useState(PRESET_SONGS[0].title);
  const [rawLyrics, setRawLyrics] = useState(PRESET_SONGS[0].rawLyrics);
  const [parsedLines, setParsedLines] = useState(() => parseSongLyrics(PRESET_SONGS[0].rawLyrics));
  const [lineIdx, setLineIdx] = useState(0);
  const [stepInLineIdx, setStepInLineIdx] = useState(0);
  const [combo, setCombo] = useState(0);
  const [editingSong, setEditingSong] = useState(false);
  const [bgAudioUrl, setBgAudioUrl] = useState(null);
  const [bgAudioName, setBgAudioName] = useState('');

  // Mutable 60 FPS state
  const stateRef = useRef({
    chord: 'C_MAJ',
    prevStrumY: null,
    lastStrumTime: 0,
    strings: Array.from({ length: 6 }, () => ({ amplitude: 0, phase: 0 })),
    particles: [],
    shockwaves: [],
    pickTrail: [],
    shake: 0,
    fretHandMirrored: null,
    strumHandMirrored: null
  });

  // Live mirror of React learning/song state for 60 FPS callback
  const progressRef = useRef({
    mode: 'jam',
    lessonIdx: 0,
    lessonStep: 0,
    lessonDone: false,
    parsedLines: parseSongLyrics(PRESET_SONGS[0].rawLyrics),
    lineIdx: 0,
    stepInLineIdx: 0
  });

  progressRef.current = {
    mode,
    lessonIdx,
    lessonStep,
    lessonDone,
    parsedLines,
    lineIdx,
    stepInLineIdx
  };

  const handleStrumProgress = (playedChord) => {
    const now = performance.now();
    // Debounce a full multi-string sweep into 1 rhythmic strum beat (350ms cooldown)
    if (now - stateRef.current.lastStrumTime < 350) return;
    stateRef.current.lastStrumTime = now;

    const p = progressRef.current;

    if (p.mode === 'learn' && !p.lessonDone) {
      const currentLesson = BEGINNER_LESSONS[p.lessonIdx];
      const expected = currentLesson.targetSequence[p.lessonStep];
      if (playedChord === expected) {
        const nextStep = p.lessonStep + 1;
        if (nextStep >= currentLesson.targetSequence.length) {
          setLessonStep(nextStep);
          setLessonDone(true);
        } else {
          setLessonStep(nextStep);
        }
      }
    }

    if (p.mode === 'song' && p.parsedLines.length > 0) {
      const currentLine = p.parsedLines[p.lineIdx] || p.parsedLines[0];
      const target = currentLine.steps[p.stepInLineIdx];
      if (target && playedChord === target.chordKey) {
        setCombo((c) => c + 1);
        const nextStep = p.stepInLineIdx + 1;
        if (nextStep >= currentLine.steps.length) {
          setStepInLineIdx(0);
          setLineIdx((prev) => (prev + 1) % p.parsedLines.length);
        } else {
          setStepInLineIdx(nextStep);
        }
      }
    }
  };

  const selectPresetSong = (song) => {
    setSelectedSongId(song.id);
    setSongTitle(song.title);
    setRawLyrics(song.rawLyrics);
    setParsedLines(parseSongLyrics(song.rawLyrics));
    setLineIdx(0);
    setStepInLineIdx(0);
    setCombo(0);
    setEditingSong(false);
  };

  const saveCustomSong = () => {
    setParsedLines(parseSongLyrics(rawLyrics));
    setLineIdx(0);
    setStepInLineIdx(0);
    setCombo(0);
    setEditingSong(false);
  };

  const handleAudioUpload = (e) => {
    const file = e.target.files?.[0];
    if (!file) return;
    const url = URL.createObjectURL(file);
    setBgAudioUrl(url);
    setBgAudioName(file.name);
    setTimeout(() => {
      if (bgAudioRef.current) {
        guitarEngine.connectBackingAudio(bgAudioRef.current);
      }
    }, 100);
  };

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
      a.download = `neon-air-guitar-${Date.now()}.webm`;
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

    const resizeCanvas = () => {
      canvas.width = window.innerWidth;
      canvas.height = window.innerHeight;
    };
    resizeCanvas();
    window.addEventListener('resize', resizeCanvas);

    let isPredicting = false;
    let lastVideoTime = -1;

    const tick = () => {
      const W = canvas.width;
      const H = canvas.height;
      const st = stateRef.current;

      if (video.readyState >= 2 && video.currentTime !== lastVideoTime) {
        lastVideoTime = video.currentTime;
        const results = landmarker.detectForVideo(video, performance.now());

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

        st.fretHandMirrored = fretHandMirrored;
        st.strumHandMirrored = strumHandMirrored;

        if (fretHandRaw && !isPredicting) {
          isPredicting = true;
          chordPredictor
            .predict(fretHandRaw)
            .then((detected) => {
              if (detected && detected !== st.chord) {
                st.chord = detected;
                setActiveChord(detected);
              }
            })
            .finally(() => {
              isPredicting = false;
            });
        }
      }

      const fretHandMirrored = st.fretHandMirrored;
      const strumHandMirrored = st.strumHandMirrored;

      ctx.save();
      if (st.shake > 0.2) {
        ctx.translate((Math.random() - 0.5) * st.shake, (Math.random() - 0.5) * st.shake);
        st.shake *= 0.85;
      }

      // 1. Darkened high-contrast cyberpunk webcam feed
      ctx.save();
      ctx.scale(-1, 1);
      ctx.filter = 'contrast(1.25) brightness(0.42) saturate(1.25)';
      ctx.drawImage(video, -W, 0, W, H);
      ctx.restore();

      const grad = ctx.createRadialGradient(W / 2, H / 2, H * 0.25, W / 2, H / 2, W * 0.7);
      grad.addColorStop(0, 'rgba(0,0,0,0)');
      grad.addColorStop(1, 'rgba(5,5,12,0.82)');
      ctx.fillStyle = grad;
      ctx.fillRect(0, 0, W, H);

      const chordInfo = CHORDS[st.chord];
      const themeColor = chordInfo.color;

      // 3. Holographic Guitar Neck & Fret Bars
      const anchorLeft = { x: W * 0.24, y: H * 0.72 };
      const anchorRight = fretHandMirrored
        ? { x: fretHandMirrored[0].x, y: fretHandMirrored[0].y }
        : { x: W * 0.76, y: H * 0.52 };

      const angle = Math.atan2(anchorRight.y - anchorLeft.y, anchorRight.x - anchorLeft.x);
      const perpX = -Math.sin(angle);
      const perpY = Math.cos(angle);
      const stringSpacing = 15;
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

        let pluckedAny = false;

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
              pluckedAny = true;
              s.amplitude = (crossedDown ? 1 : -1) * (18 + velocity * 28);
              s.phase = 0;

              guitarEngine.pluckString(st.chord, idx, velocity);
              spawnSparks(pick.x, stringYAtPick, themeColor, 12);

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

        if (pluckedAny) {
          handleStrumProgress(st.chord);
        }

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

      // 6. Fretboard Hand Neon Rays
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
        const barH = norm * 110;
        ctx.fillStyle = themeColor;
        ctx.globalAlpha = 0.45;
        ctx.fillRect(i * barWidth, H - barH, barWidth - 3, barH);
      });

      ctx.restore();
      requestAnimationFrame(tick);
    };

    requestAnimationFrame(tick);
  };

  const currentLesson = BEGINNER_LESSONS[lessonIdx];
  const currentSongLine = parsedLines[lineIdx] || parsedLines[0];
  const currentTargetStep = currentSongLine?.steps[stepInLineIdx];

  return (
    <div className="relative w-screen h-screen bg-[#050508] select-none overflow-hidden">
      <video ref={videoRef} className="hidden" playsInline muted />
      <canvas ref={canvasRef} className="absolute inset-0 w-full h-full" />

      {/* Top Glassmorphism HUD */}
      {started && (
        <div className="absolute top-5 inset-x-6 flex flex-wrap items-center justify-between gap-3 pointer-events-auto z-10">
          {/* Active Chord Badge */}
          <div className="flex items-center gap-3 bg-black/50 backdrop-blur-xl border border-white/10 px-4 py-2.5 rounded-2xl">
            <Guitar className="w-6 h-6 text-amber-400" />
            <div>
              <p className="text-[10px] uppercase tracking-widest text-zinc-400">Your Hand Chord</p>
              <div className="flex items-baseline gap-2">
                <h1
                  className="text-xl font-black tracking-tight"
                  style={{ color: CHORDS[activeChord].color }}
                >
                  {CHORDS[activeChord].name}
                </h1>
                <span className="text-xs text-zinc-400">({CHORDS[activeChord].fingers})</span>
              </div>
            </div>
          </div>

          {/* 3-Mode Switcher: Free Jam | Learn From Scratch | Song & Lyrics Studio */}
          <div className="flex items-center gap-1.5 bg-black/60 backdrop-blur-xl border border-white/10 p-1.5 rounded-2xl">
            <button
              onClick={() => setMode('jam')}
              className={`flex items-center gap-1.5 px-3.5 py-2 rounded-xl text-xs font-bold transition ${
                mode === 'jam' ? 'bg-white text-black' : 'text-zinc-300 hover:bg-white/10'
              }`}
            >
              <Guitar className="w-4 h-4" /> Free Jam
            </button>
            <button
              onClick={() => {
                setMode('learn');
                setLessonStep(0);
                setLessonDone(false);
              }}
              className={`flex items-center gap-1.5 px-3.5 py-2 rounded-xl text-xs font-bold transition ${
                mode === 'learn' ? 'bg-emerald-400 text-black' : 'text-zinc-300 hover:bg-white/10'
              }`}
            >
              <GraduationCap className="w-4 h-4" /> Learn From Scratch
            </button>
            <button
              onClick={() => setMode('song')}
              className={`flex items-center gap-1.5 px-3.5 py-2 rounded-xl text-xs font-bold transition ${
                mode === 'song' ? 'bg-amber-400 text-black' : 'text-zinc-300 hover:bg-white/10'
              }`}
            >
              <Music className="w-4 h-4" /> Song & Lyrics Studio
            </button>
          </div>

          {/* Pedals & Full Video Recorder */}
          <div className="flex items-center gap-2 bg-black/50 backdrop-blur-xl border border-white/10 p-1.5 rounded-2xl">
            <button
              onClick={() => setDistortion(guitarEngine.toggleDistortion())}
              className={`flex items-center gap-1.5 px-3 py-2 rounded-xl font-semibold text-xs transition ${
                distortion ? 'bg-rose-500 text-white shadow-lg shadow-rose-500/40' : 'bg-white/5 text-zinc-300'
              }`}
            >
              <Flame className="w-3.5 h-3.5" /> Overdrive
            </button>
            <button
              onClick={() => setChorus(guitarEngine.toggleChorus())}
              className={`flex items-center gap-1.5 px-3 py-2 rounded-xl font-semibold text-xs transition ${
                chorus ? 'bg-violet-500 text-white shadow-lg shadow-violet-500/40' : 'bg-white/5 text-zinc-300'
              }`}
            >
              <Waves className="w-3.5 h-3.5" /> Chorus
            </button>
            <button
              onClick={() => setReverb(guitarEngine.toggleReverb())}
              className={`flex items-center gap-1.5 px-3 py-2 rounded-xl font-semibold text-xs transition ${
                reverb ? 'bg-sky-500 text-white shadow-lg shadow-sky-500/40' : 'bg-white/5 text-zinc-300'
              }`}
            >
              <Sparkles className="w-3.5 h-3.5" /> Reverb
            </button>

            <div className="w-px h-5 bg-white/15 mx-0.5" />

            <button
              onClick={toggleRecording}
              className={`flex items-center gap-1.5 px-3.5 py-2 rounded-xl font-bold text-xs transition ${
                recording
                  ? 'bg-red-600 text-white animate-pulse shadow-lg shadow-red-600/50'
                  : 'bg-amber-400 hover:bg-amber-300 text-black'
              }`}
            >
              {recording ? <Square className="w-3.5 h-3.5 fill-white" /> : <Video className="w-3.5 h-3.5" />}
              {recording ? 'Stop & Save Video' : 'Record Clip'}
            </button>
          </div>
        </div>
      )}

      {/* MODE 2: BEGINNER GUITAR ACADEMY PANEL */}
      {started && mode === 'learn' && (
        <div className="absolute top-24 left-1/2 -translate-x-1/2 w-[92%] max-w-2xl bg-black/75 backdrop-blur-2xl border border-emerald-400/30 rounded-3xl p-5 z-10 shadow-2xl">
          <div className="flex items-center justify-between mb-2">
            <span className="text-xs font-bold uppercase tracking-wider text-emerald-400">
              Beginner Guitar Academy • Step {lessonIdx + 1} of {BEGINNER_LESSONS.length}
            </span>
            <div className="flex gap-1.5">
              {BEGINNER_LESSONS.map((l, idx) => (
                <button
                  key={l.id}
                  onClick={() => {
                    setLessonIdx(idx);
                    setLessonStep(0);
                    setLessonDone(false);
                  }}
                  className={`px-2.5 py-1 rounded-lg text-xs font-bold ${
                    idx === lessonIdx ? 'bg-emerald-400 text-black' : 'bg-white/10 text-zinc-300'
                  }`}
                >
                  L{l.id}
                </button>
              ))}
            </div>
          </div>

          <h2 className="text-lg font-extrabold text-white mb-1">{currentLesson.title}</h2>
          <p className="text-xs text-zinc-300 mb-4">{currentLesson.instruction}</p>

          {/* Interactive Chord Target Sequence */}
          <div className="flex items-center justify-center gap-3 mb-3">
            {currentLesson.targetSequence.map((chordKey, idx) => {
              const info = CHORDS[chordKey];
              const isCompleted = idx < lessonStep || lessonDone;
              const isCurrent = idx === lessonStep && !lessonDone;
              return (
                <div
                  key={idx}
                  className={`flex flex-col items-center px-4 py-2.5 rounded-2xl border transition-all ${
                    isCurrent
                      ? 'scale-110 bg-white/15 border-amber-400 shadow-lg shadow-amber-400/20'
                      : isCompleted
                      ? 'bg-emerald-500/20 border-emerald-400/50 opacity-80'
                      : 'bg-white/5 border-white/10 opacity-50'
                  }`}
                >
                  <span className="text-base font-black" style={{ color: info.color }}>
                    {info.short}
                  </span>
                  <span className="text-[11px] text-zinc-300">{info.fingers}</span>
                </div>
              );
            })}
          </div>

          {lessonDone ? (
            <div className="flex items-center justify-between bg-emerald-500/20 border border-emerald-400/40 rounded-2xl px-4 py-2.5">
              <div className="flex items-center gap-2 text-emerald-300 font-bold text-sm">
                <CheckCircle2 className="w-5 h-5" /> Lesson Complete! Great rhythm!
              </div>
              <div className="flex gap-2">
                <button
                  onClick={() => {
                    setLessonStep(0);
                    setLessonDone(false);
                  }}
                  className="flex items-center gap-1 px-3 py-1.5 rounded-xl bg-white/10 text-xs font-semibold"
                >
                  <RotateCcw className="w-3.5 h-3.5" /> Retry
                </button>
                {lessonIdx < BEGINNER_LESSONS.length - 1 && (
                  <button
                    onClick={() => {
                      setLessonIdx((i) => i + 1);
                      setLessonStep(0);
                      setLessonDone(false);
                    }}
                    className="px-4 py-1.5 rounded-xl bg-emerald-400 text-black text-xs font-bold"
                  >
                    Next Lesson →
                  </button>
                )}
              </div>
            </div>
          ) : (
            <p className="text-[11px] text-amber-300/90 text-center">💡 {currentLesson.tip}</p>
          )}
        </div>
      )}

      {/* MODE 3: SONG & LYRICS TELEPROMPTER STUDIO */}
      {started && mode === 'song' && (
        <div className="absolute top-24 left-1/2 -translate-x-1/2 w-[94%] max-w-3xl bg-black/75 backdrop-blur-2xl border border-amber-400/30 rounded-3xl p-5 z-10 shadow-2xl">
          {/* Song Selector + Custom Lyrics + Audio Upload Bar */}
          <div className="flex flex-wrap items-center justify-between gap-2 mb-3">
            <div className="flex flex-wrap items-center gap-1.5">
              {PRESET_SONGS.map((s) => (
                <button
                  key={s.id}
                  onClick={() => selectPresetSong(s)}
                  className={`px-3 py-1.5 rounded-xl text-xs font-bold transition ${
                    selectedSongId === s.id && !editingSong
                      ? 'bg-amber-400 text-black'
                      : 'bg-white/10 text-zinc-300 hover:bg-white/15'
                  }`}
                >
                  {s.title}
                </button>
              ))}
              <button
                onClick={() => setEditingSong(!editingSong)}
                className="flex items-center gap-1 px-3 py-1.5 rounded-xl bg-sky-500/20 border border-sky-400/40 text-sky-300 text-xs font-bold"
              >
                <Edit3 className="w-3.5 h-3.5" /> {editingSong ? 'Close Editor' : 'Paste Custom Lyrics'}
              </button>
            </div>

            <div className="flex items-center gap-2">
              <label className="flex items-center gap-1.5 px-3 py-1.5 rounded-xl bg-white/10 hover:bg-white/15 text-xs font-semibold cursor-pointer">
                <Upload className="w-3.5 h-3.5 text-amber-400" />
                {bgAudioName ? bgAudioName.slice(0, 16) : 'Add Song MP3'}
                <input type="file" accept="audio/*" onChange={handleAudioUpload} className="hidden" />
              </label>
              <span className="px-2.5 py-1 rounded-xl bg-amber-400/20 text-amber-300 text-xs font-black">
                Combo: {combo}x
              </span>
            </div>
          </div>

          {/* Optional Backing Audio Player (Auto-captured into video recording) */}
          {bgAudioUrl && (
            <audio
              ref={bgAudioRef}
              src={bgAudioUrl}
              controls
              className="w-full h-8 mb-3 rounded-lg opacity-90"
            />
          )}

          {editingSong ? (
            <div className="space-y-2.5">
              <input
                type="text"
                value={songTitle}
                onChange={(e) => setSongTitle(e.target.value)}
                placeholder="Song Title..."
                className="w-full bg-white/10 border border-white/15 rounded-xl px-3 py-2 text-sm text-white"
              />
              <textarea
                rows={4}
                value={rawLyrics}
                onChange={(e) => setRawLyrics(e.target.value)}
                placeholder="Paste lyrics with chords in brackets like: [Am] Hum tere bin ab [F] reh nahi sakte"
                className="w-full bg-white/10 border border-white/15 rounded-xl p-3 text-xs font-mono text-white"
              />
              <div className="flex items-center justify-between">
                <span className="text-[11px] text-zinc-400">
                  Supported chord tags: [C], [G], [Am], [Em], [F]
                </span>
                <button
                  onClick={saveCustomSong}
                  className="px-4 py-2 rounded-xl bg-amber-400 text-black text-xs font-bold"
                >
                  Load Into Teleprompter
                </button>
              </div>
            </div>
          ) : (
            <div className="text-center space-y-3">
              {/* Target Chord & Finger Sign Callout */}
              {currentTargetStep && (
                <div className="inline-flex items-center gap-3 bg-white/10 border border-white/15 px-4 py-1.5 rounded-2xl">
                  <span className="text-xs text-zinc-300">Strum Next:</span>
                  <span
                    className="text-lg font-black"
                    style={{ color: CHORDS[currentTargetStep.chordKey].color }}
                  >
                    {CHORDS[currentTargetStep.chordKey].name}
                  </span>
                  <span className="px-2 py-0.5 rounded-lg bg-black/50 text-xs font-bold text-amber-300">
                    Hold {CHORDS[currentTargetStep.chordKey].fingers}
                  </span>
                </div>
              )}

              {/* Active Lyric Line */}
              <div className="bg-white/5 border border-white/10 rounded-2xl p-3">
                <p className="text-lg md:text-xl font-bold text-white tracking-wide">
                  {currentSongLine?.displayLine}
                </p>
                {parsedLines[(lineIdx + 1) % parsedLines.length] && (
                  <p className="text-xs text-zinc-400 mt-1">
                    Up next: {parsedLines[(lineIdx + 1) % parsedLines.length].displayLine}
                  </p>
                )}
              </div>
            </div>
          )}
        </div>
      )}

      {/* Chord Legend Footer */}
      {started && (
        <div className="absolute bottom-5 left-6 flex flex-wrap gap-3 bg-black/65 backdrop-blur-md border border-white/10 px-4 py-2 rounded-xl text-xs text-zinc-300 z-10">
          <span>Fist: Mute</span> • <span>1 Finger: Em</span> • <span>2: Am</span> •{' '}
          <span>3: G</span> • <span>4: C</span> • <span>5: F</span>
        </div>
      )}

      {/* Launch Overlay */}
      {!started && (
        <div className="absolute inset-0 flex flex-col items-center justify-center bg-gradient-to-b from-zinc-950 via-[#090912] to-black z-20 px-6 text-center">
          <div className="p-4 rounded-3xl bg-amber-400/10 border border-amber-400/20 mb-6">
            <Volume2 className="w-12 h-12 text-amber-400" />
          </div>
          <h1 className="text-5xl font-black tracking-tight mb-3 bg-gradient-to-r from-amber-300 via-white to-sky-400 bg-clip-text text-transparent">
            NEON AIR GUITAR STUDIO
          </h1>
          <p className="text-zinc-400 max-w-lg mb-8">
            Learn guitar from scratch with interactive chord lessons, load your favorite songs & lyrics, jam with holographic VFX, and record full performance videos.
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