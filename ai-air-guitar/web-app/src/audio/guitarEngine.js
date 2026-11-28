import * as Tone from 'tone';

export const CHORDS = {
  C_MAJ: { name: 'C Major',   short: 'C',    fingers: '4 Fingers', color: '#fbbf24', notes: ['C3', 'E3', 'G3', 'C4', 'E4', 'G4'] },
  G_MAJ: { name: 'G Major',   short: 'G',    fingers: '3 Fingers', color: '#34d399', notes: ['G2', 'B2', 'D3', 'G3', 'B3', 'G4'] },
  A_MIN: { name: 'A Minor',   short: 'Am',   fingers: '2 Fingers', color: '#38bdf8', notes: ['A2', 'E3', 'A3', 'C4', 'E4', 'A4'] },
  E_MIN: { name: 'E Minor',   short: 'Em',   fingers: '1 Finger',  color: '#c084fc', notes: ['E2', 'B2', 'E3', 'G3', 'B3', 'E4'] },
  F_MAJ: { name: 'F Major',   short: 'F',    fingers: '5 Fingers', color: '#fb7185', notes: ['F2', 'C3', 'F3', 'A3', 'C4', 'F4'] },
  MUTE:  { name: 'Palm Mute', short: 'Mute', fingers: 'Fist (0)',  color: '#64748b', notes: [] }
};

class GuitarEngine {
  constructor() {
    this.isReady = false;
    this.distortionOn = false;
    this.reverbOn = true;
    this.chorusOn = false;
    this.recordDest = null;
    this.bgSourceNode = null;

    this.analyser = new Tone.Analyser('fft', 64);
    this.reverb = new Tone.Reverb({ decay: 2.6, wet: 0.35 }).connect(this.analyser);
    this.chorus = new Tone.Chorus({ frequency: 2.5, delayTime: 3.5, depth: 0.7, wet: 0 }).connect(this.reverb);
    this.distortion = new Tone.Distortion({ distortion: 0.7, wet: 0 }).connect(this.chorus);
    this.analyser.toDestination();

    this.sampler = new Tone.Sampler({
      urls: {
        E2: 'E2.mp3', A2: 'A2.mp3', D3: 'D3.mp3',
        G3: 'G3.mp3', B3: 'B3.mp3', E4: 'E4.mp3'
      },
      baseUrl: 'https://gleitz.github.io/midi-js-soundfonts/FluidR3_GM/acoustic_guitar_steel-mp3/',
      onload: () => {
        this.isReady = true;
      }
    }).connect(this.distortion);
  }

  async init() {
    await Tone.start();
    this.chorus.start();

    const rawCtx = Tone.getContext().rawContext;
    if (!this.recordDest) {
      this.recordDest = rawCtx.createMediaStreamDestination();
      this.analyser.connect(this.recordDest);
    }
  }

  // Connects an HTML <audio> backing track so it plays through speakers AND gets recorded in video clips
  connectBackingAudio(audioElement) {
    if (!audioElement || this.bgSourceNode) return;
    const rawCtx = Tone.getContext().rawContext;
    this.bgSourceNode = rawCtx.createMediaElementSource(audioElement);
    this.bgSourceNode.connect(rawCtx.destination);
    if (this.recordDest) {
      this.bgSourceNode.connect(this.recordDest);
    }
  }

  getAudioStream() {
    return this.recordDest ? this.recordDest.stream : null;
  }

  toggleDistortion() {
    this.distortionOn = !this.distortionOn;
    this.distortion.wet.rampTo(this.distortionOn ? 0.85 : 0, 0.08);
    return this.distortionOn;
  }

  toggleReverb() {
    this.reverbOn = !this.reverbOn;
    this.reverb.wet.rampTo(this.reverbOn ? 0.35 : 0, 0.08);
    return this.reverbOn;
  }

  toggleChorus() {
    this.chorusOn = !this.chorusOn;
    this.chorus.wet.rampTo(this.chorusOn ? 0.6 : 0, 0.08);
    return this.chorusOn;
  }

  pluckString(chordKey, stringIndex, velocity = 0.8) {
    if (!this.isReady) return;
    if (chordKey === 'MUTE') {
      this.sampler.releaseAll();
      return;
    }

    const chord = CHORDS[chordKey] || CHORDS.C_MAJ;
    const note = chord.notes[stringIndex];
    if (!note) return;

    const clampedVel = Math.min(Math.max(velocity, 0.25), 1.0);
    this.sampler.triggerAttackRelease(note, '2n', Tone.now(), clampedVel);
  }

  getFFTData() {
    return this.analyser.getValue();
  }
}

export const guitarEngine = new GuitarEngine();